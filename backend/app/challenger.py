"""Holdout challenger comparison and test-set SHAP explanations."""
import json
import math

from fastapi import HTTPException

from app.dataset_io import get_dataset
from app.validation import _is_missing

SEED = 42
SHAP_LIMIT = 500
BACKGROUND_LIMIT = 100
MAX_ENCODED_FEATURES = 1000


def run_challenger(dataset_id: str, config: str):
    # Import lazily so other modules remain usable independently.
    import numpy as np
    import shap
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier

    try:
        cfg = json.loads(config)
        if not isinstance(cfg, dict):
            raise ValueError()
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, "Invalid challenger configuration.") from exc

    dataset = get_dataset(dataset_id)
    target = cfg.get("targetColumn")
    positive = cfg.get("positiveClass")
    prediction = cfg.get("predictionColumn")
    features = cfg.get("featureColumns", [])
    if not isinstance(features, list) or not features or not all(isinstance(f, str) for f in features):
        raise HTTPException(400, "Select Model features in Validation.")
    features = list(dict.fromkeys(features))
    if target not in dataset["columns"] or positive is None or not str(positive).strip():
        raise HTTPException(400, "Configure the binary target and default class.")
    if any(f not in dataset["columns"] or f in (target, prediction) for f in features):
        raise HTTPException(400, "Features must be existing columns, excluding target and model output.")

    indexed_rows = [(i, r) for i, r in enumerate(dataset["rows"], 1) if not _is_missing(r.get(target))]
    rows = [r for _, r in indexed_rows]
    labels = {str(r[target]).strip() for r in rows}
    positive = str(positive).strip()
    if len(labels) != 2 or positive not in labels:
        raise HTTPException(400, "Challengers require a binary target containing the configured default class.")
    y = np.array([int(str(r[target]).strip() == positive) for r in rows])
    if len(y) < 10 or min(np.bincount(y)) < 2:
        raise HTTPException(400, "At least 10 labelled rows and two examples of each class are required.")
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        raise HTTPException(400, "Both classes must be represented in train and test. More defaults are needed.")

    types = cfg.get("semanticTypes", {})
    blocks_train, blocks_test, owners = [], [], []
    for feature in features:
        semantic = types.get(feature, "categorical")
        if semantic in ("continuous", "ordinal"):
            def numeric(indices):
                vals = []
                for i in indices:
                    try:
                        v = float(rows[i].get(feature, ""))
                        vals.append(v if math.isfinite(v) else np.nan)
                    except (ValueError, TypeError):
                        vals.append(np.nan)
                return np.array(vals).reshape(-1, 1)
            a, b = numeric(train), numeric(test)
            valid = a[np.isfinite(a)]
            median = float(np.median(valid)) if valid.size else 0.0
            scaler = StandardScaler()
            a = scaler.fit_transform(np.where(np.isfinite(a), a, median))
            b = scaler.transform(np.where(np.isfinite(b), b, median))
        else:
            def categorical(indices):
                return np.array(["missing:" if _is_missing(rows[i].get(feature)) else
                                 "value:" + str(rows[i][feature]) for i in indices], dtype=object).reshape(-1, 1)
            encoder = OneHotEncoder(handle_unknown="ignore", max_categories=32, sparse_output=False)
            a = encoder.fit_transform(categorical(train))
            b = encoder.transform(categorical(test))
        owners.extend([feature] * a.shape[1])
        if len(owners) > MAX_ENCODED_FEATURES or len(rows) * len(owners) > 20_000_000:
            raise HTTPException(400, "Too many encoded feature values. Reduce selected features or dataset size.")
        blocks_train.append(a)
        blocks_test.append(b)
    x_train = np.concatenate(blocks_train, axis=1)
    x_test = np.concatenate(blocks_test, axis=1)

    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(test), min(SHAP_LIMIT, len(test)), replace=False))
    background = x_train[rng.choice(len(train), min(BACKGROUND_LIMIT, len(train)), replace=False)]
    explain = x_test[sample]
    models = [
        ("GLM", LogisticRegression(max_iter=1000, random_state=SEED)),
        ("XGBoost", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05,
                                  objective="binary:logistic", eval_metric="logloss",
                                  random_state=SEED, n_jobs=2, tree_method="hist")),
    ]
    submitted = None
    comparison_mask = np.ones(len(test), dtype=bool)
    submitted_values = None
    mode = cfg.get("predictionType")
    if mode in ("pd", "score"):
        def parse_output(row):
            try:
                value = float(row.get(prediction, ""))
                return value if math.isfinite(value) and (mode != "pd" or 0 <= value <= 1) else np.nan
            except (TypeError, ValueError):
                return np.nan
        submitted_values = np.array([parse_output(rows[i]) for i in test])
        valid = np.isfinite(submitted_values)
        if valid.any():
            comparison_mask = valid
            risk = submitted_values[valid]
            if mode == "score" and cfg.get("scoreDirection") == "lower-risk":
                risk = -risk
            actual = y[test][valid]
            submitted = {
                "name": "Submitted Model",
                "log_loss": float(log_loss(actual, risk, labels=[0, 1])) if mode == "pd" else None,
                "auc": float(roc_auc_score(actual, risk)) if len(np.unique(actual)) == 2 else None,
            }
    actual = y[test][comparison_mask]
    results = []
    for name, model in models:
        model.fit(x_train, y[train])
        probabilities = model.predict_proba(x_test)[:, 1]
        explainer = shap.LinearExplainer(model, background) if name == "GLM" else shap.TreeExplainer(model, model_output="raw")
        explanation = explainer(explain)
        values = np.asarray(explanation.values)
        # Aggregate encoded components back to original features for each row.
        grouped = np.column_stack([values[:, [i for i, owner in enumerate(owners) if owner == f]].sum(axis=1)
                                   for f in features])
        importance = sorted([{"feature": f, "mean_abs_shap": float(np.abs(grouped[:, j]).mean())}
                             for j, f in enumerate(features)], key=lambda item: -item["mean_abs_shap"])
        bases = np.asarray(explanation.base_values).reshape(-1)
        results.append({
            "name": name, "log_loss": float(log_loss(actual, probabilities[comparison_mask], labels=[0, 1])),
            "auc": float(roc_auc_score(actual, probabilities[comparison_mask])) if len(np.unique(actual)) == 2 else None,
            "importance": importance,
            "shap_rows": [{"row": indexed_rows[int(test[sample[k]])][0],
                           "base_value": float(bases[k] if bases.size > 1 else bases[0]),
                           "probability": float(probabilities[sample[k]]),
                           "values": grouped[k].tolist()} for k in range(len(sample))],
        })
    candidates = results + ([submitted] if submitted and submitted["log_loss"] is not None else [])
    best = min(item["log_loss"] for item in candidates)
    winners = [item["name"] for item in candidates if abs(item["log_loss"] - best) < 1e-10]
    return {"features": features, "train_rows": len(train), "test_rows": len(test),
            "excluded_target_rows": len(dataset["rows"]) - len(rows),
            "train_default_rate": float(y[train].mean()), "test_default_rate": float(y[test].mean()),
            "shap_sample_rows": len(sample), "seed": SEED,
            "winner": winners[0] if len(winners) == 1 else "Tie",
            "submitted": submitted, "comparison_rows": int(comparison_mask.sum()),
            "models": results}
