"""Descriptive subgroup diagnostics of the submitted model."""
import json
import math
from collections import Counter

import numpy as np
from fastapi import HTTPException
from sklearn.metrics import roc_auc_score, roc_curve, log_loss

from app.dataset_io import get_dataset
from app.validation import _is_missing


def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def ratio(a, b):
    return float(a / b) if b else None


def wilson(k, n):
    if not n:
        return None
    p = k / n
    z = 1.959963984540054
    d = 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0., center-half), min(1., center+half)]


def gap(values):
    valid = [v for v in values if v is not None]
    return max(valid)-min(valid) if len(valid) >= 2 else None


def decision(y, accepted):
    good = y == 0
    bad = y == 1
    n = len(y)
    a = int(accepted.sum())
    return {
        "acceptance_rate": ratio(a, n),
        "acceptance_ci": wilson(a, n),
        "good_acceptance": ratio(int((accepted & good).sum()), int(good.sum())),
        "bad_acceptance": ratio(int((accepted & bad).sum()), int(bad.sum())),
        "accepted_default_rate": ratio(int((accepted & bad).sum()), a),
        "accepted": a,
    }


def decision_summary(groups):
    rates = [g["acceptance_rate"] for g in groups]
    valid = [v for v in rates if v is not None]
    eo = gap([g["good_acceptance"] for g in groups])
    bad_gap = gap([g["bad_acceptance"] for g in groups])
    return {"parity_gap": gap(rates),
            "disparate_impact": ratio(min(valid), max(valid)) if len(valid) >= 2 else None,
            "equal_opportunity_gap": eo,
            "equalized_odds_gap": max(eo, bad_gap) if eo is not None and bad_gap is not None else None,
            "predictive_parity_gap": gap([g["accepted_default_rate"] for g in groups])}


def acceptance_threshold(risk, target, counts=None, ordered=None):
    # Select the closest attainable count using one common threshold.
    # Never split observations with equal risk; on equal distance prefer fewer accepts.
    if counts is None or ordered is None:
        ordered = np.sort(risk)
        ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True]) + 1
        counts = np.r_[0, ends]
    best = int(counts[np.argmin(np.abs(counts - target*len(risk)))])
    return float(ordered[best-1]) if best else None


def run_fairness(dataset_id, config, attribute, acceptance=0.7, bins=3, boundaries=""):
    try:
        cfg = json.loads(config)
        if not isinstance(cfg, dict):
            raise ValueError()
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "Invalid fairness configuration.") from exc
    dataset = get_dataset(dataset_id)
    columns = dataset["columns"]
    target, prediction = cfg.get("targetColumn"), cfg.get("predictionColumn")
    if attribute not in cfg.get("sensitiveColumns", []) or attribute not in columns:
        raise HTTPException(400, "Select a sensitive attribute in Validation.")
    if target not in columns or prediction not in columns or target == prediction:
        raise HTTPException(400, "Configure target and model output.")
    if not math.isfinite(acceptance) or not 0 <= acceptance <= 1 or not 2 <= bins <= 10:
        raise HTTPException(400, "Invalid acceptance rate or number of bins.")
    positive = str(cfg.get("positiveClass", "")).strip()
    labels = {str(r[target]).strip() for r in dataset["rows"] if not _is_missing(r.get(target))}
    if len(labels) != 2 or positive not in labels:
        raise HTTPException(400, "A binary target and valid default class are required.")
    pd = cfg.get("predictionType") == "pd"
    invert = not pd and cfg.get("scoreDirection") == "lower-risk"
    usable = []
    for r in dataset["rows"]:
        p = number(r.get(prediction))
        if _is_missing(r.get(target)) or p is None or (pd and not 0 <= p <= 1):
            continue
        usable.append((int(str(r[target]).strip() == positive), -p if invert else p, r.get(attribute)))
    if not usable:
        raise HTTPException(400, "No observations with valid target and model output.")
    y = np.array([r[0] for r in usable])
    risk = np.array([r[1] for r in usable])
    raw = [r[2] for r in usable]
    semantic = cfg.get("semanticTypes", {}).get(attribute)
    nums = [number(v) for v in raw]
    valid_nums = [v for v in nums if v is not None]
    numeric = semantic == "continuous" or (semantic == "ordinal" and len(set(valid_nums)) > 10)
    edges = []
    if numeric:
        if boundaries.strip():
            try:
                edges = [float(v.strip()) for v in boundaries.split(",")]
                if not 1 <= len(edges) <= 9 or any(not math.isfinite(v) for v in edges) or edges != sorted(set(edges)):
                    raise ValueError()
            except ValueError as exc:
                raise HTTPException(400, "Enter 1–9 strictly increasing finite boundaries.") from exc
        elif valid_nums:
            lo, hi = min(valid_nums), max(valid_nums)
            edges = sorted({float(v) for v in np.quantile(valid_nums, np.arange(1,bins)/bins) if lo <= v < hi})
        keys = [("missing", 0) if v is None else ("bin", int(np.searchsorted(edges, v, side="left"))) for v in nums]
        def label(key):
            if key[0] == "missing":
                return "(Missing / invalid)"
            i = key[1]
            return f"({edges[i-1] if i else '-∞'}, {edges[i] if i < len(edges) else '+∞'}]"
    else:
        keys = [("missing", "") if _is_missing(v) else ("category", str(v)) for v in raw]
        counts = Counter(keys)
        if len(counts) > 100:
            raise HTTPException(400, "More than 100 groups. Reconfigure the attribute before analysis.")
        def label(key):
            return "(Missing)" if key[0] == "missing" else key[1]
    indexes = {}
    for i, key in enumerate(keys):
        indexes.setdefault(key, []).append(i)
    indexes = {key: np.array(indexes[key]) for key in sorted(indexes)}
    # Fixed group masks and sorted risk arrays; threshold sweep uses cumulative counts.
    prepared = []
    for key, idx in indexes.items():
        order = np.argsort(risk[idx], kind="stable")
        yy, rr = y[idx][order], risk[idx][order]
        prepared.append((key, idx, rr, np.r_[0, np.cumsum(yy)]))
    def at_threshold(threshold):
        out = []
        for key, idx, rr, cumulative in prepared:
            a = int(np.searchsorted(rr, threshold, side="right")) if threshold is not None else 0
            bad = int(cumulative[a])
            defaults = int(cumulative[-1])
            n = len(idx)
            out.append({"acceptance_rate": ratio(a,n), "acceptance_ci": wilson(a,n),
                        "good_acceptance": ratio(a-bad,n-defaults), "bad_acceptance": ratio(bad,defaults),
                        "accepted_default_rate": ratio(bad,a), "accepted": a})
        return out
    ordered = np.sort(risk)
    counts = np.r_[0, np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True]) + 1]
    threshold = acceptance_threshold(risk, acceptance, counts, ordered)
    decisions = at_threshold(threshold)
    groups = []
    for (key, idx, _, _), dec in zip(prepared, decisions):
        yy, rr = y[idx], risk[idx]
        defaults = int(yy.sum())
        dr = float(yy.mean())
        auc = ks = None
        if 0 < defaults < len(idx):
            auc = float(roc_auc_score(yy, rr))
            fpr, tpr, _ = roc_curve(yy, rr)
            ks = float(np.max(np.abs(tpr-fpr)))
        mean_pd = float(rr.mean()) if pd else None
        curve = []
        if pd:
            for j in range(10):
                mask = (rr >= j/10) & ((rr < (j+1)/10) if j < 9 else (rr <= 1))
                if mask.any():
                    curve.append({"pd": float(rr[mask].mean()), "dr": float(yy[mask].mean()), "n": int(mask.sum())})
        groups.append({"group": label(key), "n": len(idx), "defaults": defaults,
                       "small_sample": len(idx)<100 or min(defaults,len(idx)-defaults)<20,
                       "default_rate": dr, "default_rate_ci": wilson(defaults,len(idx)),
                       "auc": auc, "gini": 2*auc-1 if auc is not None else None, "ks": ks,
                       "mean_pd": mean_pd, "oe": ratio(dr,mean_pd) if pd else None,
                       "calibration_gap": dr-mean_pd if pd else None,
                       "log_loss": float(log_loss(yy,rr,labels=[0,1])) if pd else None,
                       "brier": float(np.mean((rr-yy)**2)) if pd else None,
                       "calibration_curve": curve, **dec})
    sweep = []
    for t in np.linspace(.05,.95,19):
        th = acceptance_threshold(risk, float(t), counts, ordered)
        ds = at_threshold(th)
        sweep.append({"target": float(t), "actual": sum(d["accepted"] for d in ds)/len(y), **decision_summary(ds)})
    return {"attribute": attribute, "numeric": numeric, "boundaries": edges,
            "prediction_type": "pd" if pd else "score", "n": len(y),
            "excluded": len(dataset["rows"])-len(y), "target_acceptance": acceptance,
            "actual_acceptance": sum(d["accepted"] for d in decisions)/len(y),
            "threshold": -threshold if invert and threshold is not None else threshold,
            "direction": ">=" if invert else "<=", "groups": groups,
            "summary": {**decision_summary(groups), "auc_gap": gap([g["auc"] for g in groups])},
            "sweep": sweep}
