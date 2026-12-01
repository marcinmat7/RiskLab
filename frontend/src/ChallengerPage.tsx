import { useEffect, useRef, useState } from 'react'
import * as echarts from 'echarts'

type Config = { featureColumns: string[]; targetColumn: string; positiveClass: string; predictionColumn: string; semanticTypes: Record<string, string> }
type ShapRow = { row: number; base_value: number; probability: number; values: number[] }
type MetricRow = { name: string; log_loss: number | null; auc: number | null }
type Model = MetricRow & { importance: { feature: string; mean_abs_shap: number }[]; shap_rows: ShapRow[] }
type Result = { features: string[]; train_rows: number; test_rows: number; excluded_target_rows: number; train_default_rate: number; test_default_rate: number; shap_sample_rows: number; seed: number; winner: string; models: Model[]; submitted: MetricRow | null; comparison_rows: number }

function Importance({ model, visible }: { model: Model; visible: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current || !visible) return
    const chart = echarts.init(ref.current)
    const items = model.importance.slice(0, 20).reverse()
    chart.setOption({
      tooltip: { trigger: 'axis' }, grid: { left: 150, right: 24, top: 16, bottom: 40 },
      xAxis: { type: 'value', name: 'Mean |SHAP|' },
      yAxis: { type: 'category', data: items.map(x => x.feature), axisLabel: { width: 135, overflow: 'truncate' } },
      series: [{ type: 'bar', data: items.map(x => x.mean_abs_shap) }]
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => { observer.disconnect(); chart.dispose() }
  }, [model, visible])
  return <div ref={ref} style={{ width: '100%', height: Math.max(220, Math.min(20, model.importance.length) * 25 + 65) }} />
}

export function ChallengerPage({ datasetId, config, ready, onOpenValidation, visible }: {
  datasetId?: string; config: Config; ready: boolean; onOpenValidation: () => void; visible: boolean
}) {
  const [result, setResult] = useState<Result | null>(null)
  const [error, setError] = useState('')
  const [running, setRunning] = useState(false)
  const [rowIndex, setRowIndex] = useState(0)
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])
  const enabled = Boolean(datasetId && ready && config.featureColumns.length)
  const run = async () => {
    if (!enabled || !datasetId || running) return
    const controller = new AbortController()
    request.current = controller
    setRunning(true); setError(''); setResult(null); setRowIndex(0)
    const body = new FormData()
    body.append('dataset_id', datasetId)
    body.append('config', JSON.stringify(config))
    try {
      const response = await fetch('http://localhost:8000/challenger/run', { method: 'POST', body, signal: controller.signal })
      if (!response.ok) {
        const payload = await response.json().catch(() => null)
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'HTTP ' + response.status)
      }
      const payload = await response.json() as Result
      if (!controller.signal.aborted) setResult(payload)
    } catch (e) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Challenger analysis failed.')
    } finally {
      if (!controller.signal.aborted) setRunning(false)
    }
  }
  return <section className="page-content eda-page">
    <div className="analysis-page-header">
      <div><p className="eyebrow">Challenger Models</p><h1>Challenger models</h1><p>Compare GLM and XGBoost on the same stratified random holdout.</p></div>
      <button className="primary-button" disabled={!enabled || running} onClick={run}>{running ? 'Training…' : result ? 'Run again' : 'Run challengers'}</button>
    </div>
    {!enabled && <section className="panel analysis-run-card"><h2>Configure model features</h2><p>Upload data, select Model features and complete Validation before running challengers.</p><button className="secondary-button" onClick={onOpenValidation}>Open setup</button></section>}
    {enabled && <section className="panel eda-section"><h2>Model setup</h2><p>{config.featureColumns.length} selected features · 80% train / 20% test · seed 42 · binary log-loss</p><p className="eda-muted">Preprocessing is fitted on training data only. GLM uses L2-regularised logistic regression; XGBoost uses fixed hyperparameters. No test-set tuning. Review features for target leakage before running.</p></section>}
    {running && <p role="status">Training models and computing SHAP values…</p>}
    {error && <div className="message error-message">{error}</div>}
    {result && <>
      <section className="panel eda-section">
        <h2>Winner: {result.winner}</h2><p>Lower test log-loss wins. This comparison does not establish statistical significance.</p>
        <div className="table-wrap flat"><table><thead><tr><th>Model</th><th>Test log-loss ↓</th><th>Test AUC</th></tr></thead><tbody>{[...(result.submitted ? [result.submitted] : []), ...result.models].map(m => <tr key={m.name}><td><strong>{m.name}{result.winner === m.name ? ' ★' : ''}</strong></td><td>{m.log_loss?.toFixed(6) ?? '—'}</td><td>{m.auc?.toFixed(4) ?? '—'}</td></tr>)}</tbody></table></div>
        <p>Common evaluation rows: {result.comparison_rows.toLocaleString()} / {result.test_rows.toLocaleString()}. {result.submitted ? "Submitted model training overlap is unknown; score-only models do not compete on log-loss." : "Submitted predictions unavailable for comparison."}</p>
        <p>Train: {result.train_rows.toLocaleString()} rows ({(result.train_default_rate * 100).toFixed(2)}% defaults) · Test: {result.test_rows.toLocaleString()} rows ({(result.test_default_rate * 100).toFixed(2)}% defaults) · Missing target excluded: {result.excluded_target_rows}</p>
      </section>
      <section className="panel eda-section"><h2>SHAP explanations</h2><p>Same {result.shap_sample_rows} randomly sampled test observations for both models. Contributions are in log-odds, with encoded categories summed back to original features. Global charts show the top 20 by mean absolute grouped SHAP.</p></section>
      {result.models.map(model => <section key={model.name} className="panel eda-section"><h2>{model.name} — SHAP importance</h2><Importance model={model} visible={visible} /><details><summary>All feature importances</summary><div className="table-wrap flat"><table><thead><tr><th>Feature</th><th>Mean |SHAP|</th></tr></thead><tbody>{model.importance.map(item => <tr key={item.feature}><td>{item.feature}</td><td>{item.mean_abs_shap.toFixed(6)}</td></tr>)}</tbody></table></div></details></section>)}
      <section className="panel eda-section"><h2>Individual SHAP values</h2>
        <label className="form-field"><span>Test observation (original dataset row)</span><select value={rowIndex} onChange={e => setRowIndex(Number(e.target.value))}>{result.models[0].shap_rows.map((r, i) => <option key={r.row} value={i}>Row {r.row}</option>)}</select></label>
        <div className="table-wrap flat"><table><thead><tr><th>Feature</th>{result.models.map(m => <th key={m.name}>{m.name}</th>)}</tr></thead><tbody>
          <tr><td>Base value (log-odds)</td>{result.models.map(m => <td key={m.name}>{m.shap_rows[rowIndex].base_value.toFixed(5)}</td>)}</tr>
          {result.features.map((f, j) => <tr key={f}><td>{f}</td>{result.models.map(m => <td key={m.name}>{m.shap_rows[rowIndex].values[j].toFixed(5)}</td>)}</tr>)}
          <tr><td>Predicted PD</td>{result.models.map(m => <td key={m.name}>{(100 * m.shap_rows[rowIndex].probability).toFixed(3)}%</td>)}</tr>
        </tbody></table></div>
      </section>
    </>}
  </section>
}
