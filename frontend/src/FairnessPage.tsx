import { useEffect, useRef, useState } from 'react'
import * as echarts from 'echarts'
type Config = { sensitiveColumns: string[]; semanticTypes: Record<string,string>; predictionType: string }
type Metric = number | null
type Group = {group:string; n:number; defaults:number; small_sample:boolean; acceptance_ci:number[]|null; default_rate_ci:number[]|null; calibration_curve:{pd:number;dr:number;n:number}[]} & Record<string, unknown>
type Result = {attribute:string; numeric:boolean; boundaries:number[]; prediction_type:string; n:number; excluded:number; target_acceptance:number; actual_acceptance:number; threshold:Metric; direction:string; groups:Group[]; summary:Record<string,Metric>; sweep:Record<string,Metric>[]}
const tabs = ['Overview','Decision fairness','Discrimination','Calibration','Threshold analysis'] as const
const fmt = (v:unknown, pct=false) => typeof v === 'number' ? (pct ? (100*v).toFixed(2)+'%' : v.toFixed(4)) : '—'
const labels: Record<string,string> = {parity_gap:'Demographic parity gap',disparate_impact:'Disparate impact',equal_opportunity_gap:'Equal opportunity gap',equalized_odds_gap:'Equalized odds gap',predictive_parity_gap:'Accepted default rate gap',auc_gap:'AUC gap',acceptance_rate:'Acceptance rate',good_acceptance:'Non-default acceptance',bad_acceptance:'Default acceptance',accepted_default_rate:'Accepted default rate',default_rate:'Default rate',auc:'AUC',gini:'Gini',ks:'KS',log_loss:'Log-loss',brier:'Brier score',mean_pd:'Mean PD',oe:'O/E',calibration_gap:'Calibration gap'}
const pctKeys = new Set(['acceptance_rate','good_acceptance','bad_acceptance','accepted_default_rate','default_rate','mean_pd','calibration_gap','parity_gap','equal_opportunity_gap','equalized_odds_gap','predictive_parity_gap'])
function Plot({option,visible}:{option:echarts.EChartsOption;visible:boolean}) {
  const ref=useRef<HTMLDivElement>(null)
  useEffect(()=>{if(!ref.current||!visible)return;const chart=echarts.init(ref.current);chart.setOption(option);const observer=new ResizeObserver(()=>chart.resize());observer.observe(ref.current);return()=>{observer.disconnect();chart.dispose()}},[option,visible])
  return <div ref={ref} style={{width:'100%',height:350}}/>
}
function GroupTable({groups,keys}:{groups:Group[];keys:string[]}) {
  return <div className="table-wrap flat"><table><thead><tr><th>Group</th><th>N</th><th>Defaults</th>{keys.map(k=><th key={k}>{labels[k]}</th>)}</tr></thead><tbody>{groups.map((g,i)=><tr key={i}><td>{g.group}{g.small_sample?' ⚠':''}</td><td>{g.n.toLocaleString()}</td><td>{g.defaults.toLocaleString()}</td>{keys.map(k=><td key={k}>{fmt(g[k],pctKeys.has(k))}{k==='acceptance_rate'&&g.acceptance_ci&&<small> ({g.acceptance_ci.map(v=>fmt(v,true)).join('–')})</small>}{k==='default_rate'&&g.default_rate_ci&&<small> ({g.default_rate_ci.map(v=>fmt(v,true)).join('–')})</small>}</td>)}</tr>)}</tbody></table></div>
}
export function FairnessPage({datasetId,config,ready,visible,onOpenValidation}:{datasetId?:string;config:Config;ready:boolean;visible:boolean;onOpenValidation:()=>void}) {
  const [attribute,setAttribute]=useState(config.sensitiveColumns[0]??'')
  const [acceptance,setAcceptance]=useState(70)
  const [bins,setBins]=useState(3)
  const [boundaries,setBoundaries]=useState('')
  const [applied,setApplied]=useState('')
  const [tab,setTab]=useState<typeof tabs[number]>('Overview')
  const [result,setResult]=useState<Result|null>(null)
  const [error,setError]=useState('')
  const [running,setRunning]=useState(false)
  const enabled=Boolean(datasetId&&ready&&attribute)
  useEffect(()=>{
    if(!enabled||!datasetId||!visible)return
    const controller=new AbortController()
    setRunning(true);setError('');setResult(null)
    const timer=window.setTimeout(async()=>{
      const body=new FormData()
      Object.entries({dataset_id:datasetId,config:JSON.stringify(config),attribute,acceptance:String(acceptance/100),bins:String(bins),boundaries:applied}).forEach(([k,v])=>body.append(k,v))
      try {
        const response=await fetch('http://localhost:8000/fairness/run',{method:'POST',body,signal:controller.signal})
        const data=await response.json()
        if(!response.ok)throw Error(typeof data.detail==='string'?data.detail:'Fairness analysis failed.')
        if(!controller.signal.aborted)setResult(data as Result)
      }catch(e){if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Fairness analysis failed.')}
      finally{if(!controller.signal.aborted)setRunning(false)}
    },250)
    return()=>{window.clearTimeout(timer);controller.abort()}
  },[enabled,datasetId,config,attribute,acceptance,bins,applied,visible])
  const pd=config.predictionType==='pd'
  return <section className="page-content eda-page">
    <div className="analysis-page-header"><div><p className="eyebrow">Fairness</p><h1>Fairness analysis</h1><p>Descriptive subgroup diagnostics for the submitted model.</p></div></div>
    {!enabled?<section className="panel analysis-run-card"><h2>Configure sensitive attributes</h2><p>Complete Validation and select at least one sensitive attribute.</p><button className="secondary-button" onClick={onOpenValidation}>Open setup</button></section>:<>
      <section className="panel eda-section"><div className="form-grid">
        <label className="form-field"><span>Sensitive attribute</span><select value={attribute} onChange={e=>{setAttribute(e.target.value);setBoundaries('');setApplied('');setBins(3)}}>{config.sensitiveColumns.map(c=><option key={c}>{c}</option>)}</select></label>
        <label className="form-field"><span>Target acceptance: {acceptance}%</span><input type="range" min="0" max="100" step="1" value={acceptance} onChange={e=>setAcceptance(Number(e.target.value))}/></label>
        {(config.semanticTypes[attribute]==='continuous'||config.semanticTypes[attribute]==='ordinal')&&<><label className="form-field"><span>Quantile groups</span><select value={bins} onChange={e=>{setBins(Number(e.target.value));setBoundaries('');setApplied('')}}>{Array.from({length:9},(_,i)=>i+2).map(n=><option key={n}>{n}</option>)}</select></label>
        <label className="form-field"><span>Custom boundaries (comma-separated)</span><input value={boundaries} onChange={e=>setBoundaries(e.target.value)} placeholder="e.g. 25, 45"/><button className="secondary-button" onClick={()=>setApplied(boundaries)}>Apply boundaries</button></label></>}
      </div><p className="eda-muted">One common cutoff; ties are never split. Nearest attainable acceptance rate, lower acceptance on equal distance. This is diagnostic only, not a decision policy or legal conclusion.</p></section>
      {running&&<p role="status">Calculating fairness metrics…</p>}{error&&<div className="message error-message">{error}</div>}
      {result&&<>
        <section className="panel eda-section"><p>Eligible rows: {result.n.toLocaleString()} · Excluded missing/invalid target or prediction: {result.excluded.toLocaleString()} · Actual acceptance: {fmt(result.actual_acceptance,true)} · Cutoff: {result.threshold===null?'Accept none':result.direction+' '+String(result.threshold)}</p>{result.numeric&&<p>Effective boundaries: {result.boundaries.join(', ')||'None (one group)'}</p>}<p className="eda-muted">⚠ Small sample: fewer than 100 rows or fewer than 20 observations in either target class. Rate intervals are 95% Wilson intervals, not simultaneous inference. Undefined metrics are shown as —.</p></section>
        <div className="eda-tabs">{tabs.map(t=><button key={t} className={tab===t?'primary-button':'secondary-button'} onClick={()=>setTab(t)}>{t}</button>)}</div>
        <section className="panel eda-section">
          {tab==='Overview'&&<><div className="overview-summary-grid">{Object.entries(result.summary).map(([k,v])=><article key={k} className="metric-card"><span>{labels[k]}</span><strong>{fmt(v,pctKeys.has(k))}</strong></article>)}</div><GroupTable groups={result.groups} keys={['acceptance_rate','default_rate','auc',...(pd?['oe']:[])]}/></>}
          {tab==='Decision fairness'&&<><GroupTable groups={result.groups} keys={['acceptance_rate','good_acceptance','bad_acceptance','accepted_default_rate']}/><Plot visible={visible} option={{tooltip:{trigger:'axis'},xAxis:{type:'category',data:result.groups.map(g=>g.group),axisLabel:{rotate:25}},yAxis:{type:'value',min:0,max:1},series:[{type:'bar',name:'Acceptance rate',data:result.groups.map(g=>g.acceptance_rate as number|null)}]}}/></>}
          {tab==='Discrimination'&&<GroupTable groups={result.groups} keys={['auc','gini','ks',...(pd?['log_loss','brier']:[])]}/>}
          {tab==='Calibration'&&(pd?<><GroupTable groups={result.groups} keys={['mean_pd','default_rate','oe','calibration_gap']}/><Plot visible={visible} option={{tooltip:{trigger:'item'},legend:{type:'scroll'},xAxis:{type:'value',name:'Mean PD',min:0,max:1},yAxis:{type:'value',name:'Observed DR',min:0,max:1},series:[{name:'Perfect calibration',type:'line',data:[[0,0],[1,1]],symbol:'none',lineStyle:{type:'dashed'}},...result.groups.map(g=>({name:g.group,type:'line' as const,data:g.calibration_curve.map(p=>[p.pd,p.dr])}))]}}/></>:<p>Calibration requires PD predictions.</p>)}
          {tab==='Threshold analysis'&&<><Plot visible={visible} option={{tooltip:{trigger:'axis'},legend:{type:'scroll'},xAxis:{type:'value',name:'Actual acceptance',min:0,max:1},yAxis:{type:'value',min:0,max:1},series:['disparate_impact','parity_gap','equal_opportunity_gap','equalized_odds_gap','predictive_parity_gap'].map(k=>({name:labels[k],type:'line' as const,data:result.sweep.map(s=>[s.actual,s[k]]),...(k==='disparate_impact'?{markLine:{data:[{yAxis:0.8}]}}:{})}))}}/><p className="eda-muted">0.8 is a diagnostic reference, not a legal compliance threshold. Gaps omit undefined groups; equalized odds requires both class-conditional gaps.</p></>}
        </section>
      </>}
    </>}
  </section>
}
