'use client';
import { useCallback, useEffect, useRef, useState } from 'react';
import Dashboard from '@/components/Dashboard';
import Live from '@/components/Live';
import PointCloud from '@/components/PointCloud';
import Timeline from '@/components/Timeline';
import Viewport, { type Selection, type Tool } from '@/components/Viewport';
import { api, fileUrl, follow, METHOD_STYLE, post, type Job, type Operation, type Plan, type Project } from '@/lib/api';

const VIEWS = ['rgb', 'depth', 'flow', 'segmentation', 'pose', '3d'] as const;
const TOOLS: [Tool, string][] = [['view', 'View'], ['point', '+ Point'], ['exclude', '− Point'], ['box', 'Box'], ['brush', 'Brush']];
const PRESETS: [string, string, Record<string, unknown>][] = [
  ['Object eraser', 'remove_object', {}], ['Move object', 'move_object', {}], ['Generative fill', 'generate_object', { prompt: 'a red leather jacket' }],
  ['Background', 'replace_background', { prompt: 'Tokyo street at night, neon lights' }], ['Restyle', 'stylize', {}],
  ['Recolour', 'recolor', {}], ['Relight', 'relight', {}], ['Golden hour', 'grade', { look: 'golden_hour' }], ['Night', 'grade', { look: 'night' }],
  ['Sci-fi', 'grade', { look: 'sci_fi' }], ['Snow', 'snow', {}], ['Rain', 'rain', {}], ['Fog', 'fog', {}],
  ['Depth of field', 'depth_of_field', {}], ['Film grain', 'grain', {}], ['Isolate', 'isolate', {}],
];
const CHOICES: Record<string, string[]> = { look: ['golden_hour', 'night', 'teal_orange', 'noir', 'vintage', 'sci_fi'], quality: ['per_frame', 'fast'] };
const RANGES: Record<string, [number, number, number]> = { amount: [0, 1, 0.05], strength: [0.2, 1, 0.05], focus: [0, 1, 0.05],
  relight: [0, 1, 0.05], azimuth: [-90, 90, 5], elevation: [0, 80, 5], warmth: [-1, 1, 0.1], dilate: [1, 31, 2], dx: [-0.8, 0.8, 0.05], dy: [-0.8, 0.8, 0.05], scale: [0.5, 2, 0.05] };

export default function Page() {
  const [tab, setTab] = useState<'editor' | 'live' | 'research'>('editor');
  const [projects, setProjects] = useState<{ id: string; name: string }[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [operations, setOperations] = useState<Record<string, Operation>>({});
  const [models, setModels] = useState<any>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [tool, setTool] = useState<Tool>('view');
  const [compare, setCompare] = useState(false);
  const [showMasks, setShowMasks] = useState(true);
  const [brushRadius, setBrushRadius] = useState(16);
  const [view, setView] = useState<(typeof VIEWS)[number]>('rgb');
  const [analysis, setAnalysis] = useState<any>(null);
  const [info, setInfo] = useState<any>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState('');
  const [instruction, setInstruction] = useState('');
  const [plan, setPlan] = useState<Plan | null>(null);
  const [effect, setEffect] = useState<{ name: string; params: Record<string, any> } | null>(null);
  const [keyframes, setKeyframes] = useState<number[][]>([]);
  const [opacity, setOpacity] = useState(1);
  const [trim, setTrim] = useState([0, 0]);
  const [exp, setExp] = useState({ container: 'mp4', aspect: 'source', resolution: '', fit: 'pad', label_ai: true });
  const [downloads, setDownloads] = useState<string[]>([]);
  const [importStart, setImportStart] = useState(0);
  const [authorized, setAuthorized] = useState(false);
  const [category, setCategory] = useState('top');
  const current = useRef<string | null>(null);

  const busy = !!job && (job.state === 'queued' || job.state === 'running');
  const report = (e: unknown) => setError(e instanceof Error ? e.message : String(e));

  const reload = useCallback(async (id = current.current) => {
    if (!id) return;
    const p = await api<Project>(`/api/projects/${id}`);
    if (current.current === id) setProject(p);
    return p;
  }, []);

  async function open(id: string) {
    current.current = id;
    const p = await reload(id);
    setFrame(0); setPlaying(false); setSelected([]); setPlan(null); setView('rgb'); setAnalysis(null); setInfo(null);
    setDownloads([]); setKeyframes([]); setJob(null); setError('');
    if (p) setTrim([0, p.frames - 1]);
  }

  useEffect(() => {
    api('/api/operations').then(setOperations).catch(report);
    api('/api/models').then(setModels).catch(() => {});
    api<any[]>('/api/projects').then(list => { setProjects(list); if (list[0]) open(list[0].id); }).catch(report);
  }, []);

  /** Run a queued server job and report progress; returns its result, or undefined if it failed. */
  async function run(request: () => Promise<Job>) {
    setError('');
    try {
      return await follow(await request(), setJob);
    } catch (e) {
      report(e);
    } finally {
      await reload().catch(report);
    }
  }

  async function upload(file: File) {
    setError('');
    setJob({ id: '', kind: 'import', state: 'running', progress: 0.3 });
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('start', String(importStart));
      const p = await api<Project>('/api/projects', { method: 'POST', body: form });
      setProjects(list => [p, ...list]);
      setTab('editor');
      await open(p.id);
    } catch (e) { report(e); setJob(null); }
  }

  const pid = project?.id;
  const select = (s: Selection) => {
    const object_id = selected.length === 1 ? selected[0] : undefined;
    run(() => post(`/api/projects/${pid}/objects`, { frame, ...s, object_id })).then(r => r && setSelected([r.id]));
  };

  async function changeView(v: (typeof VIEWS)[number]) {
    setView(v); setAnalysis(null);
    if (v === 'rgb') return;
    const result = await run(() => post(`/api/projects/${pid}/analysis`, { kind: v === '3d' ? 'pointcloud' : v, frame }));
    if (result) setAnalysis(result); else setView('rgb');
  }

  const steps = async (list: unknown[], extra: object = {}) => {
    const done = await run(() => post(`/api/projects/${pid}/edits`, { steps: list, frame, objects: selected, ...extra }));
    if (done) { setPlan(null); setView('rgb'); setAnalysis(null); setKeyframes([]); }
  };

  const history = (action: string, version?: string) => post(`/api/projects/${pid}/history/${action}`, { version }).then(() => reload()).catch(report);

  const exportSettings = () => ({ ...exp, resolution: exp.resolution ? +exp.resolution : null, start_frame: trim[0], end_frame: trim[1] });

  async function doExport(kind: string) {
    const result = await run(() => post(`/api/projects/${pid}/export`, { kind, frame, ...exportSettings(),
      object_id: kind !== 'video' && selected.length === 1 ? selected[0] : null }));
    if (result) setDownloads(d => [...new Set([result.file, ...d])]);
  }

  const sendFile = async (path: string, fields: Record<string, string | Blob>) => {
    const form = new FormData();
    Object.entries(fields).forEach(([k, v]) => form.append(k, v));
    return run(() => api(`/api/projects/${pid}/${path}`, { method: 'POST', body: form }));
  };

  const metrics = project?.versions.find(v => v.id === project.head)?.metrics;

  return (
    <main className="min-h-screen">
      <header className="flex flex-wrap items-center gap-3 border-b border-line px-4 py-2">
        <h1 className="text-lg font-bold tracking-tight">Reel<span className="text-accent">Act</span></h1>
        <nav className="flex gap-1">{(['editor', 'live', 'research'] as const).map(t =>
          <button key={t} className={`btn ${tab === t ? 'border-accent' : ''}`} onClick={() => setTab(t)}>{t === 'live' ? 'Live camera' : t === 'research' ? 'Research dashboard' : 'Editor'}</button>)}</nav>
        <span className="chip ml-auto text-mint border-mint/40">Local processing · no cloud</span>
        <label className="text-muted">from <input type="number" min={0} step={0.5} value={importStart} onChange={e => setImportStart(+e.target.value)} className="field !w-16" /> s</label>
        <label className="btn-accent">Import video<input type="file" accept="video/*" hidden onChange={e => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ''; }} /></label>
      </header>

      {(busy || error) && <div className="mx-3 mt-2 space-y-1" aria-live="polite">
        {busy && <div className="panel !py-2 flex items-center gap-3"><span className="w-32">{job!.kind}</span>
          <div className="h-1.5 flex-1 rounded bg-ink"><div className="h-full rounded bg-accent transition-all" style={{ width: `${job!.progress * 100}%` }} /></div>
          <span className="tabular-nums">{Math.round(job!.progress * 100)}%</span>
          {job!.id && <button className="btn" onClick={() => post(`/api/jobs/${job!.id}/cancel`)}>Cancel</button>}</div>}
        {error && <div role="alert" className="panel !py-2 border-rose-500/60 text-rose-300 flex justify-between">{error}<button onClick={() => setError('')}>✕</button></div>}
      </div>}

      {tab === 'live' && <Live onRecorded={upload} />}
      {tab === 'research' && <Dashboard project={project} />}
      {tab === 'editor' && !project && <div className="m-10 text-center text-muted">Import a video to start. A synthetic sample is in <code>samples/</code>.</div>}

      {tab === 'editor' && project && <div className="p-3 space-y-3">
        <div className="grid gap-3 lg:grid-cols-[280px_1fr_300px]">
          <aside className="space-y-3 min-w-0">
            <section className="panel"><h2 className="title">Media library</h2>
              <select className="field" value={project.id} onChange={e => open(e.target.value)} disabled={busy}>
                {projects.map(p => <option key={p.id} value={p.id}>{p.name} · {p.id.slice(0, 4)}</option>)}</select>
              <div className="mt-2 flex justify-between text-muted"><span>{project.width}×{project.height}</span>
                <button className="hover:text-rose-400" disabled={busy} onClick={async () => {
                  if (!confirm(`Permanently delete "${project.name}" and all its files?`)) return;
                  await api(`/api/projects/${project.id}`, { method: 'DELETE' }).catch(report);
                  const list = await api<any[]>('/api/projects'); setProjects(list); current.current = null; setProject(null); if (list[0]) open(list[0].id);
                }}>Delete project</button></div>
            </section>
            <section className="panel"><h2 className="title">AI instruction</h2>
              <textarea className="field h-20 resize-y" placeholder="Change my black jacket into a red leather jacket, then make it snow"
                value={instruction} onChange={e => setInstruction(e.target.value)} />
              <button className="btn-accent w-full mt-2" disabled={busy || !instruction.trim()} onClick={async () => {
                setPlan(null);
                const result = await run(() => post(`/api/projects/${pid}/plan`, { instruction, frame }));
                if (result) setPlan(result);
              }}>Plan edit</button>
              {plan && <div className="mt-2 space-y-2">
                <p className="text-muted">Planned by {plan.planner}. Review before rendering.</p>
                {plan.warning && <p className="text-amber-300">{plan.warning}</p>}
                {plan.steps.length === 0 && <p className="text-amber-300">No supported operation matched.</p>}
                {plan.steps.map((s, i) => <div key={i} className="rounded-md border border-line p-2 space-y-1">
                  <div className="flex justify-between gap-2"><b>{s.label}</b><button onClick={() => setPlan({ ...plan, steps: plan.steps.filter((_, j) => j !== i) })}>✕</button></div>
                  <span className={`chip ${METHOD_STYLE[s.method]}`}>{s.method}</span>
                  {s.target !== null && <label className="block text-muted">target<input className="field" value={s.target ?? ''} onChange={e =>
                    setPlan({ ...plan, steps: plan.steps.map((x, j) => j === i ? { ...x, target: e.target.value } : x) })} /></label>}
                  {'prompt' in s.params && <label className="block text-muted">prompt<input className="field" value={s.params.prompt ?? ''} onChange={e =>
                    setPlan({ ...plan, steps: plan.steps.map((x, j) => j === i ? { ...x, params: { ...x.params, prompt: e.target.value } } : x) })} /></label>}
                </div>)}
                {plan.steps.length > 0 && <button className="btn-accent w-full" disabled={busy} onClick={() => steps(plan.steps, { objects: selected.length ? selected : null })}>Approve and render</button>}
              </div>}
            </section>
            <section className="panel"><h2 className="title">AI tools</h2>
              <div className="flex flex-wrap gap-1">{PRESETS.map(([label, name, params]) =>
                <button key={label} className="btn" disabled={!operations[name]} onClick={() => { setEffect({ name, params: { ...operations[name].params, ...params } }); setKeyframes([]); setOpacity(1); }}>{label}</button>)}</div>
              {effect && operations[effect.name] && <div className="mt-2 space-y-2 rounded-md border border-line p-2">
                <div className="flex justify-between"><b>{operations[effect.name].label}</b><button onClick={() => setEffect(null)}>✕</button></div>
                <span className={`chip ${METHOD_STYLE[operations[effect.name].method]}`}>{operations[effect.name].method}</span>
                {operations[effect.name].needs_mask && <p className="text-muted">{selected.length ? `Applies to ${selected.length} selected object(s).` : 'Select an object first.'}
                  {effect.name === 'replace_background' && ' The selection is kept as foreground.'}</p>}
                {Object.entries(effect.params).map(([key, value]) => {
                  const set = (v: unknown) => setEffect({ ...effect, params: { ...effect.params, [key]: v } });
                  if (key === 'seed') return null;
                  if (CHOICES[key]) return <label key={key} className="block text-muted">{key}<select className="field" value={value} onChange={e => set(e.target.value)}>{CHOICES[key].map(c => <option key={c}>{c}</option>)}</select></label>;
                  if (typeof value === 'boolean') return <label key={key} className="flex gap-2 text-muted"><input type="checkbox" checked={value} onChange={e => set(e.target.checked)} />{key}</label>;
                  if (RANGES[key]) return <label key={key} className="block text-muted">{key} {value ?? 'auto'}<input type="range" min={RANGES[key][0]} max={RANGES[key][1]} step={RANGES[key][2]} value={value ?? 0.75} onChange={e => set(+e.target.value)} /></label>;
                  return <label key={key} className="block text-muted">{key}<input className="field" value={value ?? ''} onChange={e => set(e.target.value)} /></label>;
                })}
                <label className="block text-muted">layer opacity {Math.round(opacity * 100)}%<input type="range" min={0} max={1} step={0.05} value={opacity} onChange={e => setOpacity(+e.target.value)} /></label>
                <div className="flex gap-2"><button className="btn" onClick={() => setKeyframes(k => [...k.filter(x => x[0] !== frame), [frame, opacity]].sort((a, b) => a[0] - b[0]))}>Key at frame</button>
                  {keyframes.length > 0 && <button className="btn" onClick={() => setKeyframes([])}>Clear {keyframes.length}</button>}</div>
                <button className="btn-accent w-full" disabled={busy || (operations[effect.name].needs_mask && !selected.length)}
                  onClick={() => steps([{ operation: effect.name, params: effect.params }], { keyframes: keyframes.length ? keyframes : opacity < 1 ? [[0, opacity]] : null })}>Apply</button>
                {effect.name === 'replace_background' && <label className="block text-muted">or upload a background<input type="file" accept="image/*" className="field" disabled={busy || !selected.length}
                  onChange={e => { const f = e.target.files?.[0]; if (f) sendFile('background', { image: f, objects: selected.join(',') }); e.target.value = ''; }} /></label>}
              </div>}
            </section>
            <section className="panel"><h2 className="title">Virtual try-on (WearAct)</h2>
              {models?.tryon.available ? <>
                <select className="field" value={category} onChange={e => setCategory(e.target.value)}>{['top', 'jacket', 'dress', 'outfit'].map(c => <option key={c}>{c}</option>)}</select>
                <label className="block text-muted mt-2">Reference garment<input type="file" accept="image/*" className="field" disabled={busy}
                  onChange={e => { const f = e.target.files?.[0]; if (f) sendFile('tryon', { garment: f, category }); e.target.value = ''; }} /></label>
                <p className="text-muted mt-1">Non-commercial licence (CC BY-NC-ND).</p>
              </> : <p className="text-amber-300">Not installed, so reference-garment try-on is unavailable. {models?.tryon.how}</p>}
            </section>
          </aside>

          <div className="min-w-0 space-y-2">
            <div className="flex flex-wrap items-center gap-1">
              {VIEWS.map(v => <button key={v} className={`btn uppercase ${view === v ? 'border-accent' : ''}`} disabled={busy} onClick={() => changeView(v)}>{v}</button>)}
              <span className="mx-2 h-5 w-px bg-line" />
              {TOOLS.map(([t, label]) => <button key={t} className={`btn ${tool === t ? 'border-accent bg-accent/20' : ''}`} onClick={() => { setTool(t); setPlaying(false); }}>{label}</button>)}
              {tool === 'brush' && <label className="flex items-center gap-1 text-muted">size<input type="range" min={2} max={80} value={brushRadius}
                aria-label="Brush size" className="w-24" onChange={e => setBrushRadius(+e.target.value)} />{brushRadius}px</label>}
              <label className="ml-auto flex gap-1"><input type="checkbox" checked={compare} onChange={e => setCompare(e.target.checked)} />Compare</label>
              <label className="flex gap-1"><input type="checkbox" checked={showMasks} onChange={e => setShowMasks(e.target.checked)} />Masks</label>
            </div>
            {view === '3d' && analysis?.file ? <PointCloud url={`${fileUrl(project.id, analysis.file)}?t=${analysis.count}-${frame}`} /> :
              <Viewport project={project} frame={frame} setFrame={setFrame} playing={playing} setPlaying={setPlaying} tool={tool} brushRadius={brushRadius} compare={compare}
                showMasks={showMasks} analysisFile={view !== 'rgb' && view !== '3d' ? analysis?.file ?? null : null} onSelect={select} />}
            {analysis?.note && <p className="text-muted text-center">{analysis.note}</p>}
            <div className="flex flex-wrap gap-2 justify-center">
              <button className="btn" disabled={busy} onClick={() => run(() => post(`/api/projects/${pid}/analysis`, { kind: 'camera' })).then(r => r && setInfo(r))}>Camera motion</button>
              <button className="btn" disabled={busy} onClick={() => run(() => post(`/api/projects/${pid}/analysis`, { kind: 'action' })).then(r => r && setInfo(r))}>Recognise action</button>
              <button className="btn" disabled={busy || !project.objects.length} onClick={() => run(() => post(`/api/projects/${pid}/analysis`, { kind: 'scene_graph', frame })).then(r => r && setInfo(r))}>Scene graph</button>
            </div>
            {info && <section className="panel"><div className="flex justify-between"><h2 className="title">{info.kind.replace('_', ' ')}</h2><button onClick={() => setInfo(null)}>✕</button></div>
              {info.predictions?.map((p: any) => <p key={p.label}>{p.label} — {(p.probability * 100).toFixed(0)}%</p>)}
              {info.trajectory && <svg viewBox="-100 -60 200 120" className="h-32 w-full bg-ink rounded"><polyline fill="none" stroke="#43d9ad" strokeWidth="1"
                points={info.trajectory.map((p: number[]) => p.join(',')).join(' ')} /></svg>}
              {info.edges?.map((e: any, i: number) => <p key={i}>{e.from} is {e.relations.join(', ')} {e.to}</p>)}
              {info.edges?.length === 0 && <p>Fewer than two objects on this frame.</p>}
              {info.note && <p className="text-muted">{info.note}</p>}</section>}
            {metrics && <section className="panel flex flex-wrap gap-x-5 gap-y-1 tabular-nums">
              <span className="text-muted">Current edit:</span><span>warp error {metrics.warping_error_original} → {metrics.warping_error_edited}</span>
              <span>SSIM {metrics.ssim_vs_original}</span>{metrics.psnr_preserved_region_db && <span>preserved {metrics.psnr_preserved_region_db} dB</span>}
              {metrics.clip_alignment_after && <span>CLIP {metrics.clip_alignment_before} → {metrics.clip_alignment_after}</span>}
              {metrics.flags.map((f: string) => <span key={f} className="text-amber-300">{f}</span>)}</section>}
          </div>

          <aside className="space-y-3 min-w-0">
            <section className="panel"><h2 className="title">Object inspector</h2>
              <div className="flex gap-2"><input className="field" placeholder="text: jacket, chair…" id="find" onKeyDown={e => { if (e.key === 'Enter') (e.currentTarget.nextSibling as HTMLButtonElement).click(); }} />
                <button className="btn" disabled={busy} onClick={e => { const text = (e.currentTarget.previousSibling as HTMLInputElement).value.trim();
                  if (text) run(() => post(`/api/projects/${pid}/objects`, { frame, text })).then(r => r && setSelected([r.id])); }}>Find</button></div>
              <button className="btn w-full mt-2" disabled={busy} onClick={() => run(() => post(`/api/projects/${pid}/objects`, { frame, auto: true }))}>Auto-detect objects</button>
              <ul className="mt-2 space-y-1">{project.objects.map(o => <li key={o.id} className={`flex items-center gap-2 rounded-md border p-1.5 ${selected.includes(o.id) ? 'border-accent' : 'border-line'}`}>
                <input type="checkbox" checked={selected.includes(o.id)} aria-label={`Select ${o.label}`} onChange={e => setSelected(s => e.target.checked ? [...s, o.id] : s.filter(x => x !== o.id))} />
                <span className="h-3 w-3 rounded-full shrink-0" style={{ background: o.color }} />
                <input className="min-w-0 flex-1 bg-transparent" defaultValue={o.label} onBlur={e => e.target.value !== o.label && post(`/api/projects/${pid}/objects/${o.id}`, { label: e.target.value }, 'PATCH').then(() => reload()).catch(report)} />
                <span className="text-muted tabular-nums" title="SAM 2 presence confidence">{o.confidence.toFixed(2)}</span>
                <button disabled={busy} onClick={() => api(`/api/projects/${pid}/objects/${o.id}`, { method: 'DELETE' }).then(() => { setSelected(s => s.filter(x => x !== o.id)); reload(); }).catch(report)}>✕</button>
              </li>)}</ul>
              <p className="text-muted mt-2">{selected.length === 1 ? 'Point or box corrects the selected object; brush paints more onto it. Untick it to add a new one.' : 'Point, box or brush adds a new object.'}</p>
              <label className="mt-2 flex gap-2 items-start"><input type="checkbox" checked={project.consent} onChange={e => post(`/api/projects/${pid}/consent`, { consent: e.target.checked }).then(() => reload()).catch(report)} />
                <span>I have consent from the people shown to edit their appearance.</span></label>
            </section>
            <section className="panel"><h2 className="title">History</h2>
              <div className="flex gap-2 mb-2"><button className="btn flex-1" disabled={busy || project.head === 'v0'} onClick={() => history('undo')}>Undo</button>
                <button className="btn flex-1" disabled={busy || !project.redo.length} onClick={() => history('redo')}>Redo</button></div>
              <ol className="space-y-1 max-h-48 overflow-auto">{project.versions.map(v => <li key={v.id}>
                <button className={`w-full text-left rounded px-2 py-1 ${v.id === project.head ? 'bg-accent/25' : 'hover:bg-raised'}`} disabled={busy} onClick={() => history('checkout', v.id)}>
                  {v.label}{v.params?.prompt ? <span className="text-muted"> · {String(v.params.prompt)}</span> : null}</button></li>)}</ol>
            </section>
            <section className="panel space-y-2"><h2 className="title">Export</h2>
              <div className="grid grid-cols-2 gap-2">
                <select className="field" value={exp.aspect} onChange={e => setExp({ ...exp, aspect: e.target.value })}>{['source', '9:16', '16:9', '1:1', '4:5'].map(a => <option key={a}>{a}</option>)}</select>
                <select className="field" value={exp.resolution} onChange={e => setExp({ ...exp, resolution: e.target.value })}><option value="">source size</option>{['480', '720', '1080'].map(r => <option key={r} value={r}>{r}p</option>)}</select>
                <select className="field" value={exp.container} onChange={e => setExp({ ...exp, container: e.target.value })}><option>mp4</option><option>mov</option></select>
                <select className="field" value={exp.fit} onChange={e => setExp({ ...exp, fit: e.target.value })}><option value="pad">letterbox</option><option value="crop">centre crop</option><option value="extend">extend (generative)</option></select>
              </div>
              <label className="flex gap-2"><input type="checkbox" checked={exp.label_ai} onChange={e => setExp({ ...exp, label_ai: e.target.checked })} />“AI-edited” label</label>
              <p className="text-muted">Upscaled sizes add no detail beyond {project.width}×{project.height}.</p>
              <button className="btn-accent w-full" disabled={busy} onClick={() => doExport('video')}>Export video</button>
              <div className="flex flex-wrap gap-1">{['frame', 'masks', 'depth', 'transparent', 'pointcloud', 'project', 'history'].map(k => <button key={k} className="btn" disabled={busy} onClick={() => doExport(k)}>{k}</button>)}</div>
              <label className="flex gap-2 text-muted"><input type="checkbox" checked={authorized} onChange={e => setAuthorized(e.target.checked)} />I am authorised to use replacement audio</label>
              <input type="file" accept="audio/*" className="field" disabled={busy || !authorized} onChange={async e => { const f = e.target.files?.[0]; e.target.value = '';
                if (f) { const r = await sendFile('audio', { audio: f, authorized: 'true', settings: JSON.stringify(exportSettings()) }); if (r) setDownloads(d => [...new Set([r.file, ...d])]); } }} />
              <ul>{downloads.map(f => <li key={f}><a className="text-mint underline break-all" href={fileUrl(project.id, f)} target="_blank" rel="noreferrer">{f.split('/').pop()}</a></li>)}</ul>
            </section>
          </aside>
        </div>
        <Timeline project={project} frame={frame} setFrame={f => { setPlaying(false); setFrame(f); }} trim={trim} setTrim={setTrim} keyframes={keyframes} checkout={v => history('checkout', v)} />
      </div>}
    </main>
  );
}
