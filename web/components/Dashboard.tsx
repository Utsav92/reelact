'use client';
import { useEffect, useState } from 'react';
import { api, type Project } from '@/lib/api';

export default function Dashboard({ project }: { project: Project | null }) {
  const [status, setStatus] = useState<any>(null);
  const [models, setModels] = useState<any>(null);
  const [bench, setBench] = useState<any>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const poll = () => api('/api/status').then(s => { setStatus(s); setError(''); }).catch(e => setError(e.message));
    poll();
    api('/api/models').then(setModels).catch(() => {});
    api('/api/benchmark').then(setBench).catch(() => {});
    const id = setInterval(poll, 2000);
    return () => clearInterval(id);
  }, []);
  const rows = (o: Record<string, any>) => Object.entries(o).map(([k, v]) => (
    <tr key={k} className="border-t border-line"><td className="py-1 pr-4 text-muted">{k}</td>
      <td className="tabular-nums">{typeof v === 'object' ? JSON.stringify(v) : String(v)}</td></tr>));
  return (
    <div className="grid gap-3 p-3 lg:grid-cols-2">
      {error && <p className="text-rose-400 col-span-full">{error}</p>}
      <section className="panel"><h2 className="title">Runtime</h2>
        {status && <table className="w-full"><tbody>{rows({ chip: status.chip, memory_gb: status.memory_gb, device: status.device,
          resident_models: status.loaded.join(', ') || 'none', disk_free_gb: status.disk_free_gb, cloud_processing: status.cloud_processing,
          ...status.memory })}</tbody></table>}</section>
      <section className="panel"><h2 className="title">Latency (last run) and load time</h2>
        {status && <table className="w-full"><tbody>
          {Object.entries<any>(status.timings).map(([k, t]) => <tr key={k} className="border-t border-line"><td className="text-muted py-1">{k}</td>
            <td className="tabular-nums">{t.seconds} s · {t.frames} frames · {t.ms_per_frame} ms/frame</td></tr>)}
          {rows(Object.fromEntries(Object.entries(status.load_seconds).map(([k, v]) => [`load ${k}`, `${v} s`])))}
          {rows(status.errors)}
        </tbody></table>}</section>
      <section className="panel col-span-full"><h2 className="title">Temporal consistency (this project)</h2>
        <table className="w-full text-left"><thead className="text-muted"><tr><th>Edit</th><th>Method</th><th>Render s</th><th>Warp err (orig → edit)</th><th>SSIM</th><th>Preserved PSNR</th><th>Flags</th></tr></thead>
          <tbody>{project?.versions.filter(v => v.metrics).map(v => <tr key={v.id} className="border-t border-line tabular-nums">
            <td className="py-1">{v.operation}</td><td>{v.method}</td><td>{v.seconds}</td>
            <td>{v.metrics!.warping_error_original} → {v.metrics!.warping_error_edited}</td><td>{v.metrics!.ssim_vs_original}</td>
            <td>{v.metrics!.psnr_preserved_region_db ?? '–'}</td><td className="text-amber-300">{v.metrics!.flags.join(' ')}</td></tr>)}</tbody></table>
        <p className="text-muted mt-2">These measure stability and preservation, not whether the edit looks right. Review the frames.</p></section>
      <section className="panel col-span-full"><h2 className="title">Model compatibility</h2>
        <table className="w-full text-left"><tbody>{models?.models.map((m: any) => <tr key={m.model} className="border-t border-line align-top">
          <td className="py-1 pr-3 text-muted">{m.role}</td><td className="pr-3">{m.model}</td>
          <td className={`pr-3 ${m.status === 'ready' ? 'text-mint' : 'text-amber-300'}`}>{m.status}</td><td className="text-muted">{m.note}</td></tr>)}</tbody></table></section>
      <section className="panel col-span-full"><h2 className="title">Benchmark {bench?.when ? `· ${bench.chip} · ${bench.when}` : '(run scripts/benchmark.py)'}</h2>
        {bench?.results && <table className="w-full"><tbody>{rows(bench.results)}</tbody></table>}</section>
    </div>
  );
}
