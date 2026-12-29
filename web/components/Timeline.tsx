'use client';
import { METHOD_STYLE, type Project } from '@/lib/api';

type Props = { project: Project; frame: number; setFrame: (f: number) => void; trim: number[]; setTrim: (t: number[]) => void;
  keyframes: number[][]; checkout: (v: string) => void };

export default function Timeline({ project, frame, setFrame, trim, setTrim, keyframes, checkout }: Props) {
  const n = project.frames;
  const left = (f: number) => `${(f / Math.max(n - 1, 1)) * 100}%`;
  const chain: string[] = [];
  for (let id: string | null = project.head; id; id = project.versions.find(v => v.id === id)!.parent) chain.unshift(id);
  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setFrame(Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (n - 1)));
  };
  const Track = ({ name, children }: { name: string; children?: React.ReactNode }) => (
    <div className="flex items-center gap-2">
      <span className="w-28 shrink-0 truncate text-muted text-[11px]">{name}</span>
      <div className="relative h-5 flex-1 rounded bg-ink overflow-hidden cursor-pointer" onClick={seek}>
        {children}
        <div className="absolute inset-y-0 w-px bg-white" style={{ left: left(frame) }} />
      </div>
    </div>
  );
  return (
    <section className="panel space-y-1">
      <div className="flex items-center justify-between">
        <h2 className="title mb-0">Timeline · {(n / project.fps).toFixed(1)} s · {project.fps} fps</h2>
        <div className="flex gap-2 items-center text-muted">
          <button className="btn" onClick={() => setTrim([Math.min(frame, trim[1]), trim[1]])}>Set in</button>
          <button className="btn" onClick={() => setTrim([trim[0], Math.max(frame, trim[0])])}>Set out</button>
          <span className="tabular-nums">export {trim[0] + 1}–{trim[1] + 1}</span>
        </div>
      </div>
      <Track name="Video">
        <div className="absolute inset-y-0 bg-accent/30" style={{ left: left(trim[0]), right: `calc(100% - ${left(trim[1])})` }} />
        {project.cuts.slice(1).map(c => <div key={c} className="absolute inset-y-0 w-0.5 bg-rose-400" style={{ left: left(c) }} title="Scene cut" />)}
      </Track>
      {chain.slice(1).map(id => {
        const v = project.versions.find(x => x.id === id)!;
        return <Track key={id} name={v.operation}>
          <button className={`absolute inset-0 border px-2 text-left text-[10px] ${METHOD_STYLE[v.method]}`} onClick={e => { e.stopPropagation(); checkout(id); }}>
            {v.label} · {v.method}{id === project.head ? ' · head' : ''}
          </button>
        </Track>;
      })}
      {project.objects.map(o => <Track key={o.id} name={`mask: ${o.label}`}>
        <svg className="absolute inset-0 w-full h-full" viewBox={`0 0 ${n} 1`} preserveAspectRatio="none">
          {o.present.map((p, i) => p ? <rect key={i} x={i} y="0" width="1.05" height="1" fill={o.color} opacity="0.55" /> : null)}
        </svg>
      </Track>)}
      {keyframes.length > 0 && <Track name="opacity keys">
        {keyframes.map(([f, v]) => <span key={f} className="absolute top-1 text-[10px] text-amber-300" style={{ left: left(f) }}>◆{Math.round(v * 100)}</span>)}
      </Track>}
      <Track name="Audio">{project.has_audio ? <div className="absolute inset-y-1.5 inset-x-0 bg-mint/40 rounded" /> : <span className="px-2 text-[10px] text-muted">no audio</span>}</Track>
    </section>
  );
}
