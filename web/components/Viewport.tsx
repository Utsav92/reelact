'use client';
import { useEffect, useRef, useState } from 'react';
import { API, fileUrl, type Project } from '@/lib/api';

export type Tool = 'view' | 'point' | 'exclude' | 'box' | 'brush';
export type Selection = { points?: number[][]; labels?: number[]; box?: number[]; brush?: { points: number[][]; radius: number } };

type Props = { project: Project; frame: number; setFrame: (f: number) => void; playing: boolean; setPlaying: (p: boolean) => void;
  tool: Tool; brushRadius: number; compare: boolean; showMasks: boolean; analysisFile: string | null; onSelect: (s: Selection) => void };

export default function Viewport({ project, frame, setFrame, playing, setPlaying, tool, brushRadius, compare, showMasks, analysisFile, onSelect }: Props) {
  const main = useRef<HTMLVideoElement>(null);
  const original = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [split, setSplit] = useState(50);
  const [drag, setDrag] = useState<number[][]>([]);
  const head = project.versions.find(v => v.id === project.head)!;
  const source = fileUrl(project.id, analysisFile ?? head.file);
  const time = (f: number) => (f + 0.5) / project.fps;

  useEffect(() => {
    if (playing) return;
    for (const v of [main.current, original.current]) if (v && Math.abs(v.currentTime - time(frame)) > 0.2 / project.fps) v.currentTime = time(frame);
  }, [frame, playing, source, compare]);

  useEffect(() => {
    const videos = [main.current, original.current].filter(Boolean) as HTMLVideoElement[];
    if (!playing) { videos.forEach(v => v.pause()); return; }
    videos.forEach(v => { v.currentTime = time(frame >= project.frames - 1 ? 0 : frame); v.play().catch(() => setPlaying(false)); });
    let id = 0;
    const tick = () => {
      const v = main.current;
      if (!v) return;
      setFrame(Math.min(project.frames - 1, Math.floor(v.currentTime * project.fps)));
      if (original.current && Math.abs(original.current.currentTime - v.currentTime) > 0.1) original.current.currentTime = v.currentTime;
      if (v.ended) setPlaying(false); else id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, source]);

  const at = (e: React.PointerEvent) => {
    const r = stage.current!.getBoundingClientRect();
    return [Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (project.width - 1)),
            Math.round(Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)) * (project.height - 1))];
  };

  const up = (e: React.PointerEvent) => {
    if (!drag.length) return;
    const end = at(e);
    if (tool === 'point' || tool === 'exclude') onSelect({ points: [end], labels: [tool === 'point' ? 1 : 0] });
    if (tool === 'box') {
      const [x, y] = drag[0];
      if (Math.abs(end[0] - x) > 4 && Math.abs(end[1] - y) > 4) onSelect({ box: [Math.min(x, end[0]), Math.min(y, end[1]), Math.max(x, end[0]), Math.max(y, end[1])] });
    }
    if (tool === 'brush') {
      const step = Math.ceil(drag.length / 1000);
      onSelect({ brush: { points: [...drag.filter((_, i) => i % step === 0), end], radius: brushRadius } });
    }
    setDrag([]);
  };

  const pct = (x: number, total: number) => `${(x / total) * 100}%`;
  const ratio = project.width / project.height;

  return (
    <div className="flex flex-col items-center gap-2 min-h-0">
      <div ref={stage} className="relative bg-black rounded-lg overflow-hidden select-none touch-none resize-y"
        style={{ aspectRatio: ratio, height: '56vh', maxWidth: '100%', cursor: tool === 'view' ? 'default' : 'crosshair' }}
        onPointerDown={e => { if (tool !== 'view' && !playing) { e.currentTarget.setPointerCapture(e.pointerId); setDrag([at(e)]); } }}
        onPointerMove={e => { if (drag.length && (e.buttons & 1)) setDrag(d => tool === 'brush' ? [...d, at(e)] : [d[0], at(e)]); }}
        onPointerUp={up}>
        <video key={source} ref={main} src={source} muted={!!analysisFile} playsInline className="absolute inset-0 w-full h-full"
          onLoadedMetadata={e => { e.currentTarget.currentTime = time(frame); }} />
        {compare && <>
          <video ref={original} src={fileUrl(project.id, 'source.mp4')} muted playsInline className="absolute inset-0 w-full h-full"
            style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }} onLoadedMetadata={e => { e.currentTarget.currentTime = time(frame); }} />
          <div className="absolute inset-y-0 w-0.5 bg-white/80" style={{ left: `${split}%` }} />
          <span className="absolute left-2 top-2 chip bg-black/60">Original</span>
          <span className="absolute right-2 top-2 chip bg-black/60">Edited</span>
        </>}
        {showMasks && !analysisFile && project.objects.map(o => o.present[frame] && (
          <div key={o.id} className="pointer-events-none">
            {!playing && <img src={`${API}/api/projects/${project.id}/objects/${o.id}/mask/${frame}?r=${o.revision}`} alt="" className="absolute inset-0 w-full h-full" />}
            {o.boxes[frame] && <div className="absolute border-2 rounded-sm" style={{ borderColor: o.color,
              left: pct(o.boxes[frame]![0], project.width), top: pct(o.boxes[frame]![1], project.height),
              width: pct(o.boxes[frame]![2] - o.boxes[frame]![0], project.width), height: pct(o.boxes[frame]![3] - o.boxes[frame]![1], project.height) }}>
              <span className="absolute left-0 top-0 px-1 text-[10px] font-semibold text-black" style={{ background: o.color }}>{o.label}</span>
            </div>}
          </div>))}
        {drag.length > (tool === 'brush' ? 0 : 1) && <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox={`0 0 ${project.width} ${project.height}`}>
          {tool === 'box' && <rect x={Math.min(drag[0][0], drag[1][0])} y={Math.min(drag[0][1], drag[1][1])} width={Math.abs(drag[1][0] - drag[0][0])}
            height={Math.abs(drag[1][1] - drag[0][1])} fill="none" stroke="#fff" strokeWidth="2" />}
          {tool === 'brush' && <polyline points={[...drag, drag[drag.length - 1]].map(p => p.join(',')).join(' ')} fill="none" stroke="#7c6cff"
            strokeWidth={brushRadius * 2} strokeLinecap="round" strokeLinejoin="round" strokeOpacity="0.6" />}
        </svg>}
      </div>
      <div className="flex items-center gap-2 w-full max-w-xl">
        <button className="btn" onClick={() => { setPlaying(false); setFrame(Math.max(0, frame - 1)); }} aria-label="Previous frame">⏮</button>
        <button className="btn w-16" onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button>
        <button className="btn" onClick={() => { setPlaying(false); setFrame(Math.min(project.frames - 1, frame + 1)); }} aria-label="Next frame">⏭</button>
        <input type="range" min={0} max={project.frames - 1} value={frame} aria-label="Frame" onChange={e => { setPlaying(false); setFrame(+e.target.value); }} />
        <span className="tabular-nums text-muted whitespace-nowrap">{frame + 1}/{project.frames}</span>
      </div>
      {compare && <input type="range" className="max-w-xl" value={split} aria-label="Compare split" onChange={e => setSplit(+e.target.value)} />}
    </div>
  );
}
