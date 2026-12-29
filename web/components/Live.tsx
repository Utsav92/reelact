'use client';
import { useEffect, useRef, useState } from 'react';
import { API } from '@/lib/api';

export default function Live({ onRecorded }: { onRecorded: (file: File) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const output = useRef<HTMLCanvasElement>(null);
  const socket = useRef<WebSocket | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const width = useRef(640); // upload width; drops when the server is slow
  const background = useRef<File | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const [on, setOn] = useState(false);
  const [recording, setRecording] = useState(false);
  const [stats, setStats] = useState<any>({});
  const [fps, setFps] = useState(0);
  const [error, setError] = useState('');
  const [mode, setMode] = useState('outline');
  const [color, setColor] = useState('red');
  const [text, setText] = useState('person');

  const send = (m: object) => socket.current?.readyState === 1 && socket.current.send(JSON.stringify(m));
  useEffect(() => { send({ mode, color }); }, [mode, color]);
  useEffect(() => stop, []);

  function stop() {
    recorder.current?.state === 'recording' && recorder.current.stop();
    socket.current?.close();
    stream.current?.getTracks().forEach(t => t.stop());
    socket.current = null;
    stream.current = null;
    setOn(false); setRecording(false); setFps(0); setStats({});
  }

  async function start() {
    setError('');
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 } }, audio: false });
    } catch {
      return setError('Camera permission was not granted.');
    }
    const v = video.current!;
    v.srcObject = stream.current;
    await v.play();
    const ws = new WebSocket(API.replace('http', 'ws') + '/ws/live');
    ws.binaryType = 'blob';
    socket.current = ws;
    const grab = document.createElement('canvas');
    const times: number[] = [];
    width.current = 640;
    // One frame in flight at a time: the server sets the pace and nothing queues up.
    const push = () => {
      if (ws.readyState !== 1 || !v.videoWidth) return;
      grab.width = Math.min(width.current, v.videoWidth);
      grab.height = Math.round((grab.width * v.videoHeight) / v.videoWidth);
      grab.getContext('2d')!.drawImage(v, 0, 0, grab.width, grab.height);
      grab.toBlob(b => b && ws.readyState === 1 && ws.send(b), 'image/jpeg', 0.8);
    };
    ws.onopen = () => { ws.send(JSON.stringify({ mode, color })); sendBackground(); push(); };
    ws.onclose = () => setOn(false);
    ws.onmessage = async e => {
      if (typeof e.data === 'string') {
        const s = JSON.parse(e.data);
        if (s.error) { setError(s.error); setTimeout(push, 1000); }
        else { setStats(s); if (s.notice) setError(s.notice); else if (s.selected) setError(''); width.current = s.latency_ms > 600 ? 384 : s.latency_ms < 250 ? 640 : width.current; }
        return;
      }
      const bitmap = await createImageBitmap(e.data);
      const c = output.current;
      if (!c) return;
      if (c.width !== bitmap.width && recorder.current?.state !== 'recording') { c.width = bitmap.width; c.height = bitmap.height; }
      c.getContext('2d')!.drawImage(bitmap, 0, 0, c.width, c.height);
      const now = performance.now();
      times.push(now);
      while (times[0] < now - 3000) times.shift();
      if (times.length > 1) setFps((1000 * (times.length - 1)) / (now - times[0]));
      push();
    };
    setOn(true);
  }

  function sendBackground() {
    if (background.current && socket.current?.readyState === 1) socket.current.send(new Blob(['B', background.current]));
  }

  function record() {
    if (recording) { recorder.current?.stop(); return setRecording(false); }
    const type = ['video/mp4', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t))!;
    const chunks: Blob[] = [];
    const r = new MediaRecorder(output.current!.captureStream(24), { mimeType: type });
    r.ondataavailable = e => chunks.push(e.data);
    r.onstop = () => onRecorded(new File(chunks, `live.${type.split('/')[1]}`, { type }));
    r.start();
    recorder.current = r;
    setRecording(true);
  }

  return (
    <div className="grid gap-3 p-3 lg:grid-cols-[1fr_280px]">
      <div className="grid gap-3 md:grid-cols-2 content-start">
        <figure className="panel"><figcaption className="title">Camera (original)</figcaption>
          <video ref={video} muted playsInline className="w-full rounded-lg bg-black aspect-video"
            onClick={e => { const r = e.currentTarget.getBoundingClientRect(); const v = e.currentTarget;
              const scale = Math.min(r.width / v.videoWidth, r.height / v.videoHeight);
              const x = (e.clientX - r.left - (r.width - v.videoWidth * scale) / 2) / scale, y = (e.clientY - r.top - (r.height - v.videoHeight * scale) / 2) / scale;
              if (x >= 0 && y >= 0 && x <= v.videoWidth && y <= v.videoHeight) send({ click: [x / v.videoWidth, y / v.videoHeight] }); }} />
          <p className="text-muted mt-1">Click an object to select it.</p>
        </figure>
        <figure className="panel"><figcaption className="title">Output</figcaption>
          <canvas ref={output} className="w-full rounded-lg bg-black aspect-video object-contain" />
        </figure>
      </div>
      <aside className="panel space-y-3">
        <div className="rounded-md border border-mint/50 p-2 text-mint">Live Preview mode: SAM 2 segmentation + compositing. This is not generative video.</div>
        <p className="text-muted">For Generative Quality mode, record a clip and send it to the editor, where diffusion edits run asynchronously.</p>
        <div className="flex gap-2"><button className="btn-accent" onClick={on ? stop : start}>{on ? 'Stop camera' : 'Start camera'}</button>
          <button className="btn" disabled={!on} onClick={record}>{recording ? 'Stop & open in editor' : 'Record output'}</button></div>
        <label className="block">Effect
          <select className="field" value={mode} onChange={e => setMode(e.target.value)}>
            {['outline', 'blur_background', 'replace_background', 'recolor', 'isolate', 'grade'].map(m => <option key={m} value={m}>{m.replace('_', ' ')}</option>)}
          </select></label>
        {mode === 'recolor' && <select className="field" value={color} onChange={e => setColor(e.target.value)}>
          {['red', 'blue', 'green', 'yellow', 'purple', 'black', 'white'].map(c => <option key={c}>{c}</option>)}</select>}
        {mode === 'replace_background' && <input type="file" accept="image/*" className="field" onChange={e => {
          background.current = e.target.files?.[0] ?? null; sendBackground(); }} />}
        <div className="flex gap-2"><input className="field" value={text} onChange={e => setText(e.target.value)} />
          <button className="btn" disabled={!on} onClick={() => send({ text })}>Find</button></div>
        {on && stats.latency_ms === undefined && <p className="text-muted">Loading models…</p>}
        <dl className="grid grid-cols-2 gap-y-1 tabular-nums">
          <dt className="text-muted">Actual FPS</dt><dd>{fps.toFixed(1)}</dd>
          <dt className="text-muted">Latency</dt><dd>{stats.latency_ms ?? '–'} ms</dd>
          <dt className="text-muted">Segmentation</dt><dd>{stats.segmentation_ms ?? '–'} ms</dd>
          <dt className="text-muted">Confidence</dt><dd>{stats.tracking_confidence ?? '–'}</dd>
          <dt className="text-muted">Selection</dt><dd>{stats.selected ? 'locked' : stats.searching ? 'searching…' : 'none'}</dd>
        </dl>
        {error && <p role="alert" className="text-rose-400">{error}</p>}
      </aside>
    </div>
  );
}
