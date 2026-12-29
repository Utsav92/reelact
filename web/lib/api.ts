export const API = process.env.NEXT_PUBLIC_API ?? 'http://127.0.0.1:8300';

export type Obj = { id: string; label: string; color: string; confidence: number; revision: number; present: boolean[];
  boxes: (number[] | null)[]; detection_score: number | null; tracking_ms_per_frame?: number };
export type Version = { id: string; parent: string | null; file: string; operation: string; label: string; method: string;
  seconds?: number; params?: Record<string, unknown>; metrics?: Record<string, any>; created: number };
export type Project = { id: string; name: string; fps: number; width: number; height: number; frames: number; has_audio: boolean;
  consent: boolean; cuts: number[]; objects: Obj[]; versions: Version[]; head: string; redo: string[];
  history: { time: number; event: string }[] };
export type Step = { operation: string; target: string | null; params: Record<string, any>; method: string; label: string; preserve: string[] };
export type Plan = { planner: string; warning: string | null; steps: Step[] };
export type Job = { id: string; kind: string; state: string; progress: number; result?: any; error?: string; seconds?: number };
export type Operation = { label: string; method: string; needs_mask: boolean; params: Record<string, any> };

export async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(API + path, init);
  } catch {
    throw new Error('The inference service is not reachable. Start it with ./start.sh');
  }
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail));
  return body;
}

export const post = <T = any>(path: string, body: unknown = {}, method = 'POST') =>
  api<T>(path, { method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });

export const fileUrl = (pid: string, file: string) => `${API}/api/projects/${pid}/files/${file}`;

export async function follow(job: Job, onUpdate: (job: Job) => void): Promise<any> {
  onUpdate(job);
  while (job.state === 'queued' || job.state === 'running') {
    await new Promise(r => setTimeout(r, 500));
    job = await api<Job>(`/api/jobs/${job.id}`);
    onUpdate(job);
  }
  if (job.state !== 'done') throw new Error(job.error ?? `Job ${job.state}`);
  return job.result;
}

export const METHOD_STYLE: Record<string, string> = {
  generative: 'text-accent border-accent', hybrid: 'text-mint border-mint',
  compositing: 'text-amber-300 border-amber-300/60', effect: 'text-sky-300 border-sky-300/60', source: '',
};
