import './globals.css';
import type { Metadata } from 'next';

export const metadata: Metadata = { title: 'ReelAct', description: 'Local-first generative video editing' };

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
