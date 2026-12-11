import { useState, type ReactNode } from 'react'
import type { RunSummary } from '../lib/types'

export const Logo = () => (
  <svg viewBox="0 0 32 32" width="24" height="24" aria-hidden="true">
    <path d="M5 27V5h22v22h-9v-7h-5v7zM5 14h9m6 0h7" fill="none" stroke="currentColor" strokeWidth="2.6" />
  </svg>
)

export function ThemeToggle() {
  const system = () => (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme ?? system())
  const next = theme === 'dark' ? 'light' : 'dark'
  const change = () => {
    document.documentElement.dataset.theme = next
    try {
      localStorage.setItem('theme', next)
    } catch {
      // Storage can be blocked; the choice then lasts until the page reloads.
    }
    setTheme(next)
  }
  return (
    <button className="button quiet icon" onClick={change} aria-label={`Switch to ${next} theme`} title={`Switch to ${next} theme`}>
      <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true">
        <circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" strokeWidth="1.8" />
        <path d="M10 3a7 7 0 0 1 0 14z" fill="currentColor" />
      </svg>
    </button>
  )
}

export function statusOf(run: Pick<RunSummary, 'status' | 'verdict'>): { label: string; tone: string } {
  switch (run.status) {
    case 'queued': return { label: 'Queued', tone: 'busy' }
    case 'running': return { label: 'Working', tone: 'busy' }
    case 'awaiting_answers': return { label: 'Needs your answers', tone: 'hold' }
    case 'awaiting_approval': return { label: 'Needs your approval', tone: 'hold' }
    case 'failed': return { label: 'Stopped', tone: 'bad' }
    case 'cancelled': return { label: 'Cancelled', tone: 'off' }
    case 'completed':
      return run.verdict === 'validated' ? { label: 'Validated', tone: 'good' } : { label: 'Needs attention', tone: 'bad' }
  }
}

export function StatusMark({ run }: { run: Pick<RunSummary, 'status' | 'verdict'> }) {
  const { label, tone } = statusOf(run)
  return <span className={`status ${tone}`}>{label}</span>
}

export const ErrorText = ({ error }: { error: Error | null }) =>
  error ? <p className="error-text" role="alert">{error.message}</p> : null

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="hint">{hint}</span>}
    </label>
  )
}

const relative = new Intl.RelativeTimeFormat('en', { numeric: 'auto' })
export function timeAgo(iso: string): string {
  const seconds = (Date.parse(iso) - Date.now()) / 1000
  if (seconds > -60) return 'just now'
  if (seconds > -3600) return relative.format(Math.round(seconds / 60), 'minute')
  if (seconds > -86400) return relative.format(Math.round(seconds / 3600), 'hour')
  return relative.format(Math.round(seconds / 86400), 'day')
}
export const count = (n: number, noun: string) => `${n.toLocaleString('en')} ${noun}${n === 1 ? '' : 's'}`
