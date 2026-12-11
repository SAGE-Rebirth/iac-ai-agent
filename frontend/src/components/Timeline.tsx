import { buildTimeline } from '../lib/timeline'
import type { Run, RunEvent } from '../lib/types'

const duration = (s: number) => (s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${s % 60}s`)

export function Timeline({ run, events, connected }: { run: Run; events: RunEvent[]; connected: boolean }) {
  const entries = buildTimeline(events, run.status)
  return (
    <section className="timeline" aria-label="Activity" tabIndex={0}>
      <h2>Activity</h2>
      {!connected && <p className="hint" role="status">Connection lost. Reconnecting.</p>}
      <ol>
        {entries.map((entry) => (
          <li key={entry.key} className={entry.state}>
            <div className="entry-head">
              <strong>{entry.title}</strong>
              {entry.seconds !== null && entry.seconds > 0 && <span className="muted">{duration(entry.seconds)}</span>}
            </div>
            {entry.who && <div className="who">{entry.who}</div>}
            {entry.message && entry.title !== entry.message && <p>{entry.message}</p>}
            {entry.details.length > 0 && (
              <details>
                <summary>What it looked at ({entry.details.length})</summary>
                <ul>{entry.details.map((d, i) => <li key={i}>{d}</li>)}</ul>
              </details>
            )}
          </li>
        ))}
        {run.status === 'queued' && <li className="active"><strong>Waiting for a worker</strong></li>}
      </ol>
    </section>
  )
}
