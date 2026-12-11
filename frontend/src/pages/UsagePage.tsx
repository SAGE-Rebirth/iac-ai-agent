import { useQuery } from '@tanstack/react-query'
import { ErrorText } from '../components/ui'
import { api } from '../lib/api'
import type { Usage } from '../lib/types'

const n = (value: number) => value.toLocaleString('en')

export function UsagePage() {
  const usage = useQuery({ queryKey: ['usage'], queryFn: () => api<Usage>('/usage') })
  const u = usage.data
  const month = new Date().toLocaleDateString('en', { month: 'long', timeZone: 'UTC' })
  return (
    <div className="page narrow">
      <h1>Usage in {month}</h1>
      <ErrorText error={usage.error} />
      {u && (
        <>
          <Meter label="Runs" used={u.runs} limit={u.runs_limit} />
          <Meter label="Tokens" used={u.tokens} limit={u.tokens_limit} />
          <p>{u.completed === 0 ? 'No runs have finished this month.' : `${n(u.validated)} of ${n(u.completed)} finished runs passed every validator.`}</p>
          {u.days.length > 0 && (
            <>
              <h2>By day</h2>
              <table>
                <thead><tr><th scope="col">Day</th><th scope="col" className="num">Runs</th><th scope="col" className="num">Tokens</th></tr></thead>
                <tbody>
                  {u.days.toReversed().map((d) => (
                    <tr key={d.day}>
                      <td>{new Date(d.day).toLocaleDateString('en', { day: 'numeric', month: 'short', timeZone: 'UTC' })}</td>
                      <td className="num">{n(d.runs)}</td><td className="num">{n(d.tokens)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          <p className="hint">Limits reset on the 1st, UTC. A run that reaches a limit stops and keeps its work.</p>
        </>
      )}
    </div>
  )
}

const Meter = ({ label, used, limit }: { label: string; used: number; limit: number }) => (
  <div className="meter">
    <div><strong>{label}</strong><span>{n(used)} of {n(limit)}</span></div>
    <progress value={Math.min(used, limit)} max={Math.max(limit, 1)} aria-label={`${label} used`} className={used >= limit ? 'full' : ''} />
  </div>
)
