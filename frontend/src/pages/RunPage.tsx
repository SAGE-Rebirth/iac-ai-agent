import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { Link, useParams } from 'react-router'
import { CodeView, type Target } from '../components/CodeView'
import { Approval, Questions } from '../components/Decisions'
import { PlanDrawing } from '../components/PlanDrawing'
import { PullRequest } from '../components/PullRequest'
import { Timeline } from '../components/Timeline'
import { count, ErrorText, StatusMark } from '../components/ui'
import { api } from '../lib/api'
import { filesAt, resourceFor } from '../lib/plan'
import { formatName, isTerminal, type Finding, type Format, type Plan, type Report, type Run } from '../lib/types'
import { useRun } from '../lib/useRun'

type Tab = 'plan' | 'code' | 'checks' | 'review'

export function RunPage() {
  const { id = '' } = useParams()
  return <RunWorkspace key={id} id={id} />
}

function RunWorkspace({ id }: { id: string }) {
  const { run, error, events, connected, reopen } = useRun(id)
  const client = useQueryClient()
  const [tab, setTab] = useState<Tab>('plan')
  const [target, setTarget] = useState<Target | null>(null)
  const [pickedRevision, setPickedRevision] = useState<number | null>(null)
  const action = useMutation({
    mutationFn: ({ path, body }: { path: string; body?: unknown }) => api<Run>(`/runs/${id}/${path}`, { method: 'POST', body }),
    onSuccess: (updated) => {
      client.setQueryData(['run', id], updated)
      setPickedRevision(null)
      reopen()
    },
  })
  const act = (path: string, body?: unknown) => action.mutate({ path, body })

  // Until someone picks a revision, follow the newest, then settle on the one that was delivered.
  const revision = pickedRevision ?? (run?.status === 'completed' ? run.state.best_revision : run?.state.revision) ?? 0
  const report = run?.reports.find((r) => r.revision === revision)?.report
  const problems = useMemo(() => {
    const map = new Map<string, Finding[]>()
    if (!run?.state.plan || !report) return map
    const files = filesAt(run.files, revision)
    for (const finding of report.findings.filter((f) => f.severity === 'error')) {
      const resource = resourceFor(finding, run.state.plan.resources, files.find((f) => f.path === finding.file)?.content)
      if (resource) map.set(resource, [...(map.get(resource) ?? []), finding])
    }
    return map
  }, [run, report, revision])

  if (error) return <div className="center stack"><h1>Can't open this run</h1><p>{error.message}</p><Link to="/">Go to your runs</Link></div>
  if (!run) return <p className="center muted" role="status">Loading</p>

  const { plan, review, spec } = run.state
  const openFile = (path: string, line?: number) => { setTarget({ path, line }); setTab('code') }
  const hasCode = run.files.length > 0
  const errors = report?.findings.filter((f) => f.severity === 'error').length ?? 0
  const revisions = [...new Set(run.files.map((f) => f.revision))].sort((a, b) => a - b)
  const tabs: { id: Tab; name: string; show: boolean }[] = [
    { id: 'plan', name: 'Plan', show: true },
    { id: 'code', name: 'Code', show: hasCode },
    { id: 'checks', name: errors ? `Checks (${errors} failing)` : 'Checks', show: run.reports.length > 0 },
    { id: 'review', name: 'Review', show: review !== null },
  ]

  return (
    <div className="run">
      <header className="run-head">
        <div>
          <h1>{spec?.name ?? run.title}</h1>
          <StatusMark run={run} />
        </div>
        <div className="row">
          {run.status === 'completed' && (
            <>
              <PullRequest run={run} />
              <a className="button primary" href={`/api/runs/${id}/export`} download>Download code</a>
            </>
          )}
          {run.status === 'failed' && <button className="button primary" disabled={action.isPending} onClick={() => act('retry')}>Retry this step</button>}
          {!isTerminal(run.status) && (
            <button className="button quiet" disabled={action.isPending || run.cancel_requested} onClick={() => act('cancel')}>
              {run.cancel_requested ? 'Stopping after this step' : 'Cancel run'}
            </button>
          )}
        </div>
      </header>

      <div className="run-body">
        <Timeline run={run} events={events} connected={connected} />
        <div className="sheet">
          {run.status === 'failed' && <div className="stop-panel" role="alert"><strong>This run stopped.</strong> {run.error}</div>}
          {run.status === 'awaiting_answers' && <Questions run={run} busy={action.isPending} error={action.error} act={act} />}
          {run.status === 'awaiting_approval' && <Approval run={run} busy={action.isPending} error={action.error} act={act} />}
          {!run.status.startsWith('awaiting') && <ErrorText error={action.error} />}

          {plan ? (
            <>
              <div className="sheet-bar">
                <div role="tablist" aria-label="Run output" className="tabs" onKeyDown={(e) => {
                  const shown = tabs.filter((t) => t.show)
                  const move = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
                  const next = move && shown[(shown.findIndex((t) => t.id === tab) + move + shown.length) % shown.length]
                  if (next) { setTab(next.id); document.getElementById(`tab-${next.id}`)?.focus() }
                }}>
                  {tabs.filter((t) => t.show).map((t) => (
                    <button key={t.id} id={`tab-${t.id}`} role="tab" aria-selected={tab === t.id} aria-controls="panel"
                      tabIndex={tab === t.id ? 0 : -1} onClick={() => setTab(t.id)}>{t.name}</button>
                  ))}
                </div>
                {revisions.length > 1 && tab !== 'review' && (
                  <label className="revision">
                    Revision
                    <select value={revision} onChange={(e) => setPickedRevision(Number(e.target.value))}>
                      {revisions.map((r) => (
                        <option key={r} value={r}>
                          {r === 0 ? '0, first draft' : `${r}, repaired`}{run.status === 'completed' && r === run.state.best_revision ? ', delivered' : ''}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
              </div>
              <div role="tabpanel" id="panel" aria-labelledby={`tab-${tab}`}>
                {tab === 'plan' && (
                  <>
                    <PlanDrawing plan={plan} problems={problems} onOpenFile={hasCode ? openFile : undefined} />
                    <TitleBlock run={run} revision={revision} report={report} />
                    <PlanNotes plan={plan} />
                  </>
                )}
                {tab === 'code' && <CodeView run={run} revision={revision} findings={report?.findings ?? []} target={target} onSelect={setTarget} />}
                {tab === 'checks' && (report
                  ? <Checks report={report} onOpen={(f) => openFile(f.file, f.line ?? undefined)} />
                  : <p className="empty">Revision {revision} is being checked.</p>)}
                {tab === 'review' && review && (
                  <div className="prose">
                    <p className="lead">{review.summary}</p>
                    <ul className="review">
                      {review.items.map((item) => (
                        <li key={item.title}>
                          <h3>{item.title}</h3>
                          <p>{item.detail}</p>
                          <p className="hint">
                            {item.severity[0]?.toUpperCase() + item.severity.slice(1)} priority, {item.area}
                            {item.file && <> in <button className="link" onClick={() => openFile(item.file ?? '')}>{item.file}</button></>}
                          </p>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="prose">
              <h2>Request</h2>
              <p className="request">{run.request}</p>
              {spec && (
                <>
                  <h2>What we understood</h2>
                  <p>{spec.summary}</p>
                  <dl className="components">
                    {spec.components.map((c) => <div key={c.id}><dt>{c.name}</dt><dd>{c.service}. {c.purpose}.</dd></div>)}
                  </dl>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function TitleBlock({ run, revision, report }: { run: Run; revision: number; report?: Report }) {
  const ran = report?.tools.filter((t) => t.status !== 'not_run').length ?? 0
  const passed = report?.tools.filter((t) => t.status === 'passed').length ?? 0
  return (
    <dl className="title-block">
      <div><dt>Project</dt><dd>{run.state.spec?.name}</dd></div>
      <div><dt>Region</dt><dd>{run.state.spec?.region}</dd></div>
      <div><dt>Revision</dt><dd>{run.files.length ? revision : 'Not drawn yet'}</dd></div>
      <div><dt>Checks passed</dt><dd>{report ? `${passed} of ${report.tools.length}${ran < report.tools.length ? `, ${report.tools.length - ran} not run` : ''}` : 'Not checked yet'}</dd></div>
      <div><dt>Agents</dt><dd>{run.llm_mode === 'demo' ? 'Scripted demo' : `${run.tokens.toLocaleString('en')} tokens`}</dd></div>
    </dl>
  )
}

function PlanNotes({ plan }: { plan: Plan }) {
  const lists = [
    { title: 'Assumptions', items: plan.assumptions },
    { title: 'Trade-offs', items: plan.trade_offs },
    { title: 'What will drive cost', items: plan.cost_drivers },
  ].filter((l) => l.items.length > 0)
  return (
    <div className="notes">
      {lists.map((list) => (
        <section key={list.title}>
          <h3>{list.title}</h3>
          <ul>{list.items.map((item) => <li key={item}>{item}</li>)}</ul>
        </section>
      ))}
    </div>
  )
}

const RESULT = { passed: 'Passed', failed: 'Failed', not_run: 'Not run' }

function Checks({ report, onOpen }: { report: Report; onOpen: (finding: Finding) => void }) {
  const formats = [...new Set(report.tools.map((t) => t.format))]
  const group = (severity: Finding['severity']) => report.findings.filter((f) => f.severity === severity)
  return (
    <div className="prose wide">
      <div className="table-scroll" tabIndex={0} role="region" aria-label="Validator results">
        <table>
          <thead><tr><th scope="col">Format</th><th scope="col">Validator</th><th scope="col">Result</th><th scope="col">Detail</th></tr></thead>
          <tbody>
            {formats.flatMap((format: Format) => report.tools.filter((t) => t.format === format).map((t, i) => (
              <tr key={format + t.tool}>
                <td>{i === 0 ? formatName(format) : <span className="sr">{formatName(format)}</span>}</td>
                <td>{t.tool}</td>
                <td><span className={`result ${t.status}`}>{RESULT[t.status]}</span></td>
                <td className="muted">{t.detail}</td>
              </tr>
            )))}
          </tbody>
        </table>
      </div>
      {(['error', 'warning'] as const).map((severity) => group(severity).length > 0 && (
        <section key={severity}>
          <h2>{count(group(severity).length, severity)}</h2>
          {severity === 'warning' && <p className="hint">Warnings don't block a result. They're hardening advice to weigh up.</p>}
          <ul className="findings">
            {group(severity).map((f, i) => (
              <li key={i} className={f.severity}>
                <p>{f.message}</p>
                <p className="hint">
                  <button className="link" onClick={() => onOpen(f)}>{f.file}{f.line ? `, line ${f.line}` : ''}</button> from {f.tool} {f.rule}
                </p>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  )
}
