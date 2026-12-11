import { useState } from 'react'
import { count, ErrorText } from './ui'
import type { Run } from '../lib/types'

interface Props { run: Run; busy: boolean; error: Error | null; act: (path: string, body?: unknown) => void }

export function Questions({ run, busy, error, act }: Props) {
  const questions = run.state.spec?.questions ?? []
  const [answers, setAnswers] = useState(() => Object.fromEntries(questions.map((q) => [q.id, q.default])))
  return (
    <form className="hold-panel" onSubmit={(e) => { e.preventDefault(); act('answers', { answers }) }}>
      <h2>{count(questions.length, 'question')} before the plan</h2>
      {questions.map((q) => (
        <fieldset key={q.id}>
          <legend>{q.text}</legend>
          <p className="hint">{q.why}</p>
          <div className="options">
            {q.options.map((option) => (
              <label key={option} className="option">
                <input type="radio" name={q.id} checked={answers[q.id] === option}
                  onChange={() => setAnswers({ ...answers, [q.id]: option })} />
                {option}
              </label>
            ))}
          </div>
        </fieldset>
      ))}
      <ErrorText error={error} />
      <button className="button primary" disabled={busy}>Save answers and design the plan</button>
    </form>
  )
}

export function Approval({ run, busy, error, act }: Props) {
  const [changing, setChanging] = useState(false)
  const [feedback, setFeedback] = useState('')
  const plan = run.state.plan
  if (!plan) return null
  return (
    <section className="hold-panel" aria-labelledby="approval">
      <h2 id="approval">Approve this plan?</h2>
      <p>{plan.summary}</p>
      <p className="hint">
        Approving writes {count(plan.files.length, 'file')} describing {count(plan.resources.length, 'resource')}. Nothing is deployed.
      </p>
      {changing && (
        <label className="field">
          <span className="field-label">What should change?</span>
          <textarea rows={3} maxLength={2000} value={feedback} onChange={(e) => setFeedback(e.target.value)} autoFocus />
        </label>
      )}
      <ErrorText error={error} />
      <div className="row">
        {changing ? (
          <>
            <button className="button primary" disabled={busy || !feedback.trim()} onClick={() => act('approve', { approved: false, feedback })}>
              Request changes
            </button>
            <button className="button quiet" onClick={() => setChanging(false)}>Back</button>
          </>
        ) : (
          <>
            <button className="button primary" disabled={busy} onClick={() => act('approve', { approved: true })}>Approve plan</button>
            {run.llm_mode === 'live' && <button className="button" onClick={() => setChanging(true)}>Request changes</button>}
          </>
        )}
      </div>
    </section>
  )
}
