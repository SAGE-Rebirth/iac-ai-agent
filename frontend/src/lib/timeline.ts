import type { RunEvent, Status } from './types'

export interface Entry {
  key: number
  title: string
  who: string
  state: 'done' | 'active' | 'failed' | 'note'
  message: string
  seconds: number | null
  details: string[]
}

const TITLES: Record<string, string> = {
  ingest: 'Read the source',
  clarify: 'Understand the request',
  plan: 'Design the plan',
  generate: 'Write the code',
  validate: 'Check the code',
  repair: 'Repair',
  review: 'Review',
  deliver: 'Finish',
}

/** Folds the raw event log into one entry per piece of work. */
export function buildTimeline(events: RunEvent[], status: Status): Entry[] {
  const entries: Entry[] = []
  const started = new Map<number, number>()
  const open = () => entries.findLast((e) => e.state === 'active')

  for (const event of events) {
    const { message = '', agent, tool, args, gaps } = event.payload
    const at = Date.parse(event.at)
    const close = (entry: Entry, state: Entry['state'], text: string) => {
      entry.state = state
      entry.message = text || entry.message
      entry.seconds = Math.max(0, Math.round((at - (started.get(entry.key) ?? at)) / 1000))
    }
    const note = (title: string, who: string, state: Entry['state'] = 'note') =>
      entries.push({ key: event.seq, title, who, state, message, seconds: null, details: [] })

    switch (event.type) {
      case 'step_started': {
        // A repair can involve several engineers, each starting in turn under a single completion.
        const previous = open()
        if (previous) close(previous, 'done', '')
        started.set(event.seq, at)
        entries.push({
          key: event.seq, title: TITLES[event.step] ?? event.step, who: agent ?? 'Validators', state: 'active',
          message, seconds: null, details: [],
        })
        break
      }
      case 'step_completed': {
        const entry = open()
        if (entry) close(entry, 'done', message)
        else if (event.step === 'deliver') note(TITLES.deliver ?? '', '', 'done')
        break
      }
      case 'tool_used': {
        open()?.details.push(`${tool} ${args}`)
        break
      }
      case 'evidence':
      case 'agent_retry': {
        open()?.details.push(message, ...(gaps ?? []).map((gap) => `Couldn't read ${gap}`))
        break
      }
      case 'run_failed': {
        const entry = open()
        if (entry) close(entry, 'failed', message)
        else note('Stopped', '', 'failed')
        break
      }
      case 'run_resumed':
      case 'run_requeued':
      case 'run_cancelled': {
        const index = entries.findIndex((e) => e.state === 'active')
        if (index >= 0) entries.splice(index, 1) // it will start again, or never finish
        note(event.type === 'run_cancelled' ? 'Cancelled' : 'Resumed', '')
        break
      }
      case 'plan_approved': note('Plan approved', 'You'); break
      case 'answers_given': note('Questions answered', 'You'); break
      case 'changes_requested': note('Changes requested', 'You'); break
      case 'run_retried': note('Retried', 'You'); break
    }
  }
  if (status !== 'running' && status !== 'queued') {
    for (const entry of entries) if (entry.state === 'active') entry.state = 'done'
  }
  return entries
}
