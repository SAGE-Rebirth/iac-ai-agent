import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { api } from './api'
import type { Run, RunEvent } from './types'

/** Loads a run and follows its event log. The browser reconnects and replays missed events itself. */
export function useRun(id: string) {
  const client = useQueryClient()
  const [events, setEvents] = useState<RunEvent[]>([])
  const [connected, setConnected] = useState(true)
  const [generation, setGeneration] = useState(0)
  const query = useQuery({ queryKey: ['run', id], queryFn: () => api<Run>(`/runs/${id}`) })

  useEffect(() => {
    const source = new EventSource(`/api/runs/${id}/events`)
    source.onopen = () => setConnected(true)
    source.onmessage = (message: MessageEvent<string>) => {
      const event = JSON.parse(message.data) as RunEvent
      setEvents((seen) => (seen.some((e) => e.seq === event.seq) ? seen : [...seen, event]))
      if (event.type !== 'tool_used') void client.invalidateQueries({ queryKey: ['run', id] })
    }
    source.addEventListener('end', () => source.close())
    let retry: ReturnType<typeof setTimeout> | undefined
    source.onerror = () => {
      setConnected(false)
      // Browsers give up for good on an HTTP error, such as a proxy failing during a deploy.
      if (source.readyState === EventSource.CLOSED) retry = setTimeout(() => setGeneration((n) => n + 1), 3000)
    }
    return () => {
      clearTimeout(retry)
      source.close()
    }
  }, [id, client, generation])

  /** A finished stream stays closed, so reopen it after actions that restart a run. */
  const reopen = () => setGeneration((n) => n + 1)
  return { run: query.data, error: query.error, events, connected, reopen }
}
