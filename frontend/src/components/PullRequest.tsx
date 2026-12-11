import { useMutation, useQuery } from '@tanstack/react-query'
import { useRef, useState } from 'react'
import { Link } from 'react-router'
import { api } from '../lib/api'
import type { Connection, Run } from '../lib/types'
import { ErrorText, Field } from './ui'

export function PullRequest({ run }: { run: Run }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const connections = useQuery({ queryKey: ['connections'], queryFn: () => api<Connection[]>('/connections') })
  const github = connections.data?.filter((c) => c.kind === 'github') ?? []
  const [repo, setRepo] = useState(run.source.url ?? '')
  const [chosen, setChosen] = useState('')
  const connection = chosen || github[0]?.id
  const open = useMutation({
    mutationFn: () => api<{ url: string }>(`/runs/${run.id}/pull-request`, { body: { repo_url: repo, connection_id: connection } }),
  })
  return (
    <>
      <button className="button" onClick={() => dialog.current?.showModal()}>Open pull request</button>
      <dialog ref={dialog} aria-labelledby="pr-title">
        <h2 id="pr-title">Open a pull request</h2>
        {open.data ? (
          <p>Pull request opened. <a href={open.data.url} target="_blank" rel="noreferrer">View it on GitHub</a></p>
        ) : github.length === 0 ? (
          <p>You need a GitHub connection first. <Link to="/connections">Add one</Link></p>
        ) : (
          <form className="stack" onSubmit={(e) => { e.preventDefault(); open.mutate() }}>
            <p className="hint">The files go on a new branch. Your default branch isn't changed.</p>
            <Field label="Repository">
              <input type="url" required placeholder="https://github.com/owner/repo" value={repo} onChange={(e) => setRepo(e.target.value)} />
            </Field>
            <Field label="Connection">
              <select value={connection} onChange={(e) => setChosen(e.target.value)}>
                {github.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
            </Field>
            <ErrorText error={open.error} />
            <button className="button primary" disabled={open.isPending}>{open.isPending ? 'Opening' : 'Open pull request'}</button>
          </form>
        )}
        <button className="button quiet" onClick={() => dialog.current?.close()}>Close</button>
      </dialog>
    </>
  )
}
