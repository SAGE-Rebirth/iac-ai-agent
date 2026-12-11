import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { ErrorText, Field } from '../components/ui'
import { api } from '../lib/api'
import type { Connection } from '../lib/types'

export function Connections() {
  const client = useQueryClient()
  const refresh = () => client.invalidateQueries({ queryKey: ['connections'] })
  const list = useQuery({ queryKey: ['connections'], queryFn: () => api<Connection[]>('/connections') })
  const of = (kind: string) => list.data?.filter((c) => c.kind === kind) ?? []
  return (
    <div className="page narrow">
      <h1>Connections</h1>
      <ErrorText error={list.error} />
      <section className="connection-group">
        <h2>GitHub</h2>
        <p>Read private repos and open pull requests. Use a fine-grained token limited to the repos you need, with read and write access to contents, pull requests and workflows.</p>
        {of('github').map((c) => <div className="connection" key={c.id}><strong>{c.name}</strong><Remove connection={c} onDone={refresh} /></div>)}
        <AddGitHub onDone={refresh} />
      </section>
      <section className="connection-group">
        <h2>AWS</h2>
        <p>Scan an account through a read-only role that you create and can delete at any time. No AWS keys are stored.</p>
        {of('aws').map((c) => <Aws key={c.id} connection={c} onDone={refresh} />)}
        <AddAws onDone={refresh} />
      </section>
    </div>
  )
}

function Remove({ connection, onDone }: { connection: Connection; onDone: () => void }) {
  const [sure, setSure] = useState(false)
  const remove = useMutation({ mutationFn: () => api(`/connections/${connection.id}`, { method: 'DELETE' }), onSuccess: onDone })
  return sure ? (
    <span className="row">
      <button className="button danger small" disabled={remove.isPending} onClick={() => remove.mutate()}>Remove {connection.name}</button>
      <button className="button quiet small" onClick={() => setSure(false)}>Keep</button>
    </span>
  ) : <button className="button quiet small" onClick={() => setSure(true)} aria-label={`Remove ${connection.name}`}>Remove</button>
}

function AddGitHub({ onDone }: { onDone: () => void }) {
  const [name, setName] = useState('')
  const [token, setToken] = useState('')
  const add = useMutation({
    mutationFn: () => api('/connections', { body: { kind: 'github', name, token } }),
    onSuccess: () => { setName(''); setToken(''); onDone() },
  })
  return (
    <form className="add" onSubmit={(e) => { e.preventDefault(); add.mutate() }}>
      <Field label="Name"><input required maxLength={80} placeholder="Work account" value={name} onChange={(e) => setName(e.target.value)} /></Field>
      <Field label="Access token"><input required type="password" autoComplete="off" minLength={20} value={token} onChange={(e) => setToken(e.target.value)} /></Field>
      <button className="button" disabled={add.isPending}>Add GitHub</button>
      <ErrorText error={add.error} />
    </form>
  )
}

function AddAws({ onDone }: { onDone: () => void }) {
  const [name, setName] = useState('')
  const [region, setRegion] = useState('us-east-1')
  const add = useMutation({
    mutationFn: () => api('/connections', { body: { kind: 'aws', name, region } }),
    onSuccess: () => { setName(''); onDone() },
  })
  return (
    <form className="add" onSubmit={(e) => { e.preventDefault(); add.mutate() }}>
      <Field label="Name"><input required maxLength={80} placeholder="Production" value={name} onChange={(e) => setName(e.target.value)} /></Field>
      <Field label="Region"><input required value={region} onChange={(e) => setRegion(e.target.value)} /></Field>
      <button className="button" disabled={add.isPending}>Add AWS</button>
      <ErrorText error={add.error} />
    </form>
  )
}

function Aws({ connection, onDone }: { connection: Connection; onDone: () => void }) {
  const [arn, setArn] = useState(connection.config.role_arn ?? '')
  const [problem, setProblem] = useState<Error | null>(null)
  const save = useMutation({ mutationFn: () => api(`/connections/${connection.id}/role`, { method: 'PUT', body: { role_arn: arn } }), onSuccess: onDone })
  const test = useMutation({
    mutationFn: () => api<{ counts: Record<string, number>; gaps: string[] }>(`/connections/${connection.id}/test`, { method: 'POST' }),
  })
  const download = async () => {
    setProblem(null)
    const response = await fetch(`/api/connections/${connection.id}/role-template`)
    if (!response.ok) {
      const body = (await response.json().catch(() => null)) as { detail?: string } | null
      throw new Error(body?.detail ?? "Couldn't create the template.")
    }
    const link = document.createElement('a')
    link.href = URL.createObjectURL(await response.blob())
    link.download = 'groundplan-role.yaml'
    link.click()
    URL.revokeObjectURL(link.href)
  }
  return (
    <div className="connection tall">
      <div className="connection-head"><strong>{connection.name}</strong> <span className="muted">{connection.config.region}</span><Remove connection={connection} onDone={onDone} /></div>
      <ol>
        <li>
          <button className="link" onClick={() => { download().catch((e: unknown) => setProblem(e as Error)) }}>Download the role template</button> and deploy it as a CloudFormation stack.
          <ErrorText error={problem} />
        </li>
        <li>
          <form className="inline" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
            <Field label="Paste the RoleArn output"><input required value={arn} placeholder="arn:aws:iam::123456789012:role/name" onChange={(e) => setArn(e.target.value)} /></Field>
            <button className="button" disabled={save.isPending}>Save role</button>
          </form>
          <ErrorText error={save.error} />
        </li>
        <li>
          <button className="button small" disabled={!connection.config.role_arn || test.isPending} onClick={() => test.mutate()}>{test.isPending ? 'Scanning' : 'Test the scan'}</button>
          <ErrorText error={test.error} />
          {test.data && (
            <p role="status">
              Found {Object.entries(test.data.counts).map(([k, n]) => `${n} ${k.replaceAll('_', ' ')}`).join(', ') || 'no resources'}.
              {test.data.gaps.length > 0 && ` Couldn't read: ${test.data.gaps.join('; ')}.`}
            </p>
          )}
        </li>
      </ol>
    </div>
  )
}
