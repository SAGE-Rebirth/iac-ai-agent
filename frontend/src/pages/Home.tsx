import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { ErrorText, Field, StatusMark, timeAgo } from '../components/ui'
import { api } from '../lib/api'
import { FORMATS, formatName, isTerminal, type Connection, type Format, type Meta, type RunSummary } from '../lib/types'

const SOURCES = [
  { id: 'prompt', name: 'A description' },
  { id: 'repo', name: 'A GitHub repo' },
  { id: 'aws', name: 'An AWS account' },
] as const
const PAGE = 30

export function Home({ meta }: { meta: Meta }) {
  return (
    <div className="page">
      <Composer meta={meta} />
      <Runs />
    </div>
  )
}

function Composer({ meta }: { meta: Meta }) {
  const navigate = useNavigate()
  const client = useQueryClient()
  const demo = meta.demo_request !== null
  const [kind, setKind] = useState<(typeof SOURCES)[number]['id']>('prompt')
  const [request, setRequest] = useState(meta.demo_request ?? '')
  const [url, setUrl] = useState('')
  const [connectionId, setConnectionId] = useState('')
  const [formats, setFormats] = useState<Format[]>(demo ? FORMATS.map((f) => f.id) : ['terraform', 'github_actions'])
  const connections = useQuery({ queryKey: ['connections'], queryFn: () => api<Connection[]>('/connections') })
  const github = connections.data?.filter((c) => c.kind === 'github') ?? []
  const aws = connections.data?.filter((c) => c.kind === 'aws' && c.config.role_arn) ?? []

  const create = useMutation({
    mutationFn: () => {
      const source =
        kind === 'repo' ? { kind, url, connection_id: connectionId || null }
        : kind === 'aws' ? { kind, connection_id: connectionId || aws[0]?.id }
        : { kind }
      return api<RunSummary>('/runs', { body: { request, formats, source } })
    },
    onSuccess: (run) => {
      void client.invalidateQueries({ queryKey: ['runs'] })
      void navigate(`/runs/${run.id}`)
    },
  })
  const blocked = formats.length === 0 || request.trim().length < 10 || (kind === 'aws' && aws.length === 0)

  return (
    <form className="composer" onSubmit={(e) => { e.preventDefault(); create.mutate() }}>
      <h1>What do you need to run?</h1>
      <fieldset className="segments">
        <legend>Start from</legend>
        {SOURCES.map((s) => (
          <label key={s.id}>
            <input type="radio" name="source" checked={kind === s.id} disabled={demo && s.id !== 'prompt'}
              onChange={() => { setKind(s.id); setConnectionId('') }} />
            <span>{s.name}</span>
          </label>
        ))}
        {demo && <p className="hint">Repos and AWS accounts need a Gemini key.</p>}
      </fieldset>

      {kind === 'repo' && (
        <div className="pair">
          <Field label="Repository">
            <input type="url" required placeholder="https://github.com/owner/repo" value={url} onChange={(e) => setUrl(e.target.value)} />
          </Field>
          <Field label="Access">
            <select value={connectionId} onChange={(e) => setConnectionId(e.target.value)}>
              <option value="">Public repo</option>
              {github.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </Field>
        </div>
      )}
      {kind === 'aws' && (aws.length > 0 ? (
        <Field label="Account" hint="Groundplan reads the account. It can't change anything in it.">
          <select value={connectionId || aws[0]?.id} onChange={(e) => setConnectionId(e.target.value)}>
            {aws.map((c) => <option key={c.id} value={c.id}>{c.name} ({c.config.region})</option>)}
          </select>
        </Field>
      ) : <p>No AWS account is connected yet. <Link to="/connections">Connect one</Link></p>)}

      <Field
        label={kind === 'prompt' ? 'Describe the environment' : 'What should we build from it?'}
        hint={demo ? 'This is the sample project. Demo mode can only answer this request.' : "Mention traffic, data, region and anything that must not change. Leave out passwords and keys."}
      >
        <textarea rows={6} maxLength={8000} required readOnly={demo} value={request} onChange={(e) => setRequest(e.target.value)}
          placeholder={kind === 'prompt' ? 'A public API in eu-west-1 with a Postgres database and nightly jobs. About 50 requests a second.' : 'A production environment for this service, with staging kept as small as possible.'} />
      </Field>

      <fieldset className="formats">
        <legend>Write it as</legend>
        {FORMATS.map((f) => (
          <label key={f.id}>
            <input type="checkbox" checked={formats.includes(f.id)}
              onChange={(e) => setFormats(e.target.checked ? [...formats, f.id] : formats.filter((x) => x !== f.id))} />
            <span><strong>{f.name}</strong><span className="hint">{f.hint}</span></span>
          </label>
        ))}
      </fieldset>
      <ErrorText error={create.error} />
      <div className="row">
        <button className="button primary large" disabled={blocked || create.isPending}>{create.isPending ? 'Starting' : 'Start planning'}</button>
        <span className="hint">You approve the plan before any code is written.</span>
      </div>
    </form>
  )
}

function Runs() {
  const runs = useInfiniteQuery({
    queryKey: ['runs'],
    queryFn: ({ pageParam }) => api<RunSummary[]>(`/runs?limit=${PAGE}${pageParam && `&before=${encodeURIComponent(pageParam)}`}`),
    initialPageParam: '',
    getNextPageParam: (last) => (last.length === PAGE ? last.at(-1)?.created_at : undefined),
    refetchInterval: (query) => (query.state.data?.pages.flat().some((r) => !isTerminal(r.status)) ? 4000 : false),
  })
  const all = runs.data?.pages.flat() ?? []
  return (
    <section className="runs" aria-labelledby="runs">
      <h2 id="runs">Your runs</h2>
      <ErrorText error={runs.error} />
      {runs.isSuccess && all.length === 0 && <p className="muted">Nothing here yet. Your first plan takes a minute or two.</p>}
      <ul>
        {all.map((run) => (
          <li key={run.id}>
            <Link to={`/runs/${run.id}`}>
              <span className="run-title">{run.title}</span>
              <StatusMark run={run} />
              <span className="muted">{run.formats.map(formatName).join(', ')}</span>
              <time className="muted" dateTime={run.created_at}>{timeAgo(run.created_at)}</time>
            </Link>
          </li>
        ))}
      </ul>
      {runs.hasNextPage && <button className="button" disabled={runs.isFetchingNextPage} onClick={() => void runs.fetchNextPage()}>Show older runs</button>}
    </section>
  )
}
