import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, NavLink, Route, Routes } from 'react-router'
import { Logo, ThemeToggle } from './components/ui'
import { api, ApiError } from './lib/api'
import type { Me, Meta } from './lib/types'
import { Connections } from './pages/Connections'
import { Home } from './pages/Home'
import { RunPage } from './pages/RunPage'
import { UsagePage } from './pages/UsagePage'
import { Welcome } from './pages/Welcome'

export function App() {
  const client = useQueryClient()
  const me = useQuery({ queryKey: ['me'], queryFn: () => api<Me>('/auth/me') })
  const meta = useQuery({ queryKey: ['meta'], queryFn: () => api<Meta>('/meta'), staleTime: Infinity })
  const signOut = useMutation({
    mutationFn: () => api('/auth/logout', { method: 'POST' }),
    onSuccess: () => {
      client.removeQueries({ predicate: (q) => q.queryKey[0] !== 'meta' })
      void client.resetQueries({ queryKey: ['me'] })
    },
  })

  if (me.isPending || meta.isPending) return <p className="center muted" role="status">Loading</p>
  if (meta.isError || (me.isError && !(me.error instanceof ApiError && me.error.status === 401))) {
    return (
      <main className="center stack">
        <h1>Can't reach the server</h1>
        <p>Check that the API is running, then try again.</p>
        <button className="button" onClick={() => { void me.refetch(); void meta.refetch() }}>Try again</button>
      </main>
    )
  }
  if (!me.data || me.isError) return <Welcome meta={meta.data} />

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="topbar">
        <Link to="/" className="brand"><Logo /> Groundplan</Link>
        <nav aria-label="Main">
          <NavLink to="/" end>Runs</NavLink>
          <NavLink to="/connections">Connections</NavLink>
          <NavLink to="/usage">Usage</NavLink>
        </nav>
        <div className="account">
          <span className="email">{me.data.email}</span>
          <ThemeToggle />
          <button className="button quiet" onClick={() => signOut.mutate()}>Sign out</button>
        </div>
      </header>
      {meta.data.llm_mode === 'demo' && (
        <aside className="demo-note" aria-label="Demo mode">
          <strong>Demo mode.</strong> Agent replies are scripted for one sample project. The workflow and validators are
          real. Add a Gemini key to use your own.
        </aside>
      )}
      <main id="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={<Home meta={meta.data} />} />
          <Route path="/runs/:id" element={<RunPage />} />
          <Route path="/connections" element={<Connections />} />
          <Route path="/usage" element={<UsagePage />} />
          <Route path="*" element={<div className="center stack"><h1>Page not found</h1><Link to="/">Go to your runs</Link></div>} />
        </Routes>
      </main>
    </>
  )
}
