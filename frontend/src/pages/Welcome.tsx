import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useEffect, useState } from 'react'
import { ErrorText, Field, Logo, ThemeToggle } from '../components/ui'
import { api } from '../lib/api'
import { cloud } from '../lib/plan'
import type { Me, Meta } from '../lib/types'

export function Welcome({ meta }: { meta: Meta }) {
  const client = useQueryClient()
  const [joining, setJoining] = useState(meta.allow_signup)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const enter = useMutation({
    mutationFn: () => api<Me>(joining ? '/auth/register' : '/auth/login', { body: { email, password } }),
    onSuccess: (me) => client.setQueryData(['me'], me),
  })
  return (
    <div className="welcome">
      <header><span className="brand"><Logo /> Groundplan</span><ThemeToggle /></header>
      <main>
        <section className="pitch">
          <h1>Infrastructure code that's been checked before you read it</h1>
          <p className="lead">
            Describe an environment, or point at a repo or AWS account. Agents draft the plan and, once you approve it,
            write the code. Real validators mark what's wrong, and the agents fix it.
          </p>
          <Sample />
        </section>
        <form className="sign-in" onSubmit={(e) => { e.preventDefault(); enter.mutate() }}>
          <h2>{joining ? 'Create an account' : 'Sign in'}</h2>
          <Field label="Email"><input type="email" required autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} /></Field>
          <Field label="Password" hint={joining ? 'At least 10 characters' : undefined}>
            <input type="password" required minLength={10} autoComplete={joining ? 'new-password' : 'current-password'} value={password} onChange={(e) => setPassword(e.target.value)} />
          </Field>
          <ErrorText error={enter.error} />
          <button className="button primary large" disabled={enter.isPending}>{joining ? 'Create account' : 'Sign in'}</button>
          {meta.allow_signup && (
            <button type="button" className="link" onClick={() => { setJoining(!joining); enter.reset() }}>
              {joining ? 'I already have an account' : 'Create an account instead'}
            </button>
          )}
        </form>
      </main>
    </div>
  )
}

const BOXES = [
  { x: 20, y: 20, name: 'Orders API', type: 'Deployment' },
  { x: 290, y: 20, name: 'Order events', type: 'AWS::SQS::Queue' },
  { x: 20, y: 140, name: 'Orders database', type: 'aws_db_instance' },
  { x: 290, y: 140, name: 'Private subnets', type: 'aws_subnet' },
]

/** One real correction from the sample project: draft, marked up, then fixed. */
function Sample() {
  const [stage, setStage] = useState(() => (matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 0))
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const timers = [setTimeout(() => setStage(1), 900), setTimeout(() => setStage(2), 4200)]
    return () => timers.forEach(clearTimeout)
  }, [])
  return (
    <figure className="sample">
      <svg viewBox="0 0 490 214" role="img" aria-label="A plan with four linked resources. The database is circled in red because it isn't encrypted.">
        <path d="M110 74V140M200 47H290M200 167H290" className="edge" />
        {BOXES.map((b) => (
          <g key={b.name} className="node">
            <rect x={b.x} y={b.y} width="180" height="54" rx="2" />
            <text x={b.x + 12} y={b.y + 22} className="node-name">{b.name}</text>
            <text x={b.x + 12} y={b.y + 40} className="node-type">{b.type}</text>
          </g>
        ))}
        {stage === 1 && <path d={cloud(14, 134, 192, 66)} className="cloud draw" pathLength="1" />}
      </svg>
      <figcaption>
        <span className={stage === 1 ? 'problem' : ''}>
          {stage === 0 ? 'Revision 0. Checking the first draft.'
            : stage === 1 ? "Revision 0. Checkov: the database isn't encrypted at rest."
            : 'Revision 1. Encryption turned on. Every check passes.'}
        </span>
        <button className="link" onClick={() => setStage((stage + 1) % 3)}>Next</button>
      </figcaption>
    </figure>
  )
}
