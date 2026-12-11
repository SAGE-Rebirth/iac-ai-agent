import { useMemo, useState } from 'react'
import { cloud, layout, NODE } from '../lib/plan'
import { formatName, type Finding, type Plan } from '../lib/types'
import { count } from './ui'

interface Props {
  plan: Plan
  /** Error findings by resource id, at the revision being shown. */
  problems: Map<string, Finding[]>
  onOpenFile?: (path: string, line?: number) => void
}

const clip = (text: string, length: number) => (text.length > length ? `${text.slice(0, length - 1)}…` : text)

export function PlanDrawing({ plan, problems, onOpenFile }: Props) {
  const drawing = useMemo(() => layout(plan.resources), [plan])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const selected = plan.resources.find((r) => r.id === selectedId)
  const linked = (id: string) =>
    !selected || id === selected.id || selected.depends_on.includes(id) ||
    plan.resources.some((r) => r.id === id && r.depends_on.includes(selected.id))
  const nameOf = (id: string) => plan.resources.find((r) => r.id === id)?.name ?? id

  return (
    <div className="drawing">
      <div className="drawing-scroll" tabIndex={0} role="region" aria-label="Plan drawing">
        <svg viewBox={`-8 -8 ${drawing.width + 16} ${drawing.height + 16}`} style={{ minWidth: Math.min(drawing.width * 0.85, 1100) }}
          role="group" aria-label={`${count(plan.resources.length, 'planned resource')}`}>
          <defs>
            <marker id="end" viewBox="0 0 6 6" refX="5.5" refY="3" markerWidth="6" markerHeight="6" orient="auto">
              <path d="M0 0L6 3L0 6z" className="arrow" />
            </marker>
          </defs>
          {drawing.lanes.map((lane) => (
            <g key={lane.name}>
              <rect x="-8" width={drawing.width + 16} y={lane.y} height={lane.height} className="lane" />
              <text x="4" y={lane.y + lane.height / 2} dominantBaseline="middle" className="lane-name">{lane.name}</text>
            </g>
          ))}
          {drawing.edges.map((edge) => {
            const active = selected && (edge.from === selected.id || edge.to === selected.id)
            return (
              <path key={`${edge.from}-${edge.to}`} d={`M${edge.points.map((p) => p.join(' ')).join('L')}`} markerEnd="url(#end)"
                className={`edge ${active ? 'active' : selected ? 'faded' : ''}`} />
            )
          })}
          {drawing.nodes.map(({ resource: r, x, y }) => {
            const errors = problems.get(r.id)?.length ?? 0
            const toggle = () => setSelectedId(selectedId === r.id ? null : r.id)
            return (
              <g key={r.id} className={`node ${linked(r.id) ? '' : 'faded'} ${selectedId === r.id ? 'selected' : ''}`}
                role="button" tabIndex={0} aria-pressed={selectedId === r.id}
                aria-label={`${r.name} ${r.type}${errors ? `, ${count(errors, 'error')}` : ''}`}
                onClick={toggle}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle() }
                }}>
                <rect x={x} y={y} width={NODE.width} height={NODE.height} rx="2" />
                <text x={x + 12} y={y + 22} className="node-name">{clip(r.name, 22)}{' '}</text>
                <text x={x + 12} y={y + 40} className="node-type">{clip(r.type, 25)}</text>
                {errors > 0 && <path d={cloud(x - 5, y - 5, NODE.width + 10, NODE.height + 10)} className="cloud" />}
              </g>
            )
          })}
        </svg>
      </div>
      <div className="inspector" aria-live="polite">
        {selected ? (
          <>
            <h3>{selected.name}</h3>
            <p>{selected.purpose}</p>
            <dl>
              <div><dt>Type</dt><dd>{selected.type}</dd></div>
              <div><dt>Written in</dt><dd>{formatName(selected.format)}</dd></div>
              {selected.depends_on.length > 0 && <div><dt>Depends on</dt><dd>{selected.depends_on.map(nameOf).join(', ')}</dd></div>}
              <div>
                <dt>File</dt>
                <dd>{onOpenFile ? <button className="link" onClick={() => onOpenFile(selected.file)}>{selected.file}</button> : selected.file}</dd>
              </div>
            </dl>
            {problems.get(selected.id)?.map((f, i) => (
              <p key={i} className="problem">
                {f.message}{' '}
                {onOpenFile && <button className="link" onClick={() => onOpenFile(f.file, f.line ?? undefined)}>Show in code</button>}
              </p>
            ))}
          </>
        ) : (
          <p className="muted">
            {problems.size > 0
              ? `${count(problems.size, 'resource')} circled in red failed a check. Select one to see why.`
              : 'Select a resource to see its purpose and what it depends on.'}
          </p>
        )}
      </div>
    </div>
  )
}
