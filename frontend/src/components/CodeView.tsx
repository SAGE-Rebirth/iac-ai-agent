import { useQuery } from '@tanstack/react-query'
import { diffLines } from 'diff'
import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { filesAt } from '../lib/plan'
import type { FileVersion, Finding, Run } from '../lib/types'

export interface Target { path: string; line?: number }

interface Props {
  run: Run
  revision: number
  findings: Finding[]
  target: Target | null
  onSelect: (target: Target) => void
}

export function CodeView({ run, revision, findings, target, onSelect }: Props) {
  const files = useMemo(() => filesAt(run.files, revision), [run.files, revision])
  const file = files.find((f) => f.path === target?.path) ?? files[0]
  const previous = file && revision > 0 && file.revision === revision
    ? filesAt(run.files, revision - 1).find((f) => f.path === file.path) : undefined
  const [showChanges, setShowChanges] = useState(true)
  if (!file) return <p className="empty">Code appears here once you approve the plan.</p>

  const here = findings.filter((f) => f.file === file.path)
  return (
    <div className="code-layout">
      <nav aria-label="Files" className="files">
        {files.map((f) => {
          const errors = findings.filter((x) => x.file === f.path && x.severity === 'error').length
          const name = f.path.split('/').at(-1)
          return (
            <button key={f.path} className={f.path === file.path ? 'current' : ''} aria-current={f.path === file.path}
              onClick={() => onSelect({ path: f.path })}>
              <span className="file-name">{name}</span>
              <span className="file-folder">{f.path.slice(0, -(name?.length ?? 0) - 1)}</span>
              {errors > 0 && <span className="file-errors" title="Errors">{errors}<span className="sr"> errors</span></span>}
              {revision > 0 && f.revision === revision && <Delta revision={revision} />}
            </button>
          )
        })}
      </nav>
      <div className="code-pane">
        <div className="code-bar">
          <span className="code-path">{file.path}</span>
          {previous && (
            <label className="check">
              <input type="checkbox" checked={showChanges} onChange={(e) => setShowChanges(e.target.checked)} />
              Show what revision {revision} changed
            </label>
          )}
          <CopyButton text={file.content} />
        </div>
        {previous && showChanges
          ? <Diff before={previous.content} after={file.content} />
          : <Source key={file.path + file.revision} file={file} findings={here} line={target?.path === file.path ? target.line : undefined} />}
      </div>
    </div>
  )
}

/** The numbered triangle that marks a revised area on a drawing. */
const Delta = ({ revision }: { revision: number }) => (
  <svg viewBox="0 0 20 18" width="20" height="18" className="delta" role="img" aria-label={`Changed in revision ${revision}`}>
    <path d="M10 1.5L18.8 16.5H1.2z" />
    <text x="10" y="14.4" textAnchor="middle">{revision}</text>
  </svg>
)

function CopyButton({ text }: { text: string }) {
  const [label, setLabel] = useState('Copy')
  const copy = () => {
    navigator.clipboard.writeText(text).then(() => setLabel('Copied'), () => setLabel("Couldn't copy"))
    setTimeout(() => setLabel('Copy'), 1600)
  }
  return <button className="button quiet small" onClick={copy} aria-live="polite">{label}</button>
}

function Source({ file, findings, line }: { file: FileVersion; findings: Finding[]; line?: number }) {
  // Loaded on demand: the highlighter is the largest part of the app.
  const tokens = useQuery({
    queryKey: ['tokens', file.path, file.revision, file.content],
    queryFn: async () => (await import('../lib/highlight')).tokenize(file.content, file.path),
    staleTime: Infinity,
  })
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (line) ref.current?.querySelector(`[data-line="${line}"]`)?.scrollIntoView({ block: 'center' })
  }, [line, tokens.data])
  const lines = file.content.replace(/\n$/, '').split('\n')
  const unplaced = findings.filter((f) => !f.line)

  return (
    <div className="code" ref={ref} tabIndex={0} role="region" aria-label={`Contents of ${file.path}`}>
      {unplaced.map((f, i) => <Pin key={i} finding={f} />)}
      {lines.map((text, i) => {
        const pinned = findings.filter((f) => f.line === i + 1)
        const severity = pinned.some((f) => f.severity === 'error') ? 'has-error' : pinned.length ? 'has-warning' : ''
        return (
          <Fragment key={i}>
            <div className={`line ${severity} ${line === i + 1 ? 'target' : ''}`} data-line={i + 1}>
              <span className="number">{i + 1}</span>
              <span className="text">
                {tokens.data?.[i]?.map((t, j) => <span key={j} style={{ color: t.color }}>{t.content}</span>) ?? text}
              </span>
            </div>
            {pinned.map((f, j) => <Pin key={j} finding={f} />)}
          </Fragment>
        )
      })}
    </div>
  )
}

const Pin = ({ finding }: { finding: Finding }) => (
  <div className={`pin ${finding.severity}`}>
    <strong>{finding.severity === 'error' ? 'Error' : 'Warning'}</strong> {finding.message}
    <span className="rule">{finding.tool} {finding.rule}</span>
  </div>
)

function Diff({ before, after }: { before: string; after: string }) {
  const rows = useMemo(() => {
    let number = 0
    return diffLines(before, after).flatMap((part) =>
      part.value.replace(/\n$/, '').split('\n').map((text) => ({
        text, kind: part.added ? 'added' : part.removed ? 'removed' : 'same', number: part.removed ? null : ++number,
      })),
    )
  }, [before, after])
  const near = (i: number) => rows.slice(Math.max(0, i - 3), i + 4).some((r) => r.kind !== 'same')
  return (
    <div className="code" tabIndex={0} role="region" aria-label="Changes in this revision">
      {rows.map((row, i) => {
        if (!near(i)) return near(i - 1) || i === 0 ? <div key={i} className="fold" aria-hidden="true">Unchanged lines</div> : null
        return (
          <div key={i} className={`line ${row.kind}`}>
            <span className="number">{row.number}</span>
            <span className="sign">{row.kind === 'added' ? '+' : row.kind === 'removed' ? '-' : ' '}</span>
            <span className="text">{row.text}</span>
          </div>
        )
      })}
    </div>
  )
}
