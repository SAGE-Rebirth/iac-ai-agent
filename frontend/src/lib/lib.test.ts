import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { cloud, filesAt, layout, NODE, resourceFor } from './plan'
import { buildTimeline } from './timeline'
import type { FileVersion, Finding, Plan, Resource, RunEvent } from './types'

const resource = (id: string, over: Partial<Resource> = {}): Resource => ({
  id, name: id, type: `aws_${id}`, format: 'terraform', layer: 'data', purpose: '', file: 'terraform/a.tf',
  depends_on: [], ...over,
})
const finding = (over: Partial<Finding>): Finding => ({
  tool: 't', rule: 'r', severity: 'error', message: '', file: 'terraform/a.tf', line: null, ...over,
})
let seq = 0
const event = (type: string, step: string, payload: RunEvent['payload'] = {}, second = 0): RunEvent => ({
  seq: ++seq, type, step, payload, at: new Date(second * 1000).toISOString(),
})

describe('layout', () => {
  it('places every node without overlap and draws only known links', () => {
    const items = [
      resource('a', { depends_on: ['b', 'c', 'missing'] }), resource('b'), resource('c', { layer: 'network' }),
    ]
    const drawing = layout(items)
    expect(drawing.nodes).toHaveLength(3)
    expect(drawing.edges.map((e) => e.to)).toEqual(['b', 'c'])
    const [a, b] = drawing.nodes.filter((n) => n.resource.layer === 'data').map((n) => n.x).sort((x, y) => x - y)
    expect((b ?? 0) - (a ?? 0)).toBeGreaterThan(168)
    expect(drawing.lanes.map((l) => l.name)).toEqual(['Data', 'Network'])
  })

  it('never runs a wire through a box or along another wire', () => {
    const plan = JSON.parse(readFileSync('../backend/app/llm/scenario/plan.json', 'utf8')) as Plan
    const { nodes, edges } = layout(plan.resources)
    expect(edges.length).toBeGreaterThan(12)
    const segments = edges.flatMap((e, wire) =>
      e.points.slice(1).map((to, i) => ({ wire, from: e.points[i] ?? to, to })).filter((s) => s.from[0] !== s.to[0] || s.from[1] !== s.to[1]),
    )
    const span = (s: (typeof segments)[number], axis: 0 | 1) => [Math.min(s.from[axis], s.to[axis]), Math.max(s.from[axis], s.to[axis])] as const
    const overlap = (a: readonly [number, number], b: readonly [number, number]) => Math.min(a[1], b[1]) - Math.max(a[0], b[0])
    for (const s of segments) {
      for (const n of nodes) {
        const inside = overlap(span(s, 0), [n.x, n.x + NODE.width]) >= 0 && overlap(span(s, 1), [n.y, n.y + NODE.height]) > 0
        expect(inside, `wire ${s.wire} crosses ${n.resource.id}`).toBe(false)
      }
      for (const other of segments.filter((o) => o.wire > s.wire)) {
        for (const axis of [0, 1] as const) {
          const along = axis === 0 ? 1 : 0
          const parallel = s.from[axis] === s.to[axis] && other.from[axis] === other.to[axis] && s.from[axis] === other.from[axis]
          expect(parallel && overlap(span(s, along), span(other, along)) > 0, `wires ${s.wire} and ${other.wire}`).toBe(false)
        }
      }
    }
  })

  it('draws a closed cloud', () => expect(cloud(0, 0, 100, 50)).toMatch(/^M0 0a.*Z$/))
})

describe('resourceFor', () => {
  const items = [resource('group', { type: 'aws_security_group' }), resource('db', { type: 'aws_db_instance' })]
  const content = 'resource "aws_security_group" "x" {\n}\nresource "aws_db_instance" "y" {\n  bad = 1\n}'

  it('uses the message, then the enclosing block', () => {
    expect(resourceFor(finding({ message: 'Encrypt it (aws_db_instance.y)' }), items, content)).toBe('db')
    expect(resourceFor(finding({ line: 4 }), items, content)).toBe('db')
    expect(resourceFor(finding({ line: 2 }), items, content)).toBe('group')
  })

  it('tells apart resources of the same type', () => {
    const queues = ['Failed messages', 'Order events'].map((name) => resource(name, { name, type: 'AWS::SQS::Queue' }))
    const yaml = '  Dead:\n    Type: AWS::SQS::Queue\n  OrderEvents:\n    Type: AWS::SQS::Queue\n    Bad: 1'
    expect(resourceFor(finding({ line: 5 }), queues, yaml)).toBe('Order events')
    expect(resourceFor(finding({ line: 2 }), queues, yaml)).toBe('Failed messages')
  })

  it('ignores resources in other files', () => {
    expect(resourceFor(finding({ file: 'terraform/b.tf' }), items, content)).toBeNull()
  })
})

it('filesAt keeps the newest version up to a revision', () => {
  const file = (path: string, revision: number): FileVersion => ({ path, revision, format: 'terraform', content: `${revision}` })
  const files = [file('a', 0), file('a', 1), file('b', 0), file('a', 2)]
  expect(filesAt(files, 1).map((f) => f.path + f.revision)).toEqual(['a1', 'b0'])
})

describe('buildTimeline', () => {
  it('pairs starts with completions and keeps tool calls', () => {
    const entries = buildTimeline(
      [
        event('step_started', 'ingest', { agent: 'Source Analyst' }, 0),
        event('tool_used', 'ingest', { tool: 'read_file', args: 'Dockerfile' }, 1),
        event('step_completed', 'ingest', { message: 'A Node app' }, 5),
        event('step_started', 'clarify', { agent: 'Solutions Architect' }, 5),
      ],
      'running',
    )
    expect(entries.map((e) => e.state)).toEqual(['done', 'active'])
    expect(entries[0]).toMatchObject({ seconds: 5, message: 'A Node app', details: ['read_file Dockerfile'] })
  })

  it('drops interrupted work that will run again, and marks failures', () => {
    const entries = buildTimeline(
      [
        event('step_started', 'plan'), event('run_resumed', 'plan'), event('step_started', 'plan'),
        event('run_failed', 'plan', { message: 'Out of tokens' }),
      ],
      'failed',
    )
    expect(entries.map((e) => [e.title, e.state])).toEqual([['Resumed', 'note'], ['Design the plan', 'failed']])
  })
})
