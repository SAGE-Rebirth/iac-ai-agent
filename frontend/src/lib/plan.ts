import type { FileVersion, Finding, Layer, Resource } from './types'

export const LANES: { id: Layer; name: string }[] = [
  { id: 'delivery', name: 'Delivery' },
  { id: 'edge', name: 'Edge' },
  { id: 'compute', name: 'Compute' },
  { id: 'data', name: 'Data' },
  { id: 'security', name: 'Security' },
  { id: 'network', name: 'Network' },
]

export const NODE = { width: 168, height: 54 }
const LANE_LABEL = 84
const GAP = 44
const TRACK = 9
const BAND = 11

export interface Placed { resource: Resource; x: number; y: number }
export interface Drawing {
  width: number
  height: number
  lanes: { name: string; y: number; height: number }[]
  nodes: Placed[]
  edges: { from: string; to: string; points: [number, number][] }[]
}

interface Slot { resource: Resource; row: number; x: number }

/**
 * Lays resources out in rows by layer and wires them like a circuit board. Each wire gets its own
 * port, its own track in the gutters between rows, and its own channel past the rows in between,
 * so no wire runs behind a box or on top of another wire.
 */
export function layout(resources: Resource[]): Drawing {
  const lanes = LANES.filter((lane) => resources.some((r) => r.layer === lane.id))
  const widest = Math.max(1, ...lanes.map((lane) => resources.filter((r) => r.layer === lane.id).length))
  const inner = widest * (NODE.width + GAP) + GAP
  const slots = new Map<string, Slot>()
  lanes.forEach((lane, row) => {
    const pull = (r: Resource) => {
      const linked = [...slots.values()].filter(
        (s) => s.resource.depends_on.includes(r.id) || r.depends_on.includes(s.resource.id),
      )
      return linked.length ? linked.reduce((sum, s) => sum + s.x, 0) / linked.length : inner / 2
    }
    const members = resources.filter((r) => r.layer === lane.id).map((r) => ({ r, at: pull(r) })).sort((a, b) => a.at - b.at)
    const step = inner / members.length
    members.forEach(({ r }, i) => slots.set(r.id, { resource: r, row, x: LANE_LABEL + step * (i + 0.5) - NODE.width / 2 }))
  })

  const links = resources.flatMap((r) =>
    r.depends_on.flatMap((id) => {
      const a = slots.get(r.id)
      const b = slots.get(id)
      return a && b && a !== b ? [{ a, b }] : []
    }),
  )

  // Ports: spread the wires on each side of a box, ordered by where they lead.
  const side = (from: Slot, to: Slot) => (to.row < from.row ? 'top' : 'bottom')
  const ends = links.flatMap((link, i) => [
    { key: `${i}a`, self: link.a, other: link.b }, { key: `${i}b`, self: link.b, other: link.a },
  ])
  // Every vertical run reserves its column in the gutters it spans, counted from the row above.
  const taken: { x: number; top: number; bottom: number }[] = []
  const clear = (x: number, top: number, bottom: number) =>
    taken.every((t) => Math.abs(t.x - x) >= TRACK - 1 || t.bottom <= top || t.top >= bottom)
  const ports = new Map<string, number>()
  for (const end of ends) {
    const peers = ends
      .filter((e) => e.self === end.self && side(e.self, e.other) === side(end.self, end.other))
      .sort((m, n) => m.other.x - n.other.x || m.key.localeCompare(n.key))
    const ideal = end.self.x + (NODE.width * (peers.indexOf(end) + 1)) / (peers.length + 1)
    const top = side(end.self, end.other) === 'top' ? end.self.row - 1 : end.self.row
    const nudges = Array.from({ length: NODE.width }, (_, n) => ideal + (n % 2 ? -1 : 1) * Math.ceil(n / 2))
    const x = nudges.find((c) => c > end.self.x + 5 && c < end.self.x + NODE.width - 5 && clear(c, top, top + 1)) ?? ideal
    taken.push({ x, top, bottom: top + 1 })
    ports.set(end.key, x)
  }
  const port = (key: string) => ports.get(key) ?? 0

  // Channels: vertical runs through the gaps between boxes in the rows a wire passes.
  const channel = (top: number, bottom: number, near: number) => {
    const boxes = [...slots.values()].filter((s) => s.row > top && s.row < bottom)
    const free = (x: number) =>
      boxes.every((s) => x < s.x - 8 || x > s.x + NODE.width + 8) && clear(x, top, bottom)
    for (let offset = 0; ; offset += 4) {
      const x = [near - offset, near + offset].find((c) => c > LANE_LABEL && free(c))
      if (x !== undefined) {
        taken.push({ x, top, bottom })
        return x
      }
    }
  }

  // Tracks: gutter n sits below row n, and every horizontal run in it gets its own line.
  const used = lanes.map(() => 0)
  const track = (gutter: number) => {
    const index = used[gutter] ?? 0
    used[gutter] = index + 1
    return { gutter, index }
  }
  const wires = links.map(({ a, b }, i) => {
    const ax = port(`${i}a`)
    const bx = port(`${i}b`)
    const [top, bottom] = a.row < b.row ? [a.row, b.row] : [b.row, a.row]
    if (bottom - top < 2) return { a, b, ax, bx, runs: [{ x: bx, ...track(top) }] }
    const x = channel(top, bottom, (ax + bx) / 2)
    const down = a.row < b.row
    const first = track(down ? top : bottom - 1)
    const second = track(down ? bottom - 1 : top)
    return { a, b, ax, bx, runs: [{ x, ...first }, { x: bx, ...second }] }
  })

  const gutter = used.map((n) => 2 * BAND + 14 + n * TRACK)
  const rowY = lanes.map((_, row) => BAND + gutter.slice(0, row).reduce((sum, g) => sum + NODE.height + g, 0))
  const y = (row: number) => rowY[row] ?? 0
  return {
    width: Math.max(LANE_LABEL + inner, ...taken.map((t) => t.x + 8)),
    height: y(lanes.length - 1) + NODE.height + (used.at(-1) ? (gutter.at(-1) ?? 0) : BAND),
    lanes: lanes.map((lane, row) => ({ name: lane.name, y: y(row) - BAND, height: NODE.height + 2 * BAND })),
    nodes: [...slots.values()].map((s) => ({ resource: s.resource, x: s.x, y: y(s.row) })),
    edges: wires.map(({ a, b, ax, bx, runs }) => {
      const points: [number, number][] = [[ax, y(a.row) + (side(a, b) === 'top' ? 0 : NODE.height)]]
      for (const run of runs) {
        const trackY = y(run.gutter) + NODE.height + BAND + 9 + run.index * TRACK
        points.push([points.at(-1)?.[0] ?? ax, trackY], [run.x, trackY])
      }
      points.push([bx, y(b.row) + (side(b, a) === 'top' ? 0 : NODE.height)])
      return { from: a.resource.id, to: b.resource.id, points }
    }),
  }
}

/** A scalloped outline, the drafting convention for "this area changed or needs attention". */
export function cloud(x: number, y: number, width: number, height: number): string {
  const side = (length: number) => Math.max(2, Math.round(length / 17))
  const columns = side(width)
  const rows = side(height)
  const dx = width / columns
  const dy = height / rows
  const arcs = (n: number, sx: number, sy: number) => {
    const r = Math.hypot(sx, sy) * 0.56
    return `a${r} ${r} 0 0 1 ${sx} ${sy}`.repeat(n)
  }
  return `M${x} ${y}${arcs(columns, dx, 0)}${arcs(rows, 0, dy)}${arcs(columns, -dx, 0)}${arcs(rows, 0, -dy)}Z`
}

/** Every file at a revision: the newest version of each path up to it. */
export function filesAt(files: FileVersion[], revision: number): FileVersion[] {
  const latest = new Map<string, FileVersion>()
  for (const file of files) {
    const known = latest.get(file.path)
    if (file.revision <= revision && (!known || file.revision > known.revision)) latest.set(file.path, file)
  }
  return [...latest.values()].sort((a, b) => a.path.localeCompare(b.path))
}

const plain = (text: string) => text.toLowerCase().replace(/[^a-z0-9]/g, '')

/** Finds which planned resource a finding is about: by its enclosing declaration, then its message. */
export function resourceFor(finding: Finding, resources: Resource[], content: string | undefined): string | null {
  const candidates = resources.filter((r) => r.file === finding.file)
  const mentions = (text: string) =>
    candidates.filter((r) => new RegExp(`(^|[^\\w:])${r.type.replace(/[^\w]/g, '\\$&')}($|[^\\w:])`).test(text))
  const named = mentions(finding.message)
  if (named.length === 1) return named[0]?.id ?? null
  if (finding.line && content) {
    const lines = content.split('\n')
    for (let i = Math.min(finding.line, lines.length) - 1; i >= 0; i--) {
      const declared = mentions(lines[i] ?? '')
      if (declared.length < 2) {
        if (declared[0]) return declared[0].id
        continue
      }
      // Several resources share this type, so compare names with the declaration, then use order.
      const nearby = plain(`${lines[i - 1] ?? ''} ${lines[i] ?? ''}`)
      const earlier = lines.slice(0, i).filter((l) => mentions(l).length > 0 && mentions(l)[0]?.type === declared[0]?.type).length
      return (declared.find((r) => nearby.includes(plain(r.name))) ?? declared[earlier] ?? declared[0])?.id ?? null
    }
  }
  return (named[0] ?? candidates[0])?.id ?? null
}
