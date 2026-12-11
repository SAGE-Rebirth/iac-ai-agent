export type Format = 'terraform' | 'cloudformation' | 'kubernetes' | 'github_actions'
export type Status =
  | 'queued' | 'running' | 'awaiting_answers' | 'awaiting_approval' | 'completed' | 'failed' | 'cancelled'
export type Verdict = 'validated' | 'needs_attention' | null
export type Layer = 'edge' | 'compute' | 'data' | 'network' | 'security' | 'delivery'

export interface Question { id: string; text: string; why: string; options: string[]; default: string }
export interface Spec {
  name: string
  summary: string
  region: string
  components: { id: string; name: string; service: string; purpose: string }[]
  constraints: string[]
  questions: Question[]
}
export interface Resource {
  id: string
  name: string
  type: string
  format: Format
  layer: Layer
  purpose: string
  file: string
  depends_on: string[]
}
export interface Plan {
  summary: string
  resources: Resource[]
  files: { path: string; format: Format; purpose: string }[]
  assumptions: string[]
  trade_offs: string[]
  cost_drivers: string[]
}
export interface Finding {
  tool: string
  rule: string
  severity: 'error' | 'warning'
  message: string
  file: string
  line: number | null
}
export interface Report {
  tools: { tool: string; format: Format; status: 'passed' | 'failed' | 'not_run'; detail: string }[]
  findings: Finding[]
}
export interface ReviewItem {
  severity: 'high' | 'medium' | 'low'
  area: string
  title: string
  detail: string
  file: string | null
}
export interface FileVersion { path: string; format: Format; revision: number; content: string }
export interface RunSummary {
  id: string
  title: string
  status: Status
  verdict: Verdict
  phase: string
  source_kind: 'prompt' | 'repo' | 'aws'
  formats: Format[]
  llm_mode: 'demo' | 'live'
  tokens: number
  created_at: string
  updated_at: string
}
export interface Run extends RunSummary {
  request: string
  source: { kind: string; url?: string }
  state: {
    spec: Spec | null
    plan: Plan | null
    review: { summary: string; items: ReviewItem[] } | null
    answers: Record<string, string>
    revision: number
    best_revision: number
    repairs: number
  }
  error: string | null
  llm_calls: number
  cancel_requested: boolean
  files: FileVersion[]
  reports: { revision: number; report: Report }[]
}
export interface RunEvent {
  seq: number
  step: string
  type: string
  payload: { message?: string; agent?: string | null; tool?: string; args?: string; gaps?: string[]; revision?: number }
  at: string
}
export interface Connection {
  id: string
  kind: 'github' | 'aws'
  name: string
  config: { region?: string; role_arn?: string | null; external_id?: string }
  created_at: string
}
export interface Me { email: string; workspace: string }
export interface Meta { llm_mode: 'demo' | 'live'; model: string | null; demo_request: string | null; allow_signup: boolean }
export interface Usage {
  runs: number
  runs_limit: number
  tokens: number
  tokens_limit: number
  validated: number
  completed: number
  days: { day: string; runs: number; tokens: number }[]
}

export const FORMATS: { id: Format; name: string; hint: string }[] = [
  { id: 'terraform', name: 'Terraform', hint: 'HCL, also runs on OpenTofu' },
  { id: 'cloudformation', name: 'CloudFormation', hint: 'YAML templates for AWS' },
  { id: 'kubernetes', name: 'Kubernetes', hint: 'YAML manifests' },
  { id: 'github_actions', name: 'GitHub Actions', hint: 'YAML workflows' },
]
export const formatName = (id: Format) => FORMATS.find((f) => f.id === id)?.name ?? id
export const isTerminal = (s: Status) => s === 'completed' || s === 'failed' || s === 'cancelled'
