# Architecture

```mermaid
flowchart LR
  UI[React app] -->|REST and SSE| API[FastAPI]
  API <--> DB[(Postgres<br/>runs, events, files, queue)]
  W[Workers<br/>CrewAI Flow] <--> DB
  W -->|HTTPS| G[Gemini]
  W -->|read only| S[GitHub and AWS]
  W --> V[Validator<br/>no secrets, no internet]
```

## The workflow

```mermaid
flowchart LR
  ingest --> clarify --> A{{You answer}} --> plan --> B{{You approve}} --> generate --> validate
  validate -->|errors| repair --> validate
  validate -->|clean, or repairs stopped helping| review --> deliver
```

`backend/app/agent/flow.py` is a CrewAI Flow. Each reasoning step runs one specialised agent on one typed task.

| Step | Done by | Output |
|---|---|---|
| Ingest | Source Analyst, with file tools for repos | `SourceBrief` |
| Clarify, plan | Solutions Architect | `EnvironmentSpec`, `Plan` |
| Generate, repair | Terraform, CloudFormation, Kubernetes and Pipeline Engineers | `FileSet` |
| **Validate** | **Code only, no agent** | `Report` |
| Review | Security and Cost Reviewer (advice only) | `Review` |

## Decisions

**Agents propose, tools decide.** Only the validator's report can produce "Validated". A tool that crashes, times out or is missing counts as "not run", and that's never a pass.

**No manager agent.** The first version of this project used CrewAI's hierarchical process, where a manager model chose the next step. That made runs unpredictable and impossible to resume. Here the Flow chooses, and agents only do the part that needs judgement.

**One entry point for start, resume and approval.** CrewAI's documentation doesn't say whether a restored Flow skips finished steps, so this doesn't rely on it. `state.phase` names the next step, and a router jumps straight to it. Each step commits its output and the next phase in one transaction. Waiting for a person therefore uses no worker, and a crash repeats at most the step that was running.

**Postgres as the queue.** Workers claim runs with `FOR UPDATE SKIP LOCKED` and hold a lease that they renew. Every write checks the lease, so a stalled worker can't overwrite its replacement. This avoids running a separate broker, and the run, its events and its queue entry can't disagree.

**The event stream is a stored log.** Server-sent events are read from a numbered table. Reloading or reconnecting replays what was missed.

**Repairs have to help.** The engineer who wrote a file gets the exact errors. The loop stops after three attempts, or as soon as a repair doesn't reduce the error count, and the best revision is delivered.

**A curated blocking policy.** Open-source Checkov has no severities, so blocking on everything would mean endless repairs over missing tags. `validator/policy.yaml` lists what blocks: public exposure, missing encryption, excessive privilege and leaked credentials. The rest are warnings.

## Scaling
- **Workers** are stateless: `docker compose up -d --scale worker=4`. Each handles one run at a time.
- **The API** is stateless, and its rate limits live in Postgres, so replicas share them.
- **The validator** runs two jobs at a time (`MAX_CONCURRENT`). Scale it with the workers.
- **First bottleneck:** event streams poll the database every 0.7 seconds each. At several hundred open runs, switch to Postgres `LISTEN/NOTIFY`.

## Running in production
1. Set `ENVIRONMENT=production` and `ALLOWED_ORIGINS=https://your-domain`.
2. Put a TLS proxy in front of port 8080. Configure nginx's `set_real_ip_from` for that proxy; otherwise all users share one address and one rate limit.
3. Use managed Postgres with backups, and store `ENCRYPTION_KEY` in a secret manager.
4. Create accounts with `make user`. Sign-up is closed in production unless you open it.
