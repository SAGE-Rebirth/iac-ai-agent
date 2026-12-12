# GroundPlan IAC AI Agent

**Infrastructure code that's been checked before you read it.** Describe an environment, or point at a GitHub repo or AWS account. AI agents draft a plan and, once you approve it, write Terraform, CloudFormation, Kubernetes manifests and GitHub Actions. Real validators mark what's wrong, and the agents fix it.

![A plan with the resources that failed validation circled in red](docs/images/plan.png)

## Try it
You need Docker and Make. No API key is required.

```bash
make env   # creates .env with fresh secrets
make up    # builds and starts everything on http://localhost:8080
```

Without a key, GroundPlan IAC AI Agent runs in **demo mode**: agent replies are scripted for one sample project, while the workflow, validators and repair loop are real. For live mode, set `GEMINI_API_KEY` in `.env` and run `make up` again.

## How it works
1. **Understand.** An agent reads your description, repo or account, and asks only questions that would change the design.
2. **Plan.** You get a drawing of every resource, with assumptions, trade-offs and cost drivers. Nothing is written until you approve.
3. **Write.** A specialist agent writes each format.
4. **Check.** OpenTofu, cfn-lint, kubeconform, actionlint, Checkov and a built-in policy run in a sandbox with no secrets and no internet access.
5. **Repair.** Errors go back to the agent that wrote the file, up to three times. Every revision is kept, so you can see what changed.
6. **Deliver.** Download the code or open a pull request. GroundPlan IAC AI Agent never deploys anything.

![The change an agent made to fix a validation error](docs/images/repair.png)

## Engineering highlights
- **Agents can't approve their own work.** Only validators can mark a run "Validated", and a validator that didn't run never counts as a pass.
- **Runs survive crashes.** Steps are checkpointed in Postgres and workers hold leases. If a worker is killed mid-run, another one continues from the last finished step.
- **Predictable orchestration.** A CrewAI Flow controls the steps, and agents return typed, checked output.
- **Built for untrusted input.** Repo contents and model output are both treated as hostile. The [threat model](docs/threat-model.md) covers real bypasses that were found and fixed.
- **Tested at every level.** 130 unit and integration tests, plus a browser test with accessibility scans in light and dark themes.

Read more: [architecture](docs/architecture.md), [threat model](docs/threat-model.md), [AWS setup](docs/aws.md), [demo script](docs/demo.md).

## Development
```bash
(cd frontend && npm ci)
make test    # unit and integration tests, in throwaway containers
make lint    # linting and strict types
make e2e     # browser test against the running app
make evals   # scores live output on 15 scenarios; needs a key and uses tokens
make clean   # removes this project's containers, images and volumes, including the database
```

Built with Python, FastAPI, CrewAI, Gemini, PostgreSQL, React and TypeScript.

## Status
The live Gemini integration is tested against a local stand-in for Google's API, including tool calls, retries and rejected keys. It hasn't been run against the real service yet, so output quality is still unmeasured.
