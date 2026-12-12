# Threat model

Reviewed against the code on 8 and 12 December 2026 using STRIDE.

## What's protected
- **Assets:** stored GitHub tokens, the model and AWS keys, customers' infrastructure details, and the meaning of "Validated".
- **Untrusted input:** requests, repo contents, AWS resource names, and everything a model writes.
- **Boundaries:** browser to API, worker to model, worker to validator, worker to GitHub and AWS.

## Found and fixed in this review
| Severity | Problem | Fix |
|---|---|---|
| High | Generated code could switch off its own checks. CloudFormation `checkov` metadata got a public, unencrypted database past every validator. | `policy` in `validator/service.py` inspects parsed YAML keys, so quoting and escapes can't hide them |
| High | Open sign-up by default would let strangers spend the model budget of a public server. | Closed in production unless enabled; `make user` adds accounts |
| Medium | Text in a malicious repo could steer an agent into adding a `local-exec` provisioner or an unknown GitHub Action, which would run with the user's credentials. | Provisioners, including ones behind comments, and actions from unlisted publishers block validation |
| Medium | Ten wrong passwords locked any account for 15 minutes, from anywhere. | Limited per address and account, with a higher limit per account |
| Medium | One user could hold unlimited event streams open. | 20 per address, in `frontend/nginx.conf` |
| Low | Opening pull requests and changing connections left no record. | Logged with the user's ID |

## Found and fixed on 12 December 2026
Each fix was also tested against the most likely way around it, shown in the last column.

| Severity | Problem | Fix | Way around it, also closed |
|---|---|---|---|
| High | A backend or `cloud` block could ship state, generated passwords included, to any address on `apply`. `tofu init -backend=false` never looked at it, so the run still validated. | Policy `no-remote-state`: only an empty partial backend, filled in at init, passes | A hardcoded `s3` backend pointing at a bucket anyone can write to; `terraform_remote_state` reads; labels hidden with `\u` escapes |
| Medium | `file(pathexpand(var.p))` read the applier's own files, such as `~/.aws/credentials`. Variables hide the path from `validate`. | Policy `no-host-files` bans the file-reading functions, since the bundle only holds `.tf` files, and `source` or `filename` set directly on any resource | `aws_s3_object.source` with a path shaped like a provider address; a `#` comment between `file` and `(`, which HCL allows inside brackets; `${file(...)}` in a heredoc; a `"}"` in a string or comment to make the block look closed |
| Medium | `endpoints`, `http_proxy` or `insecure` in a provider sent signed AWS requests to someone else. | Policy `no-endpoint-override` | Comments between the name and `=` |
| Medium | A generated workflow on `pull_request_target` would give fork pull requests the repo's secrets. | Policy `no-pull-request-target` | List, mapping and YAML-alias forms of `on:` |
| Medium | A pull request reused an existing branch with that name as-is, while its body said every validator passed. | The branch's diff must change exactly our files, to exactly our content | An extra file next to ours, a rename onto our path, or a diff too long for GitHub to list |
| Medium | Model-written assumptions went into the pull request body as markdown, where an image link makes GitHub fetch a URL carrying data from a private repo. | Model and validator text is shown in code spans | Backticks to close the span early; a `\|` to split a table cell |
| Medium | An event stream for a run waiting on the user never ended, and kept streaming after sign-out. | The session is checked again every 30 seconds, and streams last 15 minutes before the browser reconnects | — |
| Low | `.netrc`, `.git-credentials`, kubeconfig and Docker config files reached the model. Quoted passphrases were only partly redacted. | Skipped by name and redacted by content | The same files renamed |
| Low | Runs from last month could be continued, spending tokens that no monthly allowance counted. | Refused | Runs already queued at the turn of the month are still capped by the per-run budget |
| Low | Unlimited connections per workspace; role ARN changes weren't logged. | 20 per workspace, under a lock; changes logged | Parallel requests racing past the limit |

The Terraform rules run on a small HCL lexer in `validator/service.py` rather than on raw text. It removes comments and tracks strings, interpolations and heredocs, so a rule can tell code from a mention and see which block an argument belongs to. The second review round found the comment and block bypasses above in an earlier regex-only version.

## Existing defences
| Threat | Defence |
|---|---|
| Spoofing | Argon2 passwords, random session tokens stored only as hashes, HttpOnly SameSite cookies, origin and header checks on writes |
| Tampering | Typed model output, an allowlist for file paths, lease-fenced writes |
| Information disclosure | Workspace check on every query, encrypted GitHub tokens, redaction before model calls, AWS collectors that copy named fields only |
| Denial of service | Quotas, token budgets, size and time limits on repos, resource limits on validators |
| Elevation of privilege | Containers with no capabilities and read-only disks; a validator with no secrets, database or internet; read-only AWS roles with server-generated external IDs |

## Accepted for now
- **Validators can't judge intent.** Valid code can still be wrong, for example a startup script that downloads something unwanted, or an `aws_s3_object` that uploads a relative path such as `secrets/prod` from the repo. Checkov also can't evaluate every expression, so a computed `publicly_accessible` can slip past it. Review the code before applying it.
- **Requests and source summaries go to Google** in live mode. Redaction catches known secret formats, not every possible secret.
- **No password reset, email verification or session list.** Add these before inviting the public.
- **The API and workers share one set of credentials.** Splitting them would limit the damage if the API were compromised.
