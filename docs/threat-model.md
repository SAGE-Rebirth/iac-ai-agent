# Threat model

Reviewed against the code on 8 December 2026 using STRIDE.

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

## Existing defences
| Threat | Defence |
|---|---|
| Spoofing | Argon2 passwords, random session tokens stored only as hashes, HttpOnly SameSite cookies, origin and header checks on writes |
| Tampering | Typed model output, an allowlist for file paths, lease-fenced writes |
| Information disclosure | Workspace check on every query, encrypted GitHub tokens, redaction before model calls, AWS collectors that copy named fields only |
| Denial of service | Quotas, token budgets, size and time limits on repos, resource limits on validators |
| Elevation of privilege | Containers with no capabilities and read-only disks; a validator with no secrets, database or internet; read-only AWS roles with server-generated external IDs |

## Accepted for now
- **Validators can't judge intent.** Valid code can still be wrong, for example a startup script that downloads something unwanted. Review the code before applying it.
- **Requests and source summaries go to Google** in live mode. Redaction catches known secret formats, not every possible secret.
- **No password reset, email verification or session list.** Add these before inviting the public.
- **The API and workers share one set of credentials.** Splitting them would limit the damage if the API were compromised.
