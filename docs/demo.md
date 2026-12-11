# Three-minute demo

Run `make up` first and create an account. It works without an API key.

1. **The problem (20s).** "Models write infrastructure code that looks right. This one has to prove it." Start the sample project.
2. **Questions (20s).** It asks only what changes the design, and says why. Answer both.
3. **Plan (40s).** Select *Orders database* and show its links. Point out the assumptions, and that no code exists until you approve. Approve.
4. **Kill a worker (30s).** While it's writing code, run `docker compose kill worker && docker compose up -d worker`. The run resumes within about a minute, without redoing finished files.
5. **The mark-up (40s).** When it finishes, switch to revision 0. Red clouds show what real validators rejected. Open the unencrypted database in the code.
6. **The repair (20s).** Switch to revision 1 to see the one-line fix, then **Checks**: 13 of 13.
7. **Close (10s).** Download the code.

## Questions to expect
- **Why CrewAI Flows, not a manager agent?** Control flow should be predictable and resumable. See `docs/architecture.md`.
- **How do you know the output is good?** Validators prove it's valid. `evals/` checks that it answers the request.
- **What if the model cheats?** It could, and the threat model explains how that was found and closed.
- **What's scripted?** In demo mode, the agents' replies. The Flow, validators, repairs and recovery are real.
