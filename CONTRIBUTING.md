# Contributing Guidelines

Welcome to the **OOTY HACKS** repository. Follow these guidelines so our 3-person team can move fast without breaking `main` or losing work to merge conflicts.

## Team Collaboration Guidelines

- Communicate early before editing shared files (`README.md`, `CONTRIBUTING.md`, `.gitignore`, `docs/api-contract.md`, `docs/solution-architecture.md`).
- Keep changes focused, small, and easy to review.
- Never commit secrets, API keys, `.env` files, or local build artifacts.
- Agree on contract updates in [docs/api-contract.md](docs/api-contract.md) before integrating frontend and backend features.
- Keep pull requests small and integrate frequently during the hackathon rather than leaving one large merge for the final hour.

## Git Branching Strategy

| Branch | Purpose | Rules |
| --- | --- | --- |
| `main` | Stable, integrated, demo-ready code | Do not push directly; merge only via Pull Request after verification. |
| `frontend` | Active frontend development | Changes should stay primarily within `frontend/` (plus agreed docs/assets). |
| `backend` | Active backend development | Changes should stay primarily within `backend/` (plus agreed docs/assets). |

- Sync your branch with `main` regularly so divergence stays small.
- If a change affects both areas or shared docs, coordinate in team chat first.

## Commit Conventions

Use clear, concise commit messages in the format:

```text
<type>(<scope>): <short imperative summary>
```

Common types:
- `feat`: New feature or capability
- `fix`: Bug fix
- `docs`: Documentation changes only
- `style`: Formatting or visual changes without logic changes
- `refactor`: Code restructuring without behavior changes
- `chore`: Repository setup, config, or maintenance

Common scopes: `frontend`, `backend`, `docs`, `assets`, `repo`.

Examples:
- `docs(repo): add initial project documentation structure`
- `feat(frontend): add landing screen layout`
- `feat(backend): define health check endpoint`
- `docs(repo): update api contract error format`

## Pull Request Workflow

1. Pull the latest changes on your working branch and confirm `main` updates are incorporated.
2. Push your working branch (`frontend` or `backend`) to GitHub.
3. Open a Pull Request targeting `main`.
4. Include a short PR description covering:
   - What changed
   - How it was tested/verified
   - Any changes to `docs/api-contract.md` or environment variables
5. Request at least one teammate review before merging.
6. Confirm the integration works on `main` immediately after merging, then announce the update to the team.

## Rules to Prevent Merge Conflicts

- **Strict folder ownership:** Frontend work stays in `frontend/`; backend work stays in `backend/`.
- **Single source of truth for shared docs:** Assign one owner at a time when editing `docs/` files, `README.md`, or `.gitignore`.
- **Pull before you start:** Fetch and pull the latest changes before starting a new block of work.
- **Avoid unnecessary reformatting:** Do not run mass auto-formatters across files you did not intentionally change.
- **Small, frequent merges:** Merge completed milestones into `main` regularly instead of waiting until the end of the 24 hours.
- **Communicate immediately on conflicts:** Resolve conflicts together with the author of the conflicting change rather than overwriting their work.
