# Before changing code

- Read [README.md](README.md) for what the project is and how it runs, and the guide it links under **Contributing**, `docs/CONTRIBUTING.md`, for how the code is laid out and the rules it follows.
- Start from the contracts in `src/bananabot/interfaces/`. Open an implementation only when the task is about it.

# Configuration

- Use BananaBot's existing persisted configuration in `data/config.json` for settings. Reuse `persisted_state.py` and `runtime_settings.py`, and expose user-editable settings through the existing admin panel.
- Do not introduce environment-variable configuration or instruct the user to set environment variables. Existing environment-based settings are legacy, not a pattern to extend.
- Define sensible defaults in code. Clearing a new setting must restore its code default, without reading an environment variable.
- Avoid additional service-level limits that conflict with BananaBot's configured limits.

# Git

- Commit straight to `main` and push, without asking first. No branches, no pull requests.
- The server deploys every push to `main` within minutes, so run the tests before pushing.

# Harness

- Read `docs/PHILOSOPHY.md` before changing tools, prompts, tool results or limits. The harness provides access, boundaries and accurate information; the model makes the decisions.
