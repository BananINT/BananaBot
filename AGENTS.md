# Configuration

- Use BananaBot's existing persisted configuration in `data/config.json` for settings. Reuse `persisted_state.py` and `runtime_settings.py`, and expose user-editable settings through the existing admin panel.
- Do not introduce environment-variable configuration or instruct the user to set environment variables. Existing environment-based settings are legacy, not a pattern to extend.
- Define sensible defaults in code. Clearing a new setting must restore its code default, without reading an environment variable.
- Avoid additional service-level limits that conflict with BananaBot's configured limits.

# Git

- Don't open pull requests. Commit to a branch, then merge it into `main` and push once the user agrees.
