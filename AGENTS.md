# Agent guide

**To run fine-tuning experiments on NexCloud** (no other context needed): read
[skills/nextron-cloud/SKILL.md](skills/nextron-cloud/SKILL.md) first, then the reference it points to for each step.
It covers setup and the API key, the rules (ask the owner before anything that costs money), data, training,
monitoring, checkpoints and evaluation. Install with uv: `uv venv && uv pip install nextron-cloud` (or `uv add
nextron-cloud` in a uv project; `uv sync` in a clone of this repository), then run commands as `uv run nextron-cloud ...`.

**Working on this repository:**

- Layout: `src/nextron_cloud/`: `_client.py` (HTTP, retries, errors, `me`/`models`/`layouts`), `datasets.py`,
  `jobs.py`, `rl.py` (Serverless RL: `client.rl`), `live.py` (an RL run's `sample` / `train` calls), `data.py` (sample format, local check, `prepare_file`), `experiments.py` (sweep, report), `types.py`
  (response models; unknown fields are kept), `cli.py` (`nextron-cloud`). `examples/`: scripts outside the package.
- Checks: `uv run pytest`, `uv run mypy`. With a key, `uv run python -m nextron_cloud.verify` runs reads, an estimate,
  and one small upload/check/delete without starting a job. `scripts/verify_live.py` remains a wrapper.
- `data.py` must accept and reject exactly what the server's format check does. Change both together.
- The API is the contract: read only fields the server returns. Model lists, limits and prices come from the API at
  run time, never from constants here.
- A change to the API surface updates `skills/nextron-cloud/references/api.md` in the same commit.
- This repository is published. Write every commit, comment and doc for outside readers: no internal hosts, clusters,
  people or incidents.

## Release notes

- When `changelog.d/` is present, follow the fragment workflow in `changelog.d/README.md`.
  Every PR needs a note or a reason for an internal exemption. Only release PRs edit `CHANGELOG.md`.
- For every release, including patches, check the diff since the previous tag against the generated notes.
  Lead with user impact. Include examples or guide links and explain changes to defaults, compatibility,
  billing and availability. Verify all claims and links. Keep previously published notes intact.
