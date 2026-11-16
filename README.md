# cpsc5800project

<!-- project-badges:start -->
[![CI](https://github.com/mpg05883/cpsc5800project/actions/workflows/ci.yml/badge.svg)](https://github.com/mpg05883/cpsc5800project/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/mpg05883/cpsc5800project/graph/badge.svg?token=prY1W76Ugy)](https://codecov.io/gh/mpg05883/cpsc5800project)
<!-- project-badges:end -->

Course project for CPSC 5800. This repo holds research code, experiments and notes for the class project. The data is the [GQA dataset](https://cs.stanford.edu/people/dorarad/gqa/download.html), which is not downloaded yet.

The project runs locally and on the `bouchet` cluster. Package management is done with
[uv](https://docs.astral.sh/uv/).


## Setup

Run all commands from the repo root.

```bash
./cli/utils/build_environment.sh    # install uv (if needed) and create .venv
uv sync                            # install dependencies and dev tools
```

The default dev group includes pytest, pytest-cov, ruff, and mutmut.
`uv sync` installs these tools without extra flags. mutmut installs on
Linux; use WSL for mutation testing on Windows.
Add development tools with `uv add --dev <package>` and commit `uv.lock`.

The environment builder installs these extensions for Claude Code and Codex,
the current user across projects: [find-skills][find-skills],
[Superpowers][superpowers], [Claude-Mem][claude-mem],
and [data-viz-plots][data-viz-plots].
This step requires Node.js 22.20 or later and Git. It installs Bun if
missing because Claude-Mem needs it. The plotting packages already belong
to the Python environment.

To install only these extensions, run the installer for the tool you use:

```bash
bash cli/utils/install_claude_extensions.sh
bash cli/utils/install_codex_extensions.sh
```

Verify the setup after installation:

1. Restart Claude Code. Run `/plugin` and confirm Superpowers and
   Claude-Mem appear under installed plugins.
2. Start a new Codex chat. Open `/hooks` and review the new Claude-Mem
   hook definitions. Codex requires you to trust new or
   changed hooks before they run; the installer does not bypass this.
3. In that new Codex chat, invoke `$find-skills` or `$data-viz-plots` to
   verify standalone skill discovery.

Claude-Mem's Codex installer registers its native plugin and capture hooks.
It retains an existing provider configuration and uses upstream defaults
on a fresh installation. It does not start its worker during installation.
Complete any provider or account setup on first use. A successful hook
test verifies the generated context; automatic
skill activation must be checked in a new session.

[find-skills]: https://github.com/vercel-labs/skills/tree/main/skills/find-skills
[superpowers]: https://github.com/obra/superpowers
[claude-mem]: https://github.com/thedotmack/claude-mem
[data-viz-plots]: https://github.com/Microck/ordinary-claude-skills/tree/main/skills_all/data-viz-plots

`uv sync` installs the local project package in editable mode, so changes under
`src/` take effect without reinstalling.

Create a `.env` file in the repo root for secrets and local settings (e.g. your W&B API key). It is gitignored and
loaded by `load_env_vars` in `cli/utils/utils.sh`.

## Usage

```bash
# Run an experiment locally (uv run handles the venv)
uv run python experiments/<experiment>/run.py

# SLURM only (skip if the project runs locally): submit as a job (dev run: tracking disabled)
sbatch --job-name=<name> cli/<experiment>/run.sh
# Real run: tracking online
sbatch --job-name=<name> cli/<experiment>/run.sh --real

# Interactive nodes (SLURM only)
./cli/utils/start_interactive_cpu_session.sh
./cli/utils/start_interactive_gpu_session.sh

# Lint, format, test
uv run ruff check .
uv run ruff format .
uv run pytest
```

Don't run heavy compute on login nodes. Always do a dev run before `--real`. The `data/` directory is gitignored and
read-only; `cli/utils/download_dataset.sh` populates it.
For long-running real jobs, use the validated launch checkout described
in [Git Workflow](docs/workflow.md#git-workflow).

Document each dataset and model you use in `docs/` (e.g. `docs/datasets.md`, `docs/models.md`): source, version or
checkpoint, how `data/` is populated, and for datasets the exact splits (sizes, how they were made, seeds) and any
preprocessing. Claude Code reads these when scaffolding experiments, so keep them current.

## Coverage

Codecov dashboard: https://app.codecov.io/gh/mpg05883/cpsc5800project.
Local coverage at setup: 73% (branch coverage, `src/` only). CI details,
the Git workflow and conventions are in [`docs/workflow.md`](docs/workflow.md).

## Project Structure

```text
src/cpsc5800project/           # Reusable library code
tests/             # pytest; mirrors src/
experiments/       # One date-prefixed folder per experiment, plus an index README
cli/               # bash/sbatch scripts: per experiment, plus utils/ (setup, data download, interactive nodes)
notebooks/         # Exploratory notebooks
data/              # Datasets (gitignored, read-only)
docs/              # Project guides: datasets (splits, preprocessing), models, hyperparameter_tuning.md
notes/             # Working notes: ideas/ experiment proposals, read/ paper summaries, writeups/ reports, other/, discussions/ (private)
```

## Experiments

Each experiment lives in `experiments/YYYY-MM-DD_<short-name>/` with a `README.md` (setup, results, observations), a
results notebook, and optionally a `run.py`. Its sbatch scripts go in `cli/<experiment>/`. Start a new folder for each
new experiment rather than rewriting old ones, and add a brief entry to `experiments/README.md`.

Copy [`experiments/2026-01-01_example/`](experiments/2026-01-01_example) and
[`cli/2026-01-01_example/`](cli/2026-01-01_example) as a starting point. They are examples only: delete them (and
their entries in `experiments/README.md`) once you have your own experiments.

## Experiment Tracking

Runs are tracked with Weights & Biases by default. `--real` turns it on (`online`); otherwise it is `disabled`. To
disable it manually:

```bash
export WANDB_MODE=disabled
```

For hyperparameter tuning, see [`docs/hyperparameter_tuning.md`](docs/hyperparameter_tuning.md).

## For AI Agents

Project instructions for Claude Code live in [`AGENTS.md`](AGENTS.md) (imported by `CLAUDE.md`).
