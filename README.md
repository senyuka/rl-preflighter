# RL Preflighter

A pet project for recording and replaying reinforcement learning training runs.

The idea is to inspect the data behind a training update, replay it from a saved
state, and eventually branch a run to try a change.

Only the project skeleton is here for now.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Structure

```text
src/rl_preflighter/  implementation
tests/              tests
pyproject.toml      dependencies and tool settings
uv.lock             pinned dependencies
```

## Next

- Add a small environment and a training loop.
- Record the inputs used by each update.
- Save checkpoints and verify replay.
- Try faults and compare a repaired run.
