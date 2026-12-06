import platform

import numpy as np
import torch

from .algorithm import Agent, Learner
from .storage import Store


def replay(path, start=0, end=None):
    """Reapply recorded experience and compare model, optimizer, and Torch RNG state."""
    if start < 0 or (end is not None and end <= start):
        raise ValueError("Replay end must be after its nonnegative starting checkpoint")
    with Store(path) as store:
        config = store.config()
        current = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        }
        if config["runtime"] != current:
            raise ValueError("Replay requires the same Python, NumPy, and PyTorch versions")
        rows = store.updates()
        if not rows or start >= rows[-1]["id"]:
            raise ValueError("No recorded updates after the starting checkpoint")
        if end is None:
            end = rows[-1]["id"]
        rows = [row for row in rows if start < row["id"] <= end]
        if [row["id"] for row in rows] != list(range(start + 1, end + 1)):
            raise ValueError("Replay range contains missing updates")
        state = store.load_checkpoint(start)
        torch.set_num_threads(config["threads"])
        torch.use_deterministic_algorithms(True)
        agent = Agent(
            state["model"]["body.0.weight"].shape[1],
            state["model"]["policy.weight"].shape[0],
            config["hidden"],
        )
        learner = Learner(
            agent,
            **{
                name: config[name]
                for name in (
                    "learning_rate",
                    "gamma",
                    "value_cost",
                    "entropy_cost",
                    "max_grad_norm",
                )
            },
        )
        learner.load(state)
        if start:
            initial = next(row for row in store.updates() if row["id"] == start)
            if learner.state_hash() != initial["metrics"].get("state_hash"):
                raise ValueError("Starting checkpoint does not match its recorded update")
        for checked, row in enumerate(rows, start=1):
            expected = row["metrics"].get("state_hash")
            if expected is None:
                raise ValueError("Run has no learner state hashes; record a new run")
            metrics = learner.update(store.load_rollout(row["id"]))
            if metrics["state_hash"] != expected:
                return {
                    "ok": False,
                    "checked": checked,
                    "first_mismatch": row["id"],
                    "expected_hash": expected,
                    "actual_hash": metrics["state_hash"],
                }
        return {
            "ok": True,
            "checked": len(rows),
            "from_checkpoint": start,
            "through_update": end,
            "state_hash": learner.state_hash(),
        }
