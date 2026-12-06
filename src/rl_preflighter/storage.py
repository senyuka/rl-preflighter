import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import torch


class Store:
    def __init__(self, path, create=False, config=None):
        self.path = Path(path).resolve()
        self.read_only = not create
        if create:
            settings = json.dumps(config, indent=2, allow_nan=False)
            self.path.mkdir(parents=True, exist_ok=False)
            (self.path / "rollouts").mkdir()
            (self.path / "checkpoints").mkdir()
            (self.path / "config.json").write_text(settings)
            self.db = sqlite3.connect(self.path / "events.sqlite")
            self.db.execute("""
                CREATE TABLE updates (
                    id INTEGER PRIMARY KEY,
                    policy_version INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    metrics TEXT NOT NULL,
                    returns TEXT NOT NULL
                )
            """)
            self.db.execute("""
                CREATE TABLE checkpoints (
                    id INTEGER PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT NOT NULL
                )
            """)
            self.db.commit()
        else:
            database = self.path / "events.sqlite"
            if not database.is_file():
                raise FileNotFoundError(f"Not a recorded run: {self.path}")
            self.db = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def config(self):
        return json.loads((self.path / "config.json").read_text())

    def record_update(self, update, rollout, metrics, policy_version):
        if self.read_only:
            raise PermissionError("Run was opened for reading")
        metrics_json = json.dumps(metrics, allow_nan=False)
        returns_json = json.dumps(rollout["returns"], allow_nan=False)
        if self.db.execute("SELECT 1 FROM updates WHERE id=?", (update,)).fetchone():
            raise ValueError(f"Update {update} is already recorded")
        relative = f"rollouts/{update:08d}.npz"
        with (self.path / relative).open("xb") as payload:
            np.savez_compressed(payload, **rollout["data"])
        with self.db:
            self.db.execute(
                "INSERT INTO updates VALUES (?, ?, ?, ?, ?)",
                (update, policy_version, relative, metrics_json, returns_json),
            )

    def updates(self):
        return [
            {
                "id": row["id"],
                "policy_version": row["policy_version"],
                "metrics": json.loads(row["metrics"]),
                "returns": json.loads(row["returns"]),
            }
            for row in self.db.execute("SELECT * FROM updates ORDER BY id")
        ]

    def load_rollout(self, update):
        row = self.db.execute("SELECT * FROM updates WHERE id=?", (update,)).fetchone()
        if row is None:
            raise ValueError(f"No recorded update {update}")
        with np.load(self.path / row["path"], allow_pickle=False) as arrays:
            data = {name: arrays[name].copy() for name in arrays.files}
        return {"data": data, "returns": json.loads(row["returns"])}

    def checkpoint(self, update, state):
        if self.read_only:
            raise PermissionError("Run was opened for reading")
        relative = f"checkpoints/{update:08d}.pt"
        path = self.path / relative
        with path.open("xb") as payload:
            torch.save(state, payload)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.db:
            self.db.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?)", (update, relative, checksum)
            )

    def load_checkpoint(self, update):
        if not self.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        ).fetchone():
            raise ValueError("This run has no checkpoints; record a new run")
        row = self.db.execute("SELECT * FROM checkpoints WHERE id=?", (update,)).fetchone()
        if row is None:
            raise ValueError(f"No checkpoint at update {update}")
        path = self.path / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Checkpoint {update} checksum mismatch")
        return torch.load(path, map_location="cpu", weights_only=True)
