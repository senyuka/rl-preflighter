from pathlib import Path

import numpy as np
import pandas as pd

from .storage import Store


def find_runs(root):
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        return []
    candidates = [root, *sorted(p for p in root.iterdir() if p.is_dir())]
    return [
        p for p in candidates if (p / "config.json").is_file() and (p / "events.sqlite").is_file()
    ]


def read_run(path):
    with Store(path) as store:
        return store.config(), store.updates()


def read_rollout(path, update):
    with Store(path) as store:
        return store.load_rollout(update)["data"]


def action_names(game):
    return ["left", "right"] if game == "keydoor" else ["stay", "left", "right"]


def probabilities(logits):
    scores = logits.astype(np.float64)
    scores = np.exp(scores - scores.max())
    return scores / scores.sum()


def metric_series(rows, name, label):
    values = {}
    for row in rows:
        value = row["metrics"].get(name)
        if name == "episode_return" and row["returns"]:
            value = float(np.mean(row["returns"]))
        if isinstance(value, (int, float)) and np.isfinite(value):
            values[row["id"]] = value
    return pd.Series(values, name=label, dtype=float).rename_axis("update")


def render_frame(observation, game):
    if game == "breakout":
        grid = observation.reshape(10, 10, 4).astype(bool)
        image = np.full((10, 10, 3), (18, 22, 29), dtype=np.uint8)
        for channel, color in [
            (3, (220, 92, 63)),
            (2, (79, 133, 188)),
            (0, (230, 234, 239)),
            (1, (255, 202, 76)),
        ]:
            image[grid[:, :, channel]] = color
        return image.repeat(32, axis=0).repeat(32, axis=1)
    if game == "keydoor":
        image = np.full((64, 7 * 48, 3), (240, 242, 245), dtype=np.uint8)
        for column in range(7):
            image[8:56, column * 48 : column * 48 + 1] = (180, 185, 192)
        image[14:50, 6 * 48 + 12 : 6 * 48 + 36] = (55, 142, 91)
        if not observation[7]:
            image[24:40, 16:32] = (226, 169, 30)
        position = int(np.argmax(observation[:7]))
        y, x = np.ogrid[:64, : 7 * 48]
        image[(y - 32) ** 2 + (x - (position * 48 + 24)) ** 2 <= 11**2] = (41, 106, 175)
        return image
    raise ValueError(f"Unsupported game: {game}")
