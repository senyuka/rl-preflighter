"""Inspect recorded game frames, action probabilities, and training metrics."""

import sqlite3
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from rl_preflighter.viewer import (
    action_names,
    find_runs,
    metric_series,
    probabilities,
    read_rollout,
    read_run,
    render_frame,
)


def reset_playback():
    st.session_state.update(playing=False, frame=0, last_tick=time.monotonic())


@st.cache_data(show_spinner=False, max_entries=8)
def load_frames(path, update):
    return read_rollout(path, update)


def show_frame(path, config, rows, update, frame, after):
    st.subheader(path.name)
    row = next((row for row in rows if row["id"] == update), None)
    if row is None:
        st.info(f"Update {update} is not recorded in this run.")
        return
    data = load_frames(str(path), update)
    if frame >= len(data["actions"]):
        st.info("This rollout has no matching step.")
        return
    game = config["env"]
    observation = data["next_obs" if after else "obs"][frame]
    st.image(render_frame(observation, game), width="content")
    if game == "keydoor":
        st.caption("Blue agent · yellow key · green door")
    else:
        st.caption("White paddle · gold ball · red bricks · blue trail")
    names = action_names(game)
    action = names[int(data["actions"][frame])]
    end = (
        "terminated"
        if data["terminated"][frame]
        else "time limit"
        if data["truncated"][frame]
        else "continues"
    )
    st.write(f"Action: **{action}** · Reward: **{data['rewards'][frame]:g}** · Episode: **{end}**")
    st.caption(f"Collecting policy version: {row['policy_version']}")
    st.bar_chart(
        pd.Series(probabilities(data["logits"][frame]), index=names, name="probability"),
        horizontal=True,
        height=160,
    )


def main():
    st.set_page_config(page_title="RL Preflighter", layout="wide")
    st.title("RL Preflighter")
    st.session_state.setdefault("playing", False)
    st.session_state.setdefault("frame", 0)
    st.session_state.setdefault("last_tick", time.monotonic())
    with st.sidebar:
        directory = st.text_input(
            "Runs directory", value=st.query_params.get("root", "runs"), on_change=reset_playback
        )
        if st.button("Refresh"):
            load_frames.clear()
            reset_playback()
        paths = find_runs(directory)
        if not paths:
            st.info("No recorded runs found.")
            st.stop()
        requested = st.query_params.get("run")
        default = next((i for i, p in enumerate(paths) if p.name == requested), 0)
        path = st.selectbox(
            "Run",
            paths,
            index=default,
            format_func=lambda p: p.name,
            key="run",
            on_change=reset_playback,
        )
        config, rows = read_run(path)
        if not rows:
            st.info("This run has no recorded updates yet.")
            st.stop()
        compatible = []
        for candidate in paths:
            if candidate != path:
                try:
                    other_config, _ = read_run(candidate)
                    if other_config["env"] == config["env"]:
                        compatible.append(candidate)
                except (OSError, ValueError, sqlite3.Error):
                    continue
        comparison = st.selectbox(
            "Compare",
            [None, *compatible],
            format_func=lambda p: p.name if p else "None",
            key="compare",
            on_change=reset_playback,
        )
        updates = [row["id"] for row in rows]
        update = st.selectbox(
            "Update", updates, index=len(updates) - 1, key="update", on_change=reset_playback
        )
        after = st.toggle("Show after action", on_change=reset_playback)
    other_config, other_rows = read_run(comparison) if comparison else (None, None)
    if config.get("parent"):
        parent = config["parent"]
        st.caption(f"Branch of {Path(parent['run']).name} at update {parent['checkpoint']}")
    count = len(load_frames(str(path), update)["actions"])

    @st.fragment(run_every=0.15 if st.session_state.playing else None)
    def player():
        if st.session_state.playing and time.monotonic() - st.session_state.last_tick >= 0.15:
            if st.session_state.frame >= count - 1:
                st.session_state.playing = False
                st.rerun()
            st.session_state.frame += 1
            st.session_state.last_tick = time.monotonic()
        if st.button("Pause" if st.session_state.playing else "Play", key="play"):
            st.session_state.playing = not st.session_state.playing
            if st.session_state.playing and st.session_state.frame >= count - 1:
                st.session_state.frame = 0
            st.session_state.last_tick = time.monotonic()
            st.rerun()
        if count > 1:
            st.slider("Step", 0, count - 1, key="frame", disabled=st.session_state.playing)
        else:
            st.caption("Step 0")
        frame = st.session_state.frame
        st.caption(f"Update {update}, step {frame} · {'After' if after else 'Before'} action")
        columns = st.columns(2) if comparison else [st.container()]
        with columns[0]:
            show_frame(path, config, rows, update, frame, after)
        if comparison:
            with columns[1]:
                show_frame(comparison, other_config, other_rows, update, frame, after)

    player()
    labels = {
        "mean_return": "Evaluation return",
        "episode_return": "Collected episode return",
        "entropy": "Policy entropy",
        "grad_norm": "Gradient norm",
        "loss": "Loss",
        "value_loss": "Value loss",
    }
    metric = st.selectbox("Metric", list(labels), format_func=labels.get)
    series = [metric_series(rows, metric, path.name)]
    if comparison:
        series.append(metric_series(other_rows, metric, comparison.name))
    chart = pd.concat(series, axis=1).sort_index()
    if chart.empty:
        st.info("No values recorded for this metric.")
    else:
        st.line_chart(chart)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        st.error(str(error))
