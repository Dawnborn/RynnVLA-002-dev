"""
Visualize HDF5 episode data using Rerun.

Usage:
    python visualize_hdf5.py --hdf5_path /path/to/episode_000000.hdf5
    python visualize_hdf5.py --hdf5_dir /path/to/hdf5_dir            # visualize all episodes
    python visualize_hdf5.py --hdf5_dir /path/to/hdf5_dir --max_episodes 3
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import rerun as rr


STATE_NAMES = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "gripper"]
ACTION_NAMES = ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "gripper"]


def log_episode(hdf5_path: str, time_offset: float = 0.0):
    with h5py.File(hdf5_path, "r") as f:
        front_images = f["obs/front_image"][:]
        wrist_images = f["obs/wrist_image"][:]
        states = f["obs/state"][:]
        actions = f["action"][:]
        timestamps = f["timestamp"][:]
        task = f.attrs["language_instruction"]
        n_frames = len(timestamps)

    ep_name = Path(hdf5_path).stem
    state_dim = states.shape[1]
    action_dim = actions.shape[1]
    s_names = STATE_NAMES[:state_dim] if state_dim <= len(STATE_NAMES) else [f"s{i}" for i in range(state_dim)]
    a_names = ACTION_NAMES[:action_dim] if action_dim <= len(ACTION_NAMES) else [f"a{i}" for i in range(action_dim)]

    rr.log(f"episode/{ep_name}", rr.TextDocument(f"**{ep_name}**\n\nTask: {task}\nFrames: {n_frames}"), static=True)

    for i in range(n_frames):
        t = float(timestamps[i]) + time_offset
        rr.set_time("timestamp", duration=t)
        rr.set_time("frame", sequence=i)

        rr.log("camera/front", rr.Image(front_images[i]))
        rr.log("camera/wrist", rr.Image(wrist_images[i]))

        for j, name in enumerate(s_names):
            rr.log(f"state/{name}", rr.Scalars(float(states[i, j])))

        for j, name in enumerate(a_names):
            rr.log(f"action/{name}", rr.Scalars(float(actions[i, j])))

        if state_dim == action_dim:
            delta = actions[i] - states[i]
            for j, name in enumerate(s_names):
                rr.log(f"delta/{name}", rr.Scalars(float(delta[j])))


def main():
    parser = argparse.ArgumentParser(description="Visualize HDF5 episode data with Rerun.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--hdf5_path", type=str, help="Path to a single HDF5 episode file.")
    group.add_argument("--hdf5_dir", type=str, help="Directory containing HDF5 episode files.")
    parser.add_argument("--max_episodes", type=int, default=None, help="Max episodes to visualize from dir.")
    parser.add_argument("--spawn", action="store_true", default=True, help="Spawn Rerun viewer (default).")
    parser.add_argument("--connect", action="store_true", help="Connect to an existing Rerun viewer.")
    parser.add_argument("--save", type=str, default=None, help="Save to .rrd file instead of viewing.")
    args = parser.parse_args()

    rr.init("hdf5_visualizer", spawn=False)

    if args.save:
        rr.save(args.save)
    elif args.connect:
        rr.connect()
    else:
        rr.spawn()

    if args.hdf5_path:
        files = [Path(args.hdf5_path)]
    else:
        files = sorted(Path(args.hdf5_dir).glob("episode_*.hdf5"))
        if args.max_episodes:
            files = files[: args.max_episodes]

    print(f"Visualizing {len(files)} episode(s)...")

    time_offset = 0.0
    for fp in files:
        print(f"  Loading {fp.name}...")
        with h5py.File(fp, "r") as f:
            duration = float(f["timestamp"][-1]) - float(f["timestamp"][0])
        log_episode(str(fp), time_offset=time_offset)
        time_offset += duration + 1.0  # 1s gap between episodes

    print("Done. Rerun viewer should be open.")


if __name__ == "__main__":
    main()
