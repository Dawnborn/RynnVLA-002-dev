"""
Convert LeRobot v3.0 dataset(s) to HDF5 format for RynnVLA-002 training.

Reads parquet data files and decodes video frames via ffmpeg directly,
so the lerobot Python package is NOT required.

Supports:
  - A single LeRobot dataset directory, or
  - A parent directory containing multiple LeRobot sub-dataset directories.
  Auto-detected by the presence of meta/info.json.

Usage:
    python lerobot_to_hdf5.py \
        --lerobot_input_dir /path/to/dataset_or_parent \
        --hdf5_output_dir /path/to/output \
        --front_cam observation.images.wrist1 \
        --wrist_cam observation.images.wrist2
"""

import os
import json
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm


def decode_video_frames(video_path: str, width: int, height: int) -> np.ndarray:
    """Decode all frames from a video file using ffmpeg. Returns (N, H, W, 3) uint8 array."""
    proc = subprocess.run(
        ['ffmpeg', '-i', video_path, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-v', 'quiet', '-'],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {video_path}: {proc.stderr.decode()}")
    raw = proc.stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    return frames


def save_episode_to_hdf5(
    output_dir: str,
    episode_index: int,
    data: Dict[str, List[np.ndarray]],
    metadata: Dict[str, Any],
):
    if not data["actions"]:
        print(f"  Skipping empty episode {episode_index}")
        return

    hdf5_path = os.path.join(output_dir, f"episode_{episode_index:06d}.hdf5")
    with h5py.File(hdf5_path, 'w') as f:
        obs_group = f.create_group("obs")
        obs_group.create_dataset("front_image", data=np.stack(data["front_images"]), dtype='uint8')
        obs_group.create_dataset("wrist_image", data=np.stack(data["wrist_images"]), dtype='uint8')
        obs_group.create_dataset("state", data=np.stack(data["states"]), dtype='float32')

        f.create_dataset("action", data=np.stack(data["actions"]), dtype='float32')
        f.create_dataset("timestamp", data=np.array(data["timestamps"], dtype='float32'))

        f.attrs["task_index"] = metadata["task_index"]
        f.attrs["language_instruction"] = metadata["language_instruction"]


def load_dataset_metadata(ds_root: Path) -> dict:
    with open(ds_root / "meta" / "info.json") as f:
        return json.load(f)


def load_task_names(ds_root: Path) -> Dict[int, str]:
    """Returns {task_index: task_name}."""
    tasks_df = pd.read_parquet(ds_root / "meta" / "tasks.parquet")
    return {row["task_index"]: task_name for task_name, row in tasks_df.iterrows()}


def find_data_files(ds_root: Path, data_path_template: str) -> List[Path]:
    """Find all parquet data files sorted by chunk and file index."""
    data_dir = ds_root / "data"
    files = sorted(data_dir.rglob("*.parquet"))
    return files


def find_video_file(ds_root: Path, cam_key: str, chunk_idx: int, file_idx: int) -> Path:
    return ds_root / "videos" / cam_key / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4"


def process_single_dataset(
    ds_root: Path,
    hdf5_output_dir: str,
    front_cam_key: str,
    wrist_cam_key: str,
    global_episode_offset: int,
) -> int:
    """Process one LeRobot dataset and return number of episodes saved."""
    info = load_dataset_metadata(ds_root)
    task_names = load_task_names(ds_root)

    features = info["features"]
    front_info = features[front_cam_key]["info"]
    wrist_info = features[wrist_cam_key]["info"]
    front_w, front_h = front_info["video.width"], front_info["video.height"]
    wrist_w, wrist_h = wrist_info["video.width"], wrist_info["video.height"]

    data_files = find_data_files(ds_root, info.get("data_path", ""))
    if not data_files:
        print(f"  No data files found in {ds_root}")
        return 0

    all_dfs = [pd.read_parquet(f) for f in data_files]
    df = pd.concat(all_dfs, ignore_index=True).sort_values("index").reset_index(drop=True)
    total_frames = len(df)

    # Decode all video frames for both cameras (one video per chunk-file pair)
    # For simplicity, decode per chunk-file and concatenate
    front_frames_all = []
    wrist_frames_all = []
    for data_file in data_files:
        chunk_idx = int(data_file.parent.name.split("-")[1])
        file_idx = int(data_file.stem.split("-")[1])

        front_video = find_video_file(ds_root, front_cam_key, chunk_idx, file_idx)
        wrist_video = find_video_file(ds_root, wrist_cam_key, chunk_idx, file_idx)

        front_frames_all.append(decode_video_frames(str(front_video), front_w, front_h))
        wrist_frames_all.append(decode_video_frames(str(wrist_video), wrist_w, wrist_h))

    front_frames = np.concatenate(front_frames_all, axis=0)
    wrist_frames = np.concatenate(wrist_frames_all, axis=0)

    # Video frame count can differ from parquet rows by 1-2 due to codec encoding;
    # truncate to the shortest length.
    min_len = min(len(front_frames), len(wrist_frames), total_frames)
    if min_len < total_frames:
        print(f"  Note: truncating from {total_frames} to {min_len} frames "
              f"(front_video={len(front_frames)}, wrist_video={len(wrist_frames)})")
        front_frames = front_frames[:min_len]
        wrist_frames = wrist_frames[:min_len]
        df = df.iloc[:min_len].reset_index(drop=True)

    episodes_saved = 0
    for ep_idx in sorted(df["episode_index"].unique()):
        ep_mask = df["episode_index"] == ep_idx
        ep_df = df[ep_mask]
        ep_global_indices = ep_df.index.tolist()

        task_idx = ep_df["task_index"].iloc[0]
        task_name = task_names.get(task_idx, f"task_{task_idx}")

        ep_data = {
            "front_images": [front_frames[i] for i in ep_global_indices],
            "wrist_images": [wrist_frames[i] for i in ep_global_indices],
            "states": [np.array(ep_df["observation.state"].iloc[j], dtype=np.float32)
                       for j in range(len(ep_df))],
            "actions": [np.array(ep_df["action"].iloc[j], dtype=np.float32)
                        for j in range(len(ep_df))],
            "timestamps": [float(ep_df["timestamp"].iloc[j])
                           for j in range(len(ep_df))],
        }

        metadata = {
            "task_index": int(task_idx),
            "language_instruction": task_name,
        }

        save_episode_to_hdf5(
            hdf5_output_dir,
            global_episode_offset + episodes_saved,
            ep_data,
            metadata,
        )
        episodes_saved += 1

    return episodes_saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Convert LeRobot v3.0 dataset(s) to HDF5 format for RynnVLA-002."
    )
    parser.add_argument("--lerobot_input_dir", type=str, required=True,
                        help="Single dataset dir, or parent dir containing multiple sub-datasets.")
    parser.add_argument("--hdf5_output_dir", type=str, required=True)
    parser.add_argument("--front_cam", type=str, default="observation.images.front",
                        help="LeRobot key for the front/third-person camera.")
    parser.add_argument("--wrist_cam", type=str, default="observation.images.wrist",
                        help="LeRobot key for the wrist camera.")
    args = parser.parse_args()

    os.makedirs(args.hdf5_output_dir, exist_ok=True)

    input_dir = Path(args.lerobot_input_dir)

    if (input_dir / "meta" / "info.json").exists():
        dataset_dirs = [input_dir]
    else:
        dataset_dirs = sorted([
            d for d in input_dir.iterdir()
            if d.is_dir() and (d / "meta" / "info.json").exists()
        ])

    if not dataset_dirs:
        print(f"Error: No LeRobot datasets found in {input_dir}")
        exit(1)

    print(f"Found {len(dataset_dirs)} dataset(s) to process.")
    print(f"Camera mapping: front={args.front_cam}, wrist={args.wrist_cam}")

    global_episode_offset = 0
    for i, ds_dir in enumerate(tqdm(dataset_dirs, desc="Datasets")):
        print(f"\n[{i+1}/{len(dataset_dirs)}] {ds_dir.name}")
        n_episodes = process_single_dataset(
            ds_root=ds_dir,
            hdf5_output_dir=args.hdf5_output_dir,
            front_cam_key=args.front_cam,
            wrist_cam_key=args.wrist_cam,
            global_episode_offset=global_episode_offset,
        )
        global_episode_offset += n_episodes
        print(f"  -> {n_episodes} episodes saved (total: {global_episode_offset})")

    print(f"\nDone! Total episodes: {global_episode_offset}")
