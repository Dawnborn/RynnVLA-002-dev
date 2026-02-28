# LeRobot v3.0 到 HDF5 转换指南

## 背景

RynnVLA-002 训练使用 HDF5 格式数据。如果你的数据是用 LeRobot 采集的（v3.0 格式），需要先转换为 HDF5。

转换脚本位于 `rynnvla-002/data_lerobot/lerobot_to_hdf5.py`，**不依赖 lerobot Python 包**，直接读取 parquet 文件和通过 ffmpeg 解码视频。

## 依赖

- Python 3.10+
- `numpy`, `pandas`, `h5py`, `tqdm`（venv 中已安装）
- `ffmpeg`（系统级，用于解码 av1/h264 等视频编解码器）

## LeRobot v3.0 数据集结构

脚本支持两种输入：

**单个数据集目录：**
```
dataset_dir/
├── meta/
│   ├── info.json          # 元数据：相机信息、特征维度等
│   ├── tasks.parquet      # 任务名称 → task_index 映射
│   └── episodes/
├── data/
│   └── chunk-000/
│       └── file-000.parquet   # state, action, timestamps 等表格数据
└── videos/
    ├── observation.images.wrist1/
    │   └── chunk-000/
    │       └── file-000.mp4
    └── observation.images.wrist2/
        └── chunk-000/
            └── file-000.mp4
```

**多个子数据集的父目录：**
```
parent_dir/
├── sub_dataset_001/
│   ├── meta/info.json
│   ├── data/...
│   └── videos/...
├── sub_dataset_002/
│   ├── meta/info.json
│   ├── data/...
│   └── videos/...
└── ...
```

脚本通过检测 `meta/info.json` 是否存在来自动判断输入类型。

## 输出 HDF5 结构

每个 episode 生成一个 HDF5 文件 `episode_XXXXXX.hdf5`：

```
episode_000000.hdf5
├── obs/
│   ├── front_image    (N, H, W, 3)  uint8   # 前方/第三人称相机
│   ├── wrist_image    (N, H, W, 3)  uint8   # 腕部相机
│   └── state          (N, D_state)   float32 # 机器人状态
├── action             (N, D_action)  float32 # 动作
├── timestamp          (N,)           float32 # 时间戳
└── attrs:
    ├── task_index              int
    └── language_instruction    str
```

跨多个子数据集时，episode 编号自动保持连续递增。

## 使用方法

### 基本命令

```bash
cd rynnvla-002/data_lerobot

python lerobot_to_hdf5.py \
    --lerobot_input_dir <输入路径> \
    --hdf5_output_dir <输出路径> \
    --front_cam <前方相机key> \
    --wrist_cam <腕部相机key>
```

### 参数说明

| 参数 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `--lerobot_input_dir` | 是 | - | 单个数据集目录，或包含多个子数据集的父目录 |
| `--hdf5_output_dir` | 是 | - | HDF5 文件输出目录 |
| `--front_cam` | 否 | `observation.images.front` | LeRobot 中前方相机的 key |
| `--wrist_cam` | 否 | `observation.images.wrist` | LeRobot 中腕部相机的 key |

### 实际示例（BMW 数据集）

我们的数据集有两个腕部鱼眼相机 `wrist1` 和 `wrist2`，没有传统的第三人称相机。将 `wrist1`（视角较远）映射为 front，`wrist2`（视角较近）映射为 wrist：

```bash
# 先清理旧文件
rm -f ../../data/hdf5/*.hdf5

python lerobot_to_hdf5.py \
    --lerobot_input_dir ../../data/lerobot/BMW_items_reverse_cam_fast_2 \
    --hdf5_output_dir ../../data/hdf5 \
    --front_cam observation.images.wrist1 \
    --wrist_cam observation.images.wrist2
```

### 如何确定相机 key

查看数据集的 `meta/info.json`，在 `features` 字段中找到 `dtype: "video"` 的条目，其 key 即为相机名称。例如：

```json
"observation.images.wrist1": {
    "dtype": "video",
    "shape": [3, 480, 640],
    "info": {
        "video.height": 480,
        "video.width": 640,
        "video.codec": "av1"
    }
}
```

## 转换原理

1. **读取元数据**：从 `meta/info.json` 获取相机分辨率和编解码器信息，从 `meta/tasks.parquet` 获取任务描述。
2. **读取表格数据**：从 `data/chunk-*/file-*.parquet` 读取 state、action、timestamp、episode_index 等字段。
3. **解码视频帧**：通过 ffmpeg 将视频文件（支持 av1, h264 等）解码为 RGB 原始帧。帧与 parquet 行一一对应。
4. **按 episode 切分保存**：根据 `episode_index` 将数据分组，每个 episode 保存为一个独立的 HDF5 文件。

> **注意**：视频帧数与 parquet 行数可能存在 1-2 帧偏差（编解码器特性），脚本会自动截断到最短长度。

## 验证转换结果

### 快速检查

```bash
python -c "
import h5py, numpy as np
from pathlib import Path

hdf5_dir = '../../data/hdf5'
files = sorted(Path(hdf5_dir).glob('*.hdf5'))
print(f'Episodes: {len(files)}')

with h5py.File(files[0], 'r') as f:
    print(f'front_image: {f[\"obs/front_image\"].shape}')
    print(f'wrist_image: {f[\"obs/wrist_image\"].shape}')
    print(f'state:       {f[\"obs/state\"].shape}')
    print(f'action:      {f[\"action\"].shape}')
    print(f'task:        {f.attrs[\"language_instruction\"]}')
"
```

### Rerun 可视化

```bash
# 需要先安装: pip install rerun-sdk==0.30.0
python visualize_hdf5.py --hdf5_path ../../data/hdf5/episode_000000.hdf5
python visualize_hdf5.py --hdf5_dir ../../data/hdf5 --max_episodes 5
```

## VS Code 调试

`launch.json` 中已预配置：

- **"LeRobot to HDF5 Conversion"** — 运行数据转换
- **"Visualize HDF5 (single episode)"** — Rerun 可视化单个 episode
- **"Visualize HDF5 (all episodes, max 5)"** — Rerun 可视化前 5 个 episode

通过 `Ctrl+Shift+D` 打开 Run and Debug 面板选择对应配置即可。
