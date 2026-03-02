# RynnVLA-002 自定义数据集训练指南

本文档记录了使用自己的 LeRobot 数据集在 RynnVLA-002 上进行连续动作（Continuous Action）训练的完整流程。

## 环境信息

| 项目 | 值 |
|---|---|
| GPU | 1x NVIDIA RTX 4090 (24GB) |
| 数据集 | LeRobot v3.0 格式，单臂 UR 机器人 |
| 相机 | 2x 鱼眼腕部相机 (wrist1, wrist2)，无第三人称相机 |
| State/Action 维度 | 10 (x, y, z, r1-r6, gripper) |
| Action Chunk 大小 | 20 |
| 训练类型 | 连续动作 (Continuous Action) + World Model，Pretokenize 流水线 |

## 前提条件：下载模型权重

训练前需要下载以下权重：

| 权重 | 路径 | 来源 |
|---|---|---|
| Chameleon Tokenizer | `rynnvla-002/ckpts/chameleon/tokenizer/` | [HuggingFace](https://huggingface.co/Alibaba-DAMO-Academy/WorldVLA/tree/main/chameleon/tokenizer) |
| Lumina Tokenizer | `rynnvla-002/ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/` | [HuggingFace](https://huggingface.co/Alpha-VLLM/Lumina-mGPT-7B-768) |
| Starting Point | `rynnvla-002/ckpts/starting_point/` | [HuggingFace](https://huggingface.co/Alibaba-DAMO-Academy/WorldVLA/tree/main/chameleon/starting_point) |

Starting Point 可以用项目根目录的脚本下载：
```bash
bash download_starting_point.sh
```

## 数据处理流水线总览

```
LeRobot v3.0 数据集
    │
    ▼ Step 1: lerobot_to_hdf5.py
HDF5 文件 (每个 episode 一个 .hdf5)
    │
    ▼ Step 2: extract_all_data.py
原始数据 (PNG 图片 + .npy action/state 文件)
    │
    ▼ Step 3: conv_generation 脚本 (x3)
对话文件 (JSON，描述模型的输入输出格式)
    │
    ▼ Step 4a: calculate_min_max 脚本 (x2)
归一化参数 (填入 item_processor.py)
    │
    ▼ Step 4b: pretoken 脚本 (x3) + concate 脚本 (x4)
Token 文件 (.pkl，模型可直接读取)
    │
    ▼ Step 5: 修改 YAML 配置
数据配置就绪
    │
    ▼ Step 6: 启动训练
```

所有步骤都已配置在 `.vscode/launch.json` 中，可通过 VS Code 的 Run and Debug 面板 (`Ctrl+Shift+D`) 运行。

---

## Step 1: LeRobot 转 HDF5

**做了什么**：将 LeRobot v3.0 格式的数据（parquet 表格 + mp4 视频）转换为 RynnVLA-002 使用的 HDF5 格式。脚本直接通过 ffmpeg 解码视频帧，不依赖 lerobot Python 包。

**脚本**：`rynnvla-002/data_lerobot/lerobot_to_hdf5.py`

**launch.json 配置**：`Step1: LeRobot to HDF5 Conversion`

**命令**：
```bash
cd rynnvla-002/data_lerobot
python lerobot_to_hdf5.py \
    --lerobot_input_dir ../../data/lerobot/single_arm_sunvisors_Walid \
    --hdf5_output_dir ../../data/hdf5 \
    --front_cam observation.images.wrist1 \
    --wrist_cam observation.images.wrist2
```

**关键参数**：
- `--front_cam` / `--wrist_cam`：将你的相机 key 映射到 RynnVLA 期望的 front/wrist。我们的数据集没有第三人称相机，所以将视角较远的 wrist1 映射为 front，视角较近的 wrist2 映射为 wrist。
- 脚本自动检测输入是单个数据集还是包含多个子数据集的父目录。
- 视频帧数与 parquet 行数可能差 1-2 帧（编解码器特性），脚本自动截断。

**输出**：`data/hdf5/episode_000000.hdf5` ... `episode_000076.hdf5`（77 个 episode）

**HDF5 文件结构**：
```
episode_XXXXXX.hdf5
├── obs/front_image    (N, 480, 640, 3) uint8
├── obs/wrist_image    (N, 480, 640, 3) uint8
├── obs/state          (N, 10)          float32
├── action             (N, 10)          float32
├── timestamp          (N,)             float32
└── attrs: task_index, language_instruction
```

**验证**：用 `visualize_hdf5.py` 通过 Rerun 可视化检查数据是否正确。

详细文档见 [LEROBOT_TO_HDF5.md](LEROBOT_TO_HDF5.md)。

---

## Step 2: HDF5 提取为原始数据

**做了什么**：将 HDF5 文件拆解为独立的 PNG 图片和 .npy 文件。同时计算 action chunk——对每个时间步 t，提取未来 20 步的 action 序列（相对于当前 state 的偏移量），并过滤掉全零的静止帧。

**脚本**：`rynnvla-002/data_lerobot/extract_all_data.py`

**launch.json 配置**：`Step2: Extract HDF5 to Raw Data`

**前置步骤**：需要先创建 JSON 配置文件 `rynnvla-002/data_lerobot/bmw_data.json`，列出所有 HDF5 文件路径和任务描述：
```json
{
    "task_data": {
        "single_arm_sunvisors_Walid": {
            "instructions": ["你的任务描述"],
            "data_path": [
                "/path/to/episode_000000.hdf5",
                "/path/to/episode_000001.hdf5",
                ...
            ]
        }
    }
}
```

**命令**：
```bash
cd rynnvla-002/data_lerobot
python extract_all_data.py \
    --json_path bmw_data.json \
    --output_dir ../../data/extracted \
    --num_processes 4
```

**关键参数**：
- `CK = 20`（脚本第 15 行）：Action Chunk 大小，每个时间步预测未来 20 步动作
- `--num_processes`：并行进程数，加速处理

**输出目录结构**：
```
data/extracted/
└── Task_Name/
    ├── episode_000000/
    │   ├── front_image/image_0.png, image_1.png, ...
    │   ├── wrist_image/image_0.png, image_1.png, ...
    │   ├── abs_action/action_0/0.npy...19.npy, action_1/..., ...
    │   ├── rel_action/action_0/0.npy...19.npy, ...
    │   └── state/state_0.npy, state_1.npy, ...
    ├── episode_000001/
    └── ...
```

---

## Step 3: 生成对话文件

**做了什么**：将原始数据组织成 RynnVLA-002 模型训练所需的"对话"格式。每条数据模拟一轮人机对话——人类提问（给定任务描述 + state + 图像），模型回答（输出 action 或预测下一帧图像）。

**脚本**（需要按顺序运行 3 个）：

| launch.json 配置 | 脚本 | 用途 |
|---|---|---|
| `Step3a: Gen Conv - VLA Action Model` | `lerobot_util/action_model_conv_generation_w_2_abs_state_all_data.py` | VLA 动作预测对话 |
| `Step3b: Gen Conv - World Model Front` | `lerobot_util/world_model_conv_generation_w_2_abs_front_all_data.py` | World Model 前方相机预测对话 |
| `Step3c: Gen Conv - World Model Wrist` | `lerobot_util/world_model_conv_generation_w_2_abs_wrist_all_data.py` | World Model 腕部相机预测对话 |

**关键参数**：
- `--his 1`：使用 1 帧历史图像
- `--len_action 20`：每个 action chunk 包含 20 个子动作

**VLA 对话格式示例**：
```json
{
  "conversations": [
    {"from": "human", "value": "What action should the robot take to ...?<|state|><|image|><|image|>"},
    {"from": "gpt", "value": "<|action|><|action|>...<|action|>"}
  ],
  "image": ["front_image/image_0.png", "wrist_image/image_0.png"],
  "action": ["abs_action/action_0/0.npy", ..., "abs_action/action_0/19.npy"],
  "state": "state/state_0.npy"
}
```

**输出**：
```
data/convs/
├── libero_vla_data_his_1_train_img_state_abs_ck_1_256.json          # VLA 对话
├── libero_world_model_data_his_1_train_a2i_512_abs_front_all_data.json  # WM Front 对话
└── libero_world_model_data_his_1_train_a2i_512_abs_wrist_all_data.json  # WM Wrist 对话
```

---

## Step 4a: 计算归一化参数

**做了什么**：统计所有 action 和 state 数据每个维度的最小值和最大值。这些值用于将 action/state 归一化到 [-1, 1] 区间，然后离散化为 256 个 bin 进行 tokenize。

**脚本**（运行 2 个）：

| launch.json 配置 | 脚本 |
|---|---|
| `Step4a: Calculate Min/Max - State` | `data_lerobot/calculate_min_max_all_data_state.py` |
| `Step4a: Calculate Min/Max - Action` | `data_lerobot/calculate_min_max_all_data_action.py` |

**注意**：这两个脚本只在终端打印结果，不生成文件。需要手动将输出的 min/max 值填入 `rynnvla-002/data_lerobot/item_processor.py` 文件开头的四个数组中：

```python
MIN_VALUES_ACTION = np.array([...])  # 10 维
MAX_VALUES_ACTION = np.array([...])  # 10 维
MIN_VALUES_STATE = np.array([...])   # 10 维
MAX_VALUES_STATE = np.array([...])   # 10 维
```

**我们的数据统计结果**（已填入 item_processor.py）：

Action min/max:
```
维度 0-8 (pose):  范围约 [-0.24, 0.22]
维度 9 (gripper): 范围 [0.05, 1.0]
```

State min/max:
```
维度 0-8 (pose):  范围约 [-1.0, 0.9]
维度 9 (gripper): 范围 [0.05, 1.0]
```

---

## Step 4b: Tokenize（预分词）

**做了什么**：将 Step 3 的对话文件中引用的所有原始数据（图片、action、state）编码为模型可以直接读取的 token 序列：
- **图像**：通过 Chameleon VAE 编码器（GPU）离散化为 token
- **Action/State**：归一化到 [-1, 1] 后离散化为 256 个 bin
- **文本**：通过 Lumina tokenizer 编码

每条数据最终保存为 `(tokens, labels)` 对的 `.pkl` 文件。训练时直接加载，跳过实时编码，大幅加速训练。

**脚本**（按顺序运行 7 个）：

| 顺序 | launch.json 配置 | 说明 |
|---|---|---|
| 1 | `Step4b-1: Tokenize VLA Data` | Tokenize VLA 对话（需要 GPU，最耗时） |
| 2 | `Step4b-2: Concat VLA Records` | 合并 VLA 的 record 索引文件 |
| 3 | `Step4b-3: Tokenize World Model Front` | Tokenize WM Front 对话（需要 GPU） |
| 4 | `Step4b-4: Concat World Model Front Records` | 合并 Front 的 record 索引文件 |
| 5 | `Step4b-5: Tokenize World Model Wrist` | Tokenize WM Wrist 对话（需要 GPU） |
| 6 | `Step4b-6: Concat World Model Wrist Records` | 合并 Wrist 的 record 索引文件 |
| 7 | `Step4b-7: Merge All Token Records` | 合并三类 token records 为最终文件 |

**适配修改**：`pretoken_lerobot_state.py` 和 `pretoken_lerobot.py` 的并行进程数已从硬编码的 32 改为自动检测 GPU 数量（`torch.cuda.device_count()`），单 GPU 环境下启动 1 个进程。

**最终输出**：
```
data/concate_tokens/lerobot_all.json
```

---

## Step 5: 配置数据路径

**做了什么**：修改训练配置 YAML 文件，指向 Step 4b 生成的 token 数据。

编辑 `rynnvla-002/configs/lerobot/his_1_third_view_wrist_w_state_20_256_pretokenize.yaml`：
```yaml
META:
  - path: '/home/robot/git/sereact/ws_rynnvla/RynnVLA-002/data/concate_tokens/lerobot_all.json'
```

---

## Step 6: 启动训练

**做了什么**：使用 pretokenized 数据和连续 action head 进行模型训练。

**训练脚本**：`rynnvla-002/exps_pretokenize/libero_goal_his_2_third_view_wrist_w_state_5_256_abiw.sh`

**需要修改的参数**（相对于原始 LIBERO 配置）：

| 参数 | 原始值 | 修改为 | 原因 |
|---|---|---|---|
| `data_config_train/val_ind/val_ood` | `../configs/libero_goal/...` | `../configs/lerobot/his_1_third_view_wrist_w_state_20_256_pretokenize.yaml` | 指向你的数据 |
| `--action_dim` | 7 | **10** | 数据是 10 维 (x,y,z,r1-r6,gripper) |
| `--time_horizon` | 5 | **20** | Action Chunk 大小为 20 |
| `--batch_size` | 8 | **1 或 2** | 单卡 RTX 4090 24GB 显存限制 |
| `ARG_NPROC_PER_NODE` | 8 | **1** | 单 GPU |

**运行命令**：
```bash
cd rynnvla-002/exps_pretokenize
bash libero_goal_his_2_third_view_wrist_w_state_5_256_abiw.sh 1 1
```

后面两个参数 `1 1` 分别是 `WORLD_SIZE` 和 `NPROC_PER_NODE`。

---

## 代码修改记录

在整个流程中，对原始仓库做了以下修改：

| 文件 | 修改内容 |
|---|---|
| `rynnvla-002/data_lerobot/lerobot_to_hdf5.py` | 重写：不依赖 lerobot 库，直接读取 parquet + ffmpeg 解码视频；支持多子数据集；支持自定义相机映射 |
| `rynnvla-002/data_lerobot/visualize_hdf5.py` | 新增：Rerun 可视化 HDF5 数据 |
| `rynnvla-002/data_lerobot/bmw_data.json` | 新增：自定义数据集的 JSON 配置文件 |
| `rynnvla-002/data_lerobot/calculate_min_max_all_data_state.py` | 修改：维度检查从 `shape == (6,)` 改为 `len(shape) == 1`；打印循环改为动态维度 |
| `rynnvla-002/data_lerobot/calculate_min_max_all_data_action.py` | 同上 |
| `rynnvla-002/data_lerobot/item_processor.py` | 修改：MIN/MAX 数组从 6 维更新为 10 维（填入实际数据的统计值） |
| `rynnvla-002/data_lerobot/pretoken_lerobot_state.py` | 修改：并行数从硬编码 32 改为 `torch.cuda.device_count()` 自动检测 |
| `rynnvla-002/data_lerobot/pretoken_lerobot.py` | 同上 |
| `.vscode/launch.json` | 新增：所有步骤的 VS Code Debug 配置 |
| `download_starting_point.sh` | 新增：下载 starting_point 权重 |
| `LEROBOT_TO_HDF5.md` | 新增：Step 1 详细文档 |

## 目录结构

```
data/
├── lerobot/                    # 原始 LeRobot v3.0 数据集
├── hdf5/                       # Step 1 输出：HDF5 文件
│   ├── episode_000000.hdf5
│   └── ...
├── extracted/                  # Step 2 输出：原始图片和 npy 文件
│   └── Task_Name/
│       ├── episode_000000/
│       └── ...
├── convs/                      # Step 3 输出：对话文件
│   ├── libero_vla_data_*.json
│   └── libero_world_model_data_*.json
├── tokens/                     # Step 4b 输出：tokenized 数据
│   ├── vla_data/
│   ├── world_model_data_front/
│   └── world_model_data_wrist/
└── concate_tokens/             # Step 4b-7 输出：合并后的最终文件
    └── lerobot_all.json
```
