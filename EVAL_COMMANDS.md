# RynnVLA-002 Evaluation Commands

## 1. VLA Model Evaluation (Action Generation)

### 1.1 Continuous Actions (Action Head)

```bash
source venv/bin/activate
cd rynnvla-002/evals_libero
bash eval_libero_goal_his_2_third_view_wrist_w_state_5_256_abiw_continous.sh
```

**Script:** `rynnvla-002/evals_libero/eval_libero_goal_his_2_third_view_wrist_w_state_5_256_abiw_continous.sh`
**Solver:** `rynnvla-002/eval_solver_libero_continous_w_state.py`
**Checkpoint:** `rynnvla-002/outputs/libero_goal/his_2_third_view_wrist_w_state_5_256_abiw/epoch8`

**Key parameters:**
| Parameter | Value |
|-----------|-------|
| task_suite | libero_goal |
| resolution | 256×256 |
| history | 2 frames (front + wrist) |
| with_state | yes |
| time_horizon | 5 actions per inference |
| action_dim | 7 |
| device | cuda:0 |

**Output directory:** `rynnvla-002/eval_outputs/libero_goal/his_2_third_view_wrist_w_state_5_256_abiw/epoch_8/continous/`

**Output file naming:**
```
{date}--episode={N}--success={True|False}--task={task_name}.mp4
```
- `episode`: Sequential episode number (1-500, 50 per task × 10 tasks)
- `success`: Whether the task was completed
- `task`: Task description (e.g., `open_the_middle_drawer_of_the_cabinet`)

**Example:**
```
2026_02_26-16_27_06--episode=1--success=True--task=open_the_middle_drawer_of_the_cabinet.mp4
2026_02_26-16_27_06--episode=106--success=False--task=put_the_wine_bottle_on_top_of_the_cabinet.mp4
```

**Metrics:** Success rate printed to terminal and `output.log`
**Expected time:** ~3-4 hours on single RTX 4090 (500 episodes)

---

### 1.2 Discrete Actions (Token-based)

```bash
source venv/bin/activate
cd rynnvla-002/evals_libero
bash eval_libero_goal_his_2_third_view_wrist_w_state_5_256_abiw_discrete.sh
```

**Script:** `rynnvla-002/evals_libero/eval_libero_goal_his_2_third_view_wrist_w_state_5_256_abiw_discrete.sh`
**Solver:** `rynnvla-002/eval_solver_libero_discrete_w_state.py`
**Checkpoint:** Same as continuous

**Output directory:** `rynnvla-002/eval_outputs/libero_goal/his_2_third_view_wrist_w_state_5_256_abiw/epoch_8/discrete/`

**Output file naming:** Same format as continuous.

---

### 1.3 All Available VLA Eval Scripts

| Script | Task Suite | Action Type |
|--------|-----------|-------------|
| `eval_libero_goal_his_2_..._continous.sh` | libero_goal | Continuous |
| `eval_libero_goal_his_2_..._discrete.sh` | libero_goal | Discrete |
| `eval_libero_object_his_2_..._continous.sh` | libero_object | Continuous |
| `eval_libero_object_his_2_..._discrete.sh` | libero_object | Discrete |
| `eval_libero_spatial_his_2_..._continous.sh` | libero_spatial | Continuous |
| `eval_libero_spatial_his_2_..._discrete.sh` | libero_spatial | Discrete |
| `eval_libero_10_his_2_..._continous.sh` | libero_10 (Long) | Continuous |
| `eval_libero_10_his_2_..._discrete.sh` | libero_10 (Long) | Discrete |

---

## 2. World Model Evaluation (Image Generation)

### 2.1 Run Evaluation

```bash
source venv/bin/activate
cd rynnvla-002/exps_libero_world_model
bash eval_world_model_goal.sh
```

**Script:** `rynnvla-002/exps_libero_world_model/eval_world_model_goal.sh`
**Solver:** `rynnvla-002/eval_solver_libero_g_video_512_third_wrist.py`
**Checkpoint:** `rynnvla-002/outputs/hf_download/World_model_512/libero_goal`
**Validation data:** `goal_val_ind_trajectory_paths.json` (33 trajectories)

**Prerequisite:** Preprocessed data at `rynnvla-002/processed_data/libero_goal_image_state_action_t_512/`

**Output directory:** `rynnvla-002/eval_outputs/world_model_results/`

**Output file naming:**
```
{date}--episode={N}--success={gt|gt_recons|inf}--task={front|wrist}.mp4
```

**Three types of output per trajectory:**

| `success=` value | Meaning | Content |
|-----------------|---------|---------|
| `gt` | Ground Truth | Real frames from dataset |
| `gt_recons` | GT Reconstruction | Real frames → VQ-VAE encode → decode (measures tokenizer loss) |
| `inf` | Inference | Model-predicted frames (autoregressive, error accumulates) |

**Two camera views per type:**

| `task=` value | Camera |
|--------------|--------|
| `front` | Third-person view (512×512) |
| `wrist` | Wrist camera (512×512) |

**Example (6 files per trajectory):**
```
2026_02_27-17_38_39--episode=0--success=gt--task=front.mp4
2026_02_27-17_38_39--episode=0--success=gt--task=wrist.mp4
2026_02_27-17_38_39--episode=0--success=gt_recons--task=front.mp4
2026_02_27-17_38_39--episode=0--success=gt_recons--task=wrist.mp4
2026_02_27-17_38_39--episode=0--success=inf--task=front.mp4
2026_02_27-17_38_39--episode=0--success=inf--task=wrist.mp4
```

**Expected time:** ~50-60s per frame, ~2 hours per trajectory, ~3 days for all 33 trajectories (single RTX 4090)

---

### 2.2 Calculate Metrics

After world model evaluation completes:

```bash
cd rynnvla-002/exps_libero_world_model
python calculate_world_model_performance.py \
    --folder_world_model "../eval_outputs/world_model_results" \
    --folder_action_world_model ""
```

**Metrics:** FVD↓, PSNR↑, SSIM↑, LPIPS↓

---

### 2.3 All Available World Model Eval Scripts

| Script | Task Suite |
|--------|-----------|
| `eval_world_model_goal.sh` | libero_goal |
| `eval_world_model_object.sh` | libero_object |
| `eval_world_model_spatial.sh` | libero_spatial |
| `eval_world_model_10.sh` | libero_10 (Long) |

---

## 3. Downloaded Checkpoints

| Model | HuggingFace Path | Local Path |
|-------|-----------------|------------|
| VLA (libero_goal) | `Alibaba-DAMO-Academy/RynnVLA-002/VLA_model_256/libero_goal` | `rynnvla-002/outputs/hf_download/VLA_model_256/libero_goal/` → symlinked to `outputs/libero_goal/.../epoch8` |
| World Model (libero_goal) | `Alibaba-DAMO-Academy/RynnVLA-002/World_model_512/libero_goal` | `rynnvla-002/outputs/hf_download/World_model_512/libero_goal/` |
| Tokenizer (Lumina-mGPT-7B) | `Alpha-VLLM/Lumina-mGPT-7B-768` | `rynnvla-002/ckpts/models--Alpha-VLLM--Lumina-mGPT-7B-768/snapshots/...` |
| Chameleon Tokenizer | `Alibaba-DAMO-Academy/WorldVLA/chameleon/tokenizer` | `rynnvla-002/ckpts/chameleon/tokenizer/` |
