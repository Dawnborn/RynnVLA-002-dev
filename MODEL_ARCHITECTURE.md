# RynnVLA-002 Model Architecture

## Overview

RynnVLA-002 is a unified Vision-Language-Action and World Model built on the Chameleon (Meta) multimodal transformer. All modalities (text, image, action, state) are converted to discrete tokens and processed by a single autoregressive transformer, with an additional continuous action head for precise action prediction.

```
                        ┌─────────────────────────────────────────────┐
                        │           Unified Token Sequence            │
                        │  [text] [state] [image] [image] [image] ...│
                        └──────────────────┬──────────────────────────┘
                                           │
                                           ▼
                               ┌───────────────────────┐
                               │   Embedding Layer      │
                               │   65536 → 4096         │
                               └───────────┬───────────┘
                                           │
                                           ▼
                               ┌───────────────────────┐
                               │  32× Decoder Layers    │
                               │  ┌─────────────────┐  │
                               │  │ RoPE Attention   │  │
                               │  │ 32 heads, d=128  │  │
                               │  ├─────────────────┤  │
                               │  │ SiLU MLP         │  │
                               │  │ 4096 → 11008     │  │
                               │  └─────────────────┘  │
                               └───────────┬───────────┘
                                           │
                                           ▼
                               ┌───────────────────────┐
                               │    Final LayerNorm     │
                               └───────┬───────┬───────┘
                                       │       │
                          ┌────────────┘       └────────────┐
                          ▼                                  ▼
               ┌────────────────────┐            ┌────────────────────┐
               │     LM Head        │            │    Action Head     │
               │  4096 → 65536      │            │  (see below)       │
               │                    │            │                    │
               │ Used for:          │            │ Used for:          │
               │ - Image generation │            │ - Continuous       │
               │ - Discrete actions │            │   action prediction│
               └────────────────────┘            └────────────────────┘
```

## 1. Core Transformer (7B)

| Parameter | Value |
|-----------|-------|
| Hidden size | 4096 |
| Intermediate size (MLP) | 11008 |
| Number of layers | 32 |
| Attention heads | 32 |
| Key-value heads | 32 (GQA) |
| Head dimension | 128 |
| Vocab size | 65536 |
| Max position embeddings | 4096 (extended to 8192 for eval) |
| Activation | SiLU |
| Norm | RMSNorm (eps=1e-5) |
| Position encoding | RoPE (θ=10000) |

**Each Decoder Layer:**
```
Input
  ├─ RMSNorm → Self-Attention (RoPE + GQA) → +Residual
  └─ RMSNorm → MLP (gate_proj ∘ SiLU × up_proj → down_proj) → +Residual
Output
```

**Source:** `rynnvla-002/model/chameleon/modeling_chameleon.py`
**Config:** `rynnvla-002/model/configuration_xllmx_chameleon.py`

## 2. Action Head (Continuous Action Transformer)

The action head takes hidden states from the main transformer and predicts continuous 7-DoF actions over a time horizon.

```
Hidden States [batch, seq, 4096]
         │
         ▼
Extract states up to token 10004
         │
         ▼
Concatenate with learnable action tokens (35 tokens for 5×7)
         │
         ▼
┌─────────────────────────────┐
│  Linear Projection          │
│  4096 → 1024                │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  Transformer Encoder        │
│  2 layers, 4 heads          │
│  d_model=1024, ff=4096      │
│  dropout=0.1                │
└──────────────┬──────────────┘
               │
               ▼
    Extract action token outputs
               │
               ▼
┌─────────────────────────────┐
│  MLPResNet                  │
│  LayerNorm → Linear(1024)   │
│  → ReLU → 2× ResBlocks     │
│  → LayerNorm → Linear(7)   │
└──────────────┬──────────────┘
               │
               ▼
      Actions [time_horizon=5, action_dim=7]
```

| Parameter | Value |
|-----------|-------|
| Reduced hidden size | 1024 (25% of 4096) |
| Encoder layers | 2 |
| Encoder heads | 4 |
| Feedforward dim | 4096 |
| Action tokens | time_horizon × action_dim = 35 |
| Output | [5, 7] continuous actions |

**Source:** `rynnvla-002/model/modeling_xllmx_chameleon_ck_action_head.py`

## 3. VQ-VAE Image Tokenizer (Frozen)

Converts 512×512 images to/from discrete tokens. This component is frozen during training.

```
Image [3, 512, 512]
         │
         ▼
┌─────────────────────────────┐
│  Encoder                    │
│  Conv2d(3→128)              │
│  5 downsample stages        │
│  ch_mult: [1,1,2,2,4]      │
│  512→256→128→64→32→16       │
│  2 ResBlocks per stage      │
│  + Mid attention block      │
│  + GroupNorm + Conv2d        │
└──────────────┬──────────────┘
               │
               ▼
     Latent [256, 32, 32]
               │
               ▼
┌─────────────────────────────┐
│  Vector Quantization        │
│  Codebook: 8192 entries     │
│  Embedding dim: 256         │
│  β = 0.25                   │
└──────────────┬──────────────┘
               │
               ▼
     Token indices [32, 32]
     = 1024 discrete tokens per image
```

| Parameter | Value |
|-----------|-------|
| Input resolution | 512×512 (world model) / 256×256 (VLA) |
| Base channels | 128 |
| Channel multipliers | [1, 1, 2, 2, 4] |
| Latent resolution | 32×32 (for 512) / 16×16 (for 256) |
| Latent channels | 256 |
| Codebook size | 8192 |
| Tokens per 512×512 image | 1024 |
| Tokens per 256×256 image | 256 |

**Source:** `rynnvla-002/model/chameleon/modeling_chameleon.py` (ChameleonVQVAE)
**Weights:** `rynnvla-002/ckpts/chameleon/tokenizer/vqgan.ckpt`

## 4. Token Format & Modality Encoding

All inputs are unified into a single token sequence:

### Special Token Ranges

| Modality | Start Token | End Token | ID Range |
|----------|------------|-----------|----------|
| Image | 8197 | 8196 | BPE-mapped VQ-VAE codes |
| Image newline | 8803 | - | Row separator |
| Action | 10004 | 15004 | 10005–15003 (256 bins) |
| State | 15504 | 16004 | 15505–16003 (256 bins) |
| EOS | 8710 | - | - |

### Action/State Discretization

Continuous values in [-1, 1] are discretized into 256 bins:
```
bins = linspace(-1, 1, 256)
bin_centers = (bins[:-1] + bins[1:]) / 2
token_id = discretized_bin_index + offset
```

### VLA Model Input Sequence (his=2, with state, dual camera)

```
┌──────────────────────────────────────────────────────────────────┐
│ [BOS] "What action should the robot take to {task}?"            │
│ <|state|> [8 state tokens] </|state|>                          │  ~31 tokens
│ <img_start> [his_front 16×17] <img_end>                         │  274 tokens
│ <img_start> [his_wrist 16×17] <img_end>                         │  274 tokens
│ <img_start> [cur_front 16×17] <img_end>                         │  274 tokens
│ <img_start> [cur_wrist 16×17] <img_end>                         │  274 tokens
│ [10004]                                                          │  1 token
└──────────────────────────────────────────────────────────────────┘
                                                            Total: ~1128 tokens
                              ↓
                    Model generates 1 token
                              ↓
                    Action Head → [5, 7] actions
```

### World Model Input Sequence (512×512)

```
┌──────────────────────────────────────────────────────────────────┐
│ [BOS] "Generate the image based on the current image             │
│        and the action."                                          │  ~20 tokens
│ <img_start> [front 32×33] <img_end>                              │  1058 tokens
│ <img_start> [wrist 32×33] <img_end>                              │  1058 tokens
│ [action tokens]                                                  │  ~9 tokens
└──────────────────────────────────────────────────────────────────┘
                                                            Total: ~2145 tokens
                              ↓
              Autoregressive token generation
                              ↓
              ~2116 image tokens (front + wrist)
                              ↓
                    VQ-VAE Decoder
                              ↓
              2× predicted images [512, 512, 3]
```

## 5. Generation Methods

### `generate_action_head()` — VLA Continuous Actions
1. Forward pass through transformer
2. Generate 1 special token (triggers action head)
3. Extract hidden states at the trigger position
4. Action Head: 2-layer transformer encoder + MLPResNet
5. Output: `[5, 7]` continuous actions (~0.4s on RTX 4090)

### `generate_dis_ma()` — VLA Discrete Actions
1. Autoregressive generation of action tokens
2. Decode tokens to continuous values via bin centers
3. Output: List of `[action_dim]` action vectors

### `generate_img()` — World Model Image Generation
1. Autoregressive generation of image tokens
2. Each 512×512 image = ~1058 tokens to generate
3. Decode via VQ-VAE decoder
4. Output: PIL Images (~50-60s per step on RTX 4090)

## 6. Attention Masking

Custom causal attention masks enforce modality-specific constraints:

1. **Standard causal mask**: Lower triangular (all tokens attend to past)
2. **Action block isolation**: Actions after the last image block cannot attend to previous action blocks
3. **State block isolation**: Tokens between a state block and the next action block cannot attend to that state block

## 7. Model Variants

| Variant | Resolution | Output | Checkpoint Size |
|---------|-----------|--------|----------------|
| VLA Model (continuous) | 256×256 | 5×7 actions via action head | ~14 GB |
| VLA Model (discrete) | 256×256 | Discrete action tokens | ~14 GB |
| World Model | 512×512 | Predicted images | ~14 GB |
| Action World Model | 512×512 | Actions + Images | ~14 GB |

All variants share the same 7B transformer backbone, differing only in training data and output heads used.
