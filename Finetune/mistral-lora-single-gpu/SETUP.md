# Mistral 7B LoRA Fine-Tuning on WSL2 (RTX 50-Series)

This repository documents a **fully working pipeline** for fine-tuning **Mistral 7B** using **LoRA** on **WSL2** with a **single NVIDIA RTX 50-series GPU** (tested on RTX 5080).

The guide emphasizes **reproducibility**, **failure modes**, and **why specific choices were made**.

---

## Table of Contents

1. Overview
2. Hardware and OS Requirements
3. WSL2 GPU Architecture (Important)
4. CUDA Toolkit Installation (Correct Method)
5. Python Environment Setup
6. Repository Structure
7. Model Preparation
8. Dataset Requirements and Format
9. LoRA Configuration Explained
10. Training Execution
11. Monitoring Training
12. Stopping and Restarting Training
13. Checkpoints and Outputs
14. Common Errors and Fixes
15. Performance Notes
16. What “Success” Looks Like
17. Next Steps

---

## 1. Overview

This project fine-tunes **~0.58% of Mistral 7B parameters** (~42M parameters) using **LoRA**, enabling:

* Training on a **single consumer GPU**
* No full-model backpropagation
* Stable memory usage under ~16 GB VRAM
* Checkpointed adapter weights suitable for inference or merging

This setup uses:

* PyTorch SDPA (not FlashAttention)
* FSDP with `NO_SHARD` (world_size = 1)
* bfloat16 compute

---

## 2. Hardware and OS Requirements

### Host System

* Windows 11
* NVIDIA RTX 5080 (or equivalent 16 GB+ VRAM GPU)
* Latest NVIDIA **Windows** driver with WSL support

### Guest System

* WSL2
* Ubuntu 22.04 or newer
* Python 3.12

Verify GPU visibility inside WSL:

```
nvidia-smi
```

If this fails, **stop immediately** and fix drivers before continuing.

---

## 3. WSL2 GPU Architecture (Critical Concept)

WSL **does not** use a Linux NVIDIA driver.

Instead:

* The **Windows driver** exposes the GPU to WSL
* You install **CUDA Toolkit only**
* Installing `nvidia-driver-*` inside WSL will break GPU access

Correct mental model:

```
Windows NVIDIA Driver → WSL CUDA Toolkit → PyTorch
```

---

## 4. CUDA Toolkit Installation (WSL-Specific)

This project was validated with **CUDA 13.1 (WSL build)**.

### Install CUDA Toolkit

```
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600

wget https://developer.download.nvidia.com/compute/cuda/13.1.1/local_installers/cuda-repo-wsl-ubuntu-13-1-local_13.1.1-1_amd64.deb
sudo dpkg -i cuda-repo-wsl-ubuntu-13-1-local_13.1.1-1_amd64.deb

sudo cp /var/cuda-repo-wsl-ubuntu-13-1-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt update
sudo apt install -y cuda-toolkit-13-1
```

Verify:

```
nvcc --version
```

---

## 5. Python Environment Setup

### Create Virtual Environment

```
python3.12 -m venv mistral-venv
source mistral-venv/bin/activate
```

### Install Core Dependencies

```
pip install --upgrade pip
pip install \
  torch==2.1.0 \
  nvidia-cudnn-cu12 \
  nvidia-nccl-cu12 \
  fire \
  sentencepiece \
  pyyaml
```

Notes:

* `xformers` is **not required**
* PyTorch’s `scaled_dot_product_attention` is used
* Python 3.12 is supported

---

## 6. Repository Structure

Your repository **must** match this structure:

```
mistral-finetune/
├── train.py
├── configs/
│   └── lora.yaml
├── model/
│   └── mistral-7b_extended/
│       └── consolidated.00.pth
├── data/
│   └── train.jsonl
└── runs/
```

If `consolidated.00.pth` is missing, training will fail.

---

## 7. Model Preparation

This guide assumes:

* You already have **Mistral 7B weights**
* They are converted into a single consolidated checkpoint

Expected path:

```
model/mistral-7b_extended/consolidated.00.pth
```

---

## 8. Dataset Requirements (Most Common Failure)

### Mandatory Rule

Your dataset **must contain one of the following keys**:

* `text`
* `content`

### Minimal Valid Example

```
{"text": "The capital of France is Paris."}
{"text": "LoRA reduces training memory requirements."}
```

### Invalid Example (will crash)

```
{"instruction": "...", "input": "...", "output": "..."}
```

If your data is instruction-formatted, you must **flatten it into `text`**.

---

## 9. LoRA Configuration Explained

Example `configs/lora.yaml`:

```
model_id_or_path: model/mistral-7b_extended
run_dir: runs/lora-mistral-7b

lora:
  enable: true
  rank: 16
  scaling: 16
  dropout: 0.05

optim:
  lr: 1e-4
  weight_decay: 0.1
  pct_start: 0.05

data:
  data: data
  shuffle: true

batch_size: 1
seq_len: 2048
max_steps: 10
world_size: 1
```

### Why these values?

* `rank=16`: Good quality / memory trade-off
* `batch_size=1`: Required for 16 GB VRAM
* `world_size=1`: Disables full FSDP sharding
* `max_steps=10`: Short test run (increase later)

---

## 10. Starting Training

From repository root:

```
source mistral-venv/bin/activate
rm -rf runs/lora-mistral-7b
python train.py --config configs/lora.yaml
```

---

## 11. Monitoring Training

Healthy logs look like:

```
step: 000007 - loss: 6.327 - lr: 2.3e-05
alloc_mem (GB): ~14.5
words_per_second: ~600
```

Repeated messages like:

```
Lazily loading data/train.jsonl
```

are **normal**.

---

## 12. Stopping and Restarting Training

### Graceful Stop

Training exits automatically after `max_steps`.

### Manual Stop

```
Ctrl + C
```

Checkpointing may still occur.

### Restart Fresh

```
rm -rf runs/lora-mistral-7b
python train.py --config configs/lora.yaml
```

---

## 13. Checkpoints and Outputs

Successful training produces:

```
runs/lora-mistral-7b/
└── checkpoints/
    └── checkpoint_000010/
        └── consolidated/
```

This contains:

* LoRA adapter weights
* Optimizer state
* Training metadata

---

## 14. Common Errors and Fixes

### `AssertionError: Must have one of 'text' or 'content'`

Fix dataset format.

### `scaled_dot_product_attention(): attn_mask must be Tensor`

Ensure:

* `attn_mask` is `None` or a Tensor
* Not a custom mask object

### `view size is not compatible`

Use:

```
.reshape(...)
```

instead of:

```
.view(...)
```

### NCCL destroy_process_group warning

Safe to ignore for single-GPU runs.

---

## 15. Performance Notes

Observed:

* ~600 words/sec
* ~14.5 GB VRAM usage
* Stable bfloat16 execution

This is close to optimal for a single RTX 5080.

---

## 16. What Success Looks Like

You should see:

* Model loads
* LoRA initialized
* Training steps logged
* Checkpoint written
* Clean shutdown

Final log:

```
train - INFO - done!
```

---

## 17. Next Steps

From here you can:

* Merge LoRA adapters into base weights
* Run inference with adapters
* Increase `max_steps`
* Swap dataset
* Export adapters to Hugging Face format

---

## Attribution

This project is derived from and builds upon the official Mistral AI open-source
training codebase.

Original source:
https://github.com/mistralai

This repository is **not affiliated with or endorsed by Mistral AI**.
All modifications, fixes, and documentation specific to single-GPU LoRA
fine-tuning are original to this project unless otherwise noted.

Mistral and Mistral 7B are trademarks of Mistral AI.
