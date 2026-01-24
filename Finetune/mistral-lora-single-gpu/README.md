# Mistral LoRA Single-GPU Fine-Tuning (WSL2)

A fully working, single-GPU LoRA fine-tuning pipeline for **Mistral 7B**,
tested on **RTX 50-series GPUs** under **WSL2**.

This repository documents the *exact steps, fixes, and failure modes*
required to successfully fine-tune Mistral 7B on consumer hardware.

---

## Why This Repository Exists

Fine-tuning Mistral 7B on a single GPU is possible — but fragile.

Common issues include:
- Incorrect CUDA installs under WSL2
- Incompatible attention backends
- Silent dataset format failures
- Memory instability on 16 GB GPUs
- Broken FSDP behavior for world_size = 1

This repository captures a **known-good configuration** that works end-to-end.

---

## What This Repository Provides

- Single-GPU LoRA fine-tuning (no multi-GPU required)
- WSL2-compatible CUDA + PyTorch setup
- Stable PyTorch SDPA attention path
- Restartable checkpointed training
- Clear documentation of real errors and fixes

---

## What This Repository Does NOT Provide

- Mistral model weights
- An official Mistral distribution
- Multi-node or distributed training recipes

You must supply your own model weights locally.

---

## Quick Start

```bash
python train.py --config configs/lora.yaml
