# blackwell-kernel-lab wiki

[![DeepWiki](https://deepwiki.com/badge.svg)](https://app.devin.ai/org/your-organization-d33af45a/wiki/rmems/blackwell-kernel-lab?branch=main)

**CUDA backend for [`rmems/agoge-forger`](https://github.com/rmems/agoge-forger)**
— local LLM fine-tuning and training on the RTX 5080
(Blackwell / `sm_120` / ~16 GB VRAM, CUDA 13.3, driver 610.x).

This repo owns the GPU kernels and engine CUDA-path measurements that
training on this host actually runs on. The forge owns the trainer,
datasets, and the SFT / QLoRA / post-training ladder.

**Hard host rules:** target `sm_120` only (no FA4 / TMEM / MIG assumptions);
keep ≥ 2 GiB VRAM free before any measurement or train job; train and GPU
CI serialize — never run both at once.

## Pages

- [Getting Started](Getting-Started.md) — environment sanity checks and first build
- [Architecture](Architecture.md) — repo layout, L1/L2/L3 kernel layering, forge boundary
- [Glossary](Glossary.md) — terms used in this lab
