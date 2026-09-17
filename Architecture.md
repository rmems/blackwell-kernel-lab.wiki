# Architecture

How `blackwell-kernel-lab` is organized, how experiments are layered,
and where this repo's responsibilities end.

## Repo layout

```text
docs/           Mission, hardware baseline, kernel layering, CI, forge consume/boundary
fixtures/       CPU JSONL fixtures (F0 Agoge ↔ BKL correlation schema)
recipes/        Human-run kernel measurement playbooks
kernels/        First-party L3 CUDA workspace (sm_120)
tools/          CPU validators (correlation join; no GPU)
results/        Kernel measurement outputs (gitignored)
```

## Kernel layering (L1 / L2 / L3)

New first-party device code lands **only after L1 proves a gap** — never
write CUDA first.

| Layer | Meaning | Where |
|-------|---------|-------|
| **L1** | Measure engine CUDA paths (FlashAttention, CUDA graphs, Q4/NVFP4 GEMM, prefix cache) | `recipes/`, `docs/`, `results/` — start here |
| **L2** | Host scheduling (Green Contexts, dual P/D queues) | First-party benchmarks, recipes, measured artifacts |
| **L3** | New `.cu` / CUTLASS first-party kernels | `kernels/` |

Ranked L1 levers (in order): 1) 4-bit weight path (Q4 / MXFP4 / NVFP4 when
native), 2) CUDA graphs, 3) Flash / fused attention (engine FA — **not**
datacenter FA4 / `sm_100`), 4) prefix / session KV reuse, then optionally
Green Contexts for host scheduling.

## The `kernels/` tree

```text
kernels/
  README.md                 # this workspace's own docs
  CMakeLists.txt            # top-level; skips cleanly without CUDA
  src/
    device_hello.cu         # minimal L3 smoke (#21)
    green_ctx_bench.cu      # L2 Green Context contention benchmark (#17)
    graph_launch_bench.cu   # CUDA graph vs eager launch (#30)
  tools/
    check_green_ctx_report.py   # report self-consistency check (CI + local)
    wait_gpu_headroom.sh        # GPU headroom waiter used by CI
```

Build binaries are named `bkl_*` (`bkl_device_hello`,
`bkl_green_ctx_bench`, `bkl_graph_launch_bench`).

## Forge boundary

- **This repo** is the CUDA backend: engine CUDA-path measurements (L1),
  host scheduling (L2), and first-party `.cu` / CUTLASS (L3).
- **`agoge-forger`** owns training orchestration: trainer, datasets, and
  the SFT / QLoRA / post-training ladder. Its `cuda/` directory is a stub
  that points here — no second CUDA tree there.
- **Optional neuromorphic kernels** belong upstream at
  `Limen-Neural/myelin-accelerator` (optional dependency only), not here.
- Training ↔ GPU telemetry join for F0: a versioned JSONL contract
  (`bkl.f0_correlation.v1`, see `docs/f0-correlation-schema.md`) with CPU
  fixtures under `fixtures/f0-correlation/`.

## CI split

| Workflow | Runner | Purpose |
|----------|--------|---------|
| `ci-cpu.yml` | GitHub-hosted `ubuntu-latest` | Kernel-tree checks, CUDA-disabled configure, F0 correlation join |
| `ci-gpu.yml` | Self-hosted `ShipOfTheseus` (`self-hosted`, `Linux`, `X64`, `CUDA`) | GPU probe + `sm_120` build, benchmark binaries, report JSON |

Fork PRs never run on the GPU host. GPU jobs serialize with training.

## Milestones

Milestones are **work tracks**, not a release ladder: F0 (forge CUDA
backend), M0 (lab identity + host baseline — closed, tagged `v0.1.0`),
M1 (engine CUDA / measure stack), M2 (kernel measurement campaign),
K0 (kernel SoT + L3 workspace), CI (self-hosted GPU runner), K1 (CUDA
scheduling evidence). M3 was retired as not-planned. Closing a milestone
does **not** cut a tag — tags are cut deliberately.
