# Glossary

Key terms used in `blackwell-kernel-lab`. Wording follows the repo's own
docs; where a concept is not defined there, it is marked TBD.

## Hardware and toolchain

- **Blackwell** — NVIDIA GPU architecture family. The lab targets the
  consumer Blackwell card on this host; datacenter Blackwell (`sm_100`)
  behavior is explicitly out of scope.
- **sm_120** — compute capability 12.0 of the RTX 5080. All kernels and
  measurements here target `sm_120`. Hard rule: `sm_120 ≠ sm_100` — do
  not assume FA4, TMEM, `tcgen05`, or MIG.
- **RTX 5080 / ShipOfTheseus** — the lab host: RTX 5080 with ~16 GB
  VRAM, CUDA 13.3, driver 610.x. Self-hosted GitHub Actions runner
  carries labels `self-hosted`, `Linux`, `X64`, `CUDA`.
- **CUDA 13.3** — the CUDA toolkit version on this host. Official host
  compiler range: GCC 6.x–15.x (host gcc 16+ is rejected without an
  explicit opt-in flag).
- **Headroom rule** — keep ≥ 2 GiB VRAM free on GPU 0 before any engine
  measurement, training job, or GPU CI run. Training and GPU CI serialize.
- **Green Context** — a CUDA driver-API mechanism for partitioning a
  GPU's SMs into disjoint scheduling domains. Used in L2 experiments to
  measure whether SM isolation protects a latency-sensitive kernel.
  This host reports 84 SMs with an eight-SM minimum partition. (Not MIG.)

## Kernel layering

- **L1 (engine CUDA paths)** — measure how existing engines use CUDA:
  FlashAttention, CUDA graphs, quantized GEMM, prefix cache. Recipes live
  in `recipes/`.
- **L2 (host scheduling)** — Green Contexts, dual P/D queues; measured
  with first-party benchmarks.
- **L3 (first-party `.cu` / CUTLASS)** — new device code written in this
  repo, only after L1 proves a gap. Lives under `kernels/`.
- **Proven gap** — a measured shortfall of L1 engine paths that justifies
  writing a first-party kernel. Without one, L3 work does not land.

## Engines and measurements

- **Flash / fused attention (engine FA)** — attention fused inside the
  inference engine under test (e.g. llama.cpp, Ollama). Distinct from
  datacenter FA4 for `sm_100`, which does not apply here.
- **CUDA graph** — a captured sequence of GPU work replayable with one
  launch. The lab measures when capture amortizes on `sm_120`
  (`bkl_graph_launch_bench`).
- **Prefix / KV reuse** — reusing a previously computed KV cache when a
  prompt starts with the same byte-stable prefix. Policy: keep stable
  system/tool material first, put the varying task last, reuse only when
  model, engine, context, options, and policy match.
- **Q4 / NVFP4 / MXFP4** — 4-bit quantized weight paths measured as L1
  levers. TBD: which exact formats are native on `sm_120` in current
  engines.
- **F0 correlation** — the training ↔ GPU-sample telemetry join for forge
  track F0: versioned JSONL contract (`bkl.f0_correlation.v1`) joining
  `agoge_marker` records (run id, phase, step) with `bkl_gpu_sample`
  records by `agoge_run_id` plus monotonic time on one host.
- **agoge-forger (the forge)** — the sibling repo that owns training
  orchestration, datasets, and the SFT / QLoRA ladder. This lab is its
  CUDA backend; the forge consumes it via the contract in
  `docs/FORGE_CONSUME.md`.
- **ci-gpu** — the self-hosted GPU CI workflow. Waits up to 10 minutes
  for ≥ 2048 MiB free on GPU 0, then fails; 30-minute job timeout.
  Markdown-only PRs skip the GPU host.
