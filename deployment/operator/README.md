# Track 5: Practical Low-Bit Execution Efficiency

This benchmark reproduces the operator-level W8A8 and W4A8
measurements reported in Track 5. It compares shape-matched BF16 Linear
operators with complete quantized paths for MBQ/QIG, MASQuant, MASQuant with
CMC, and MQuant. Offline weight generation, packing, calibration, and extension
compilation are excluded from all reported latency measurements.

## MASQuant synthetic modality inputs

For a Linear input `(M,K)`, tokens form three contiguous text, vision and audio
branches in an approximately 1:1:1 ratio: `Mt=(M+2)//3`, `Mv=(M+1)//3`,
`Ma=M//3`. Each branch performs its own smoothing, activation quantization and
GEMM `(Mbranch,K) @ (K,N)`. For `M=4096`, branch sizes are 1366, 1365 and 1365;
branch outputs are concatenated in that order.

CMC applies to vision and audio branches. Its BF16 corrections are
`(Xbranch @ L1) @ L2`, with shapes `(Mbranch,K) @ (K,r) @ (r,N)`; the text
branch has no CMC correction. The default rank is 2% of `min(K,N)`, rounded up
to a multiple of 16. Branch sizes and effective rank are exported in the CSV.

`masquant_cmc_e2e_ms` directly times the complete Linear path with CMC,
including the branch operations and output concatenation. Component timings
measure separate operations and are not summed to create this field. Here
`e2e` denotes the complete operator path. Full-model inference is provided in
`../e2e/` using image/text inputs.

## Contents

```text
.
├── benchmark_all.py                  # one-process benchmark entry point
├── algorithm_kernels.py              # quantization, smoothing, CMC, Hadamard
├── cutlass_w8a8.py                    # lazy W8A8 CUTLASS extension wrapper
├── cutlass_w8a8_kernel.cu             # W8A8 GEMM and Hadamard CUDA kernels
├── qqq_w4a8/                          # W4A8 QQQ wrapper and integration
├── scripts/
│   ├── run_repeats.py                 # isolated three-repeat runner
│   ├── summarize.py                   # per-shape medians and ranges
│   ├── profile_operator_kernels.py     # Nsight Compute capture entry point
│   └── plot_track5_figures.py          # both Track 5 paper figures
└── data/
    ├── experiment_config.json          # recorded A800 experiment settings
    ├── run_1.csv, run_2.csv, run_3.csv
    ├── track5_median.csv
    └── quant_profile.csv
```

The included CSV files are compact measurements used in the paper, not model
outputs. No model weights, calibration data, user inputs, logs, profiler
binaries, or machine-local paths are included.

## Environment

Use the repository's shared `mmquantbench` environment and root
`requirements.txt`; see `../../docs/ENVIRONMENT.md` for installation. The A800
protocol uses an NVIDIA A800 80GB PCIe GPU, CUDA Toolkit 12.4 and CUTLASS 4.2.1.

The CUDA extensions require a compatible host compiler and an `nvcc`-providing
CUDA toolkit. CUTLASS and QQQ are external upstream dependencies and are not
vendored in this repository:

```bash
git clone --branch v4.2.1 https://github.com/NVIDIA/cutlass.git /path/to/cutlass
git clone https://github.com/HandH1998/QQQ.git /path/to/QQQ
git -C /path/to/QQQ checkout 54c5c99037200f3b42b94877dcc932989e458409

export CUTLASS_PATH=/path/to/cutlass
export QQQ_PATH=/path/to/QQQ
export CUDA_HOME=/path/to/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.0
```

See `THIRD_PARTY.md` for the dependency boundary.

## Correctness checks

Run from the repository root after configuring the dependencies:

```bash
python -m deployment.operator.test_qwen3vl_linear_shapes
python -m deployment.operator.test_algorithm_ops
python -m deployment.operator.qqq_w4a8.test_backend
python -m deployment.operator.qqq_w4a8.test_algorithm_integration
```

The shape-only test does not require a GPU. The operator tests require CUDA and
compile the extensions on first use; compilation is not timed.

## Reproduce the A800 measurements

The submitted measurements use fused QKV and Gate/Up Linear shapes from
Qwen3-VL 4B, 8B, and 32B at eight prefill lengths. Each shape is executed in a
fresh process, repeated three times, and summarized by its median. Every timed
object uses 25 warmups, at least 100 ms total warmup, 100 timed iterations, and
a 100 ms cooldown. CMC uses seven paired measurements.

Set `GPU_INDEX` to the same physical index shown by `nvidia-smi`. Do not remap
the device with `CUDA_VISIBLE_DEVICES` while clock validation is enabled.
Administrator access may be required to set clocks.

```bash
export GPU_INDEX=0
sudo nvidia-smi -i "$GPU_INDEX" -lgc 1095,1095
sudo nvidia-smi -i "$GPU_INDEX" -lmc 1512,1512

python -m deployment.operator.scripts.run_repeats \
  --layers qkv4b o4b gateup4b down4b \
           qkv8b o8b gateup8b down8b \
           qkv32b o32b gateup32b down32b \
  --m 1 16 128 512 711 1024 2048 4096 \
  --repeats 3 \
  --warmup 25 \
  --iters 100 \
  --cooldown-ms 100 \
  --min-warmup-ms 100 \
  --cmc-pair-repeats 7 \
  --device "cuda:$GPU_INDEX" \
  --expected-sm-clock-mhz 1095 \
  --expected-memory-clock-mhz 1512 \
  --reference-sm-clock-mhz 1410 \
  --reference-bf16-peak-tflops 312 \
  --reference-int8-peak-tops 624 \
  --output-dir /path/to/track5-runs
```

The clock settings are part of the reported protocol. On another GPU, also set
`TORCH_CUDA_ARCH_LIST` to that GPU's compute capability, change the clock and
peak-rate arguments, and treat the resulting latencies as a new hardware
experiment rather than a numerical reproduction of the supplied CSV.

After the benchmark, restore the GPU's default clock policy:

```bash
sudo nvidia-smi -i "$GPU_INDEX" -rgc
sudo nvidia-smi -i "$GPU_INDEX" -rmc
```

Recompute the supplied median CSV from the three compact repeat files:

```bash
python -m deployment.operator.scripts.summarize \
  deployment/operator/data/run_1.csv deployment/operator/data/run_2.csv deployment/operator/data/run_3.csv \
  --output /path/to/recomputed_track5_median.csv
```

## Reproduce the paper figures

Plotting does not require CUDA:

```bash
python -m deployment.operator.scripts.plot_track5_figures \
  --csv deployment/operator/data/track5_median.csv \
  --profile-csv deployment/operator/data/quant_profile.csv \
  --output-dir /path/to/track5-figures
```

This creates the current paper assets:

```text
track5_speedup_heatmap.{png,pdf}
track5_efficiency_breakdown.{png,pdf}
```

`quant_profile.csv` records latency in microseconds, executed instructions in
millions, and Compute/DRAM SOL in percent. The paper panel normalizes every
dynamic value by its matching static value, so the heterogeneous raw units are
not compared with one another.

## Profiling

The dynamic/static quantization comparison was captured separately with Nsight
Compute so profiler replay could not affect CUDA-event latency measurements:

```bash
ncu --profile-from-start off --set full \
  --export /path/to/ncu_quant_m4096_k4096 \
  python -m deployment.operator.scripts.profile_operator_kernels \
    --target quant --m 4096 --k 4096 --device "cuda:$GPU_INDEX"
```

The binary `.ncu-rep` file is intentionally not included because it can retain
machine metadata. The four exported aggregate metrics used by the paper are in
`data/quant_profile.csv`.

## Scope

These are operator-level prefill measurements, not end-to-end model latency.
W8A8 uses the submitted CUTLASS path, W4A8 uses the pinned QQQ path, and stages
are not fused across the complete method pipeline. Cross-bit-width differences
therefore include backend implementation effects and should not be interpreted
as consequences of precision alone.
