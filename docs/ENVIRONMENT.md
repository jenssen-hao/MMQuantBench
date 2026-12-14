# Environment

Use one environment for BF16, MBQ, QIG, MASQuant, MQuant, caption scoring,
operator benchmarks and end-to-end deployment. The shared stack is Linux,
Python 3.10, PyTorch 2.5.1 with CUDA 12.4, Transformers 4.57.0, Triton 3.1.0
and NumPy 1.26.4.

Run from the repository root:

```bash
conda create -n mmquantbench python=3.10 -y
conda activate mmquantbench
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For FlashAttention model execution, install its extension in the same environment:

```bash
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

The unified model commands accept `--attention sdpa` as well as
`--attention flash_attention_2`. E2E measurements use SDPA.

Deployment additionally needs CUDA Toolkit 12.4 with `nvcc` and a compatible
host C++ compiler. Configure CUTLASS 4.2.1 for W8A8 and QQQ for W4A8 in this
same environment:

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

Set `TORCH_CUDA_ARCH_LIST` for the target GPU; `8.0` is the A800 setting.
CUDA extensions compile on first use and are cached by PyTorch.
See `deployment/operator/README.md` for operator protocols. Run
`python scripts/run_e2e.py --help` for checkpoint preparation and model timing;
both stages use the active Python interpreter.

MBQ and QIG each retain their own `qmllm` source package. The unified runners
start a separate process for each method and put that method's source directory
first on `PYTHONPATH`. Both use the shared Conda environment. Use the unified
scripts to select source packages, without installing MBQ or QIG with
`pip install -e`.
