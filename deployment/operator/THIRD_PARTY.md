# Third-party dependencies

This directory contains benchmark integration code but does not vendor the
CUTLASS or QQQ source trees.

- NVIDIA CUTLASS 4.2.1 is loaded through headers supplied via `CUTLASS_PATH`:
  <https://github.com/NVIDIA/cutlass/tree/v4.2.1>.
- QQQ is loaded from upstream commit
  `54c5c99037200f3b42b94877dcc932989e458409` supplied via `QQQ_PATH`:
  <https://github.com/HandH1998/QQQ/tree/54c5c99037200f3b42b94877dcc932989e458409>.

The QQQ wrapper verifies the SHA256 of the pinned CUDA source before compiling
it. Each external checkout remains governed by its upstream terms.
