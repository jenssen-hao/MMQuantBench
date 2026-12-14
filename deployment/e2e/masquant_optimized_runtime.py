"""Opt-in MASQuant prefill fusion; checkpoints and previous backends stay intact."""
import torch

from .kernels import cutlass_affine_w8a8_gemm
from .fused_masquant_decode_runtime import FusedMASQuantSplitOperator, FusedMASQuantCMCOperator
from .masquant_prefill_kernels import PrefillWorkspace, split_quant, cmc_quant, split_output, cmc_output


def _gemm(part, codes, scale, sums):
    return cutlass_affine_w8a8_gemm(codes, scale, sums, part.quantized_weight,
                                   part.weight_scale, part.weight_column_sum)


class OptimizedSplitOperator(FusedMASQuantSplitOperator):
    def forward_parts(self, input):
        if not self.masquant_optimized or input.numel() == self.in_features:
            return super().forward_parts(input)
        value, routing = self._begin(input)
        self.optimized_prefill_calls += 1
        outputs = []
        for part in self.parts:
            compact = {}
            for modality, indices in (("text", routing.text_indices), ("vision", routing.vision_indices)):
                if not indices.numel():
                    compact[modality] = None
                    continue
                weight = part[modality]
                q, scale, sums = split_quant(value, weight.smooth_scale, indices, self.prefill_workspace)
                compact[modality] = _gemm(weight, q, scale, sums)
            # Separate smoothing/quantization remains mandatory for every part.
            output = split_output(compact["text"], compact["vision"], routing,
                                  part["text"].bias, value.shape[0], part["text"].out_features)
            self._record_finite(output)
            outputs.append(output.view(*input.shape[:-1], output.shape[-1]))
        return tuple(outputs)


class OptimizedCMCOperator(FusedMASQuantCMCOperator):
    def forward_parts(self, input):
        if not self.masquant_optimized:
            return super().forward_parts(input)
        if input.numel() == self.in_features:
            routing = self._routing.routing_for(input)
            if routing.vision_rows:
                return super().forward_parts(input)
            value, _ = self._begin(input)
            self.optimized_decode_calls += 1
            outputs = []
            for part in self.parts:
                if self.cmc_decode == "smooth_gemv":
                    from .masquant_decode import smooth_gemv
                    output = smooth_gemv(value, part.text_scale, part.quantized_weight,
                                         part.weight_scale, part.weight_column_sum, part.bias,
                                         part.decode_output, round_divide=True)
                else:
                    from .w8a8_m1_dp4a import affine_w8a8_m1_dp4a_auto
                    q, scale, sums, _ = cmc_quant(value, part.text_scale, part.vision_scale,
                                                  routing, self.prefill_workspace)
                    output = affine_w8a8_m1_dp4a_auto(q, scale, sums, part.quantized_weight,
                                                     part.weight_scale, part.weight_column_sum)
                    if part.bias is not None:
                        output.add_(part.bias)
                self._record_finite(output)
                outputs.append(output.view(*input.shape[:-1], output.shape[-1]))
            return tuple(outputs)
        value, routing = self._begin(input)
        self.optimized_prefill_calls += 1
        outputs = []
        for part in self.parts:
            q, scale, sums, vision = cmc_quant(value, part.text_scale, part.vision_scale,
                                               routing, self.prefill_workspace)
            output = _gemm(part, q, scale, sums)
            correction = None
            if part.vision_l is not None and routing.vision_rows:
                correction = torch.mm(torch.mm(vision, part.vision_l), part.vision_r)
            cmc_output(output, correction, routing, part.bias)
            self._record_finite(output)
            outputs.append(output.view(*input.shape[:-1], output.shape[-1]))
        return tuple(outputs)


def install_masquant_optimization(runtime, *, cmc_decode="indexed_dp4a"):
    if runtime.mode not in ("masquant_split", "masquant_cmc"):
        raise ValueError("MASQuant optimization requires a real MASQuant checkpoint")
    first = runtime.operators[0]
    weight = first.parts[0]["text"] if runtime.mode == "masquant_split" else first.parts[0]
    workspace = PrefillWorkspace(weight.quantized_weight.device,
                                 max(op.in_features for op in runtime.operators))
    runtime.optimized_workspace = workspace
    if runtime.mode == "masquant_cmc":
        if cmc_decode == "smooth_gemv":
            from .masquant_decode import extension
            extension()
        elif cmc_decode == "indexed_dp4a":
            from .w8a8_m1_dp4a import _extension
            _extension()
        else:
            raise ValueError("unknown CMC decode implementation")
    for operator in runtime.operators:
        if type(operator) is FusedMASQuantSplitOperator:
            operator.__class__ = OptimizedSplitOperator
        elif type(operator) is FusedMASQuantCMCOperator:
            operator.__class__ = OptimizedCMCOperator
        else:
            raise TypeError("install the previous fused decode backend first")
        operator.prefill_workspace = workspace
        operator.masquant_optimized = False
        operator.optimized_prefill_calls = 0
        operator.optimized_decode_calls = 0
        operator.cmc_decode = cmc_decode


def set_masquant_optimized(runtime, enabled):
    for operator in runtime.operators:
        operator.masquant_optimized = enabled
        operator.optimized_prefill_calls = 0
        operator.optimized_decode_calls = 0
