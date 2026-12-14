"""Opt-in decode dispatch; original checkpoint and prefill operators are retained."""
import torch
from .track5_backend import Track5AffineW8A8Linear
from .mquant_w8a8_backend import MQuantOperator
from .fused_decode import extension, gemv, hadamard_gemv


class FusedDynamicLinear(Track5AffineW8A8Linear):
    def forward(self, input):
        if self.fused_decode_enabled and input.numel() == self.in_features:
            output = gemv(input.view(1, self.in_features), self.quantized_weight,
                          self.weight_scale, self.weight_column_sum, self.bias, out=self.decode_output)
            return output.view(*input.shape[:-1], self.out_features)
        return super().forward(input)


class FusedStaticOperator(MQuantOperator):
    def forward_parts(self, input):
        if self.fused_decode_enabled and input.numel() == self.in_features:
            from .kernels import hadamard_power2, hadamard_mix
            value = input.reshape(1, self.in_features)
            self.stats.calls += 1
            self.stats.rows += 1
            linear = self.linear
            if self.hadamard_matrix is not None and self.fuse_hadamard:
                output = hadamard_gemv(value, self.hadamard_matrix, self.activation_scale,
                    linear.quantized_weight, linear.weight_scale, linear.weight_column_sum,
                    linear.bias, self.decode_output, self.decode_codes, self.decode_row_sum)
            else:
                if self.hadamard_matrix is not None:
                    value = hadamard_mix(hadamard_power2(value,self.hadamard_groups),self.hadamard_matrix)
                output = gemv(value, linear.quantized_weight, linear.weight_scale,
                              linear.weight_column_sum, linear.bias, self.activation_scale,
                              out=self.decode_output)
            if self.check_finite:
                self._finite_checks.append(torch.isfinite(output).all())
            return tuple(part.view(*input.shape[:-1], part.shape[-1])
                         for part in output.split(self.split_sizes, dim=-1))
        return super().forward_parts(input)


def install_fused_decode(model, runtime=None):
    from .fused_masquant_decode_runtime import convert_operator
    extension()  # Compile and load outside measured generation.
    count = 0
    for module in model.modules():
        if convert_operator(module):
            count += 1
            continue
        if type(module) is Track5AffineW8A8Linear:
            module.__class__ = FusedDynamicLinear
        elif type(module) is MQuantOperator:
            module.__class__ = FusedStaticOperator
        else:
            continue
        weight = module.quantized_weight if isinstance(module, FusedDynamicLinear) else module.linear.quantized_weight
        module.register_buffer("decode_output", torch.empty((1, module.out_features), device=weight.device, dtype=torch.bfloat16), persistent=False)
        module.fused_decode_enabled = True
        if isinstance(module, FusedStaticOperator):
            # The fully fused Hadamard/quant CTA is bit-exact but measured
            # 94 us vs 53 us for the parallel two-stage Hadamard + fused GEMV.
            module.fuse_hadamard = False
            if module.hadamard_matrix is not None:
                module.register_buffer("decode_codes", torch.empty((1,module.in_features),device=weight.device,dtype=torch.int8),persistent=False)
                module.register_buffer("decode_row_sum", torch.empty((1,),device=weight.device,dtype=torch.int32),persistent=False)
        count += 1
    if count != 144:
        raise AssertionError(f"expected 144 fused operators, got {count}")


def set_fused_decode(model, enabled):
    from .fused_masquant_decode_runtime import FusedMASQuantCMCOperator, FusedMASQuantSplitOperator
    for module in model.modules():
        if isinstance(module, (FusedDynamicLinear, FusedStaticOperator,
                               FusedMASQuantCMCOperator, FusedMASQuantSplitOperator)):
            module.fused_decode_enabled = enabled
