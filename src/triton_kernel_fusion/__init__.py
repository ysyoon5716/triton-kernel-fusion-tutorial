"""Fused LayerNorm + GELU(tanh) Triton kernel package.

추론(forward) 전용 융합 커널과 PyTorch 레퍼런스(Eager / torch.compile),
벤치마크·그래프·리포트 생성 유틸리티를 제공한다.
"""

from triton_kernel_fusion.kernel import fused_layernorm_gelu
from triton_kernel_fusion.reference import eager_layernorm_gelu, make_compiled_layernorm_gelu

__all__ = [
    "fused_layernorm_gelu",
    "eager_layernorm_gelu",
    "make_compiled_layernorm_gelu",
]
