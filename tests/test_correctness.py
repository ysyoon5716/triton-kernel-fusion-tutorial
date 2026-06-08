"""Triton 융합 커널의 수치 정확성 검증.

Eager 레퍼런스(F.layer_norm + F.gelu(tanh))를 기준으로 여러 shape·dtype에서
출력이 일치하는지 확인한다. dtype별로 tolerance를 차등 적용한다.
"""

from __future__ import annotations

import pytest
import torch

from triton_kernel_fusion import eager_layernorm_gelu, fused_layernorm_gelu

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="Triton 커널은 CUDA가 필요하다")

# (M, N) 대표 shape: 작은 행/큰 hidden, 큰 행/작은 hidden, 비-2의거듭제곱 hidden 포함
SHAPES = [
    (1, 1024),       # 단일 행
    (128, 768),      # 비-2의거듭제곱 hidden (BLOCK_SIZE 마스킹 경로)
    (512, 1024),
    (2048, 2048),
    (1024, 4096),
    (256, 8192),     # 단일 블록 상한 부근
    (333, 1000),     # 비정렬 M, N 동시
]

DTYPES = [torch.float32, torch.float16]


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float16:
        return 2e-2, 2e-3  # atol, rtol (fp16 완화)
    return 1e-4, 1e-4      # fp32 엄격


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_eager_reference(shape, dtype):
    M, N = shape
    torch.manual_seed(M * 31 + N)
    x = torch.randn(M, N, device="cuda", dtype=dtype)
    weight = torch.randn(N, device="cuda", dtype=dtype)
    bias = torch.randn(N, device="cuda", dtype=dtype)

    out = fused_layernorm_gelu(x, weight, bias)
    ref = eager_layernorm_gelu(x, weight, bias)

    assert out.shape == x.shape
    assert out.dtype == x.dtype
    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


def test_preserves_leading_dims():
    """3D (batch, seq, hidden) 입력의 선행 차원이 보존되는지 확인."""
    torch.manual_seed(0)
    x = torch.randn(8, 50, 1024, device="cuda", dtype=torch.float32)
    weight = torch.randn(1024, device="cuda")
    bias = torch.randn(1024, device="cuda")

    out = fused_layernorm_gelu(x, weight, bias)
    ref = eager_layernorm_gelu(x, weight, bias)

    assert out.shape == (8, 50, 1024)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_handles_non_contiguous_input():
    """비연속(transpose 등) 입력도 contiguous 처리 후 올바른 결과를 내는지 확인."""
    torch.manual_seed(1)
    base = torch.randn(1024, 512, device="cuda", dtype=torch.float32)
    x = base.t()  # (512, 1024), non-contiguous
    assert not x.is_contiguous()
    N = x.shape[-1]
    weight = torch.randn(N, device="cuda")
    bias = torch.randn(N, device="cuda")

    out = fused_layernorm_gelu(x, weight, bias)
    ref = eager_layernorm_gelu(x, weight, bias)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
