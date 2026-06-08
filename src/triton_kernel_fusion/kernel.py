"""Triton fused LayerNorm + GELU(tanh) forward 커널.

설계 개요 (블록 단위 프로그래밍 모델 / 메모리 결합)
---------------------------------------------------------
입력을 2D (M, N)로 보고 한 행(row)이 곧 LayerNorm 한 단위(transformer의
토큰 하나, hidden 차원 N)이다.

* 1-program-per-row: `tl.program_id(0)`가 행 인덱스가 되어, 각 프로그램이
  하나의 행 전체를 처리한다. 행 안의 reduction(mean/var)이 한 프로그램에
  닫혀 있으므로 program 간 통신·동기화가 필요 없다.

* 메모리 결합(coalescing): 입력은 row-major(contiguous)이므로 한 행의
  원소들은 메모리상 연속이다. `col_offsets = tl.arange(0, BLOCK_SIZE)`로
  연속 주소를 한 번에 로드/스토어하면 워프 내 스레드들의 접근이 인접
  주소로 묶여(coalesced) HBM 대역폭을 최대한 활용한다.

* 융합(fusion): 정규화 → affine(weight·bias) → GELU 를 레지스터/SRAM 위에서
  연속 수행하고 결과만 한 번 HBM에 쓴다. PyTorch eager가 LayerNorm 출력
  텐서를 HBM에 쓰고 GELU가 다시 읽는 왕복(round-trip)을 제거한다.

* 단일 블록 가정: hidden N ≤ BLOCK_SIZE(다음 2의 거듭제곱). 일반적인
  transformer hidden(≤ 8192)을 단일 블록으로 커버한다.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_layernorm_gelu_kernel(
    x_ptr,            # *입력  (M, N)
    y_ptr,            # *출력  (M, N)
    weight_ptr,       # *(N,)  LayerNorm gamma
    bias_ptr,         # *(N,)  LayerNorm beta
    x_row_stride,     # x의 행 stride (원소 단위)
    y_row_stride,     # y의 행 stride (원소 단위)
    N,                # 열 개수(hidden)
    eps,              # 분모 안정화 상수
    BLOCK_SIZE: tl.constexpr,  # ≥ N 인 2의 거듭제곱
):
    """행 하나에 대한 LayerNorm + GELU(tanh) forward."""
    # --- 이 프로그램이 담당할 행 선택 ---
    row = tl.program_id(0)
    x_row_ptr = x_ptr + row * x_row_stride
    y_row_ptr = y_ptr + row * y_row_stride

    # --- 행 전체를 연속 주소로 한 번에 로드 (coalesced) ---
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < N
    # 평균/분산 계산은 fp32 누적으로 수치 안정성 확보 (입력이 fp16이어도)
    x = tl.load(x_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    # --- LayerNorm 통계 (행 내 reduction) ---
    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    x_norm = x_centered * rstd

    # --- affine 변환 (weight·bias) ---
    weight = tl.load(weight_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    x_affine = x_norm * weight + bias

    # --- GELU (tanh 근사): 0.5*x*(1 + tanh(√(2/π)*(x + 0.044715*x³))) ---
    kappa = 0.7978845608028654  # sqrt(2/pi)
    inner = kappa * (x_affine + 0.044715 * x_affine * x_affine * x_affine)
    gelu = 0.5 * x_affine * (1.0 + tanh(inner))

    # --- 결과만 한 번 HBM에 store (출력 dtype으로 캐스팅) ---
    tl.store(y_row_ptr + col_offsets, gelu.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def tanh(x):
    """tl.tanh 안정 래퍼: exp 기반 항등식으로 계산."""
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _pick_num_warps(block_size: int) -> int:
    """BLOCK_SIZE에 맞춰 워프 수 선택 (큰 행일수록 워프 늘려 병렬도 확보)."""
    if block_size <= 512:
        return 2
    if block_size <= 2048:
        return 4
    if block_size <= 4096:
        return 8
    return 16


def fused_layernorm_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused LayerNorm + GELU(tanh) forward (Triton).

    마지막 차원(N=hidden)에 대해 LayerNorm을 적용하고 affine 후 GELU(tanh)를
    수행한다. 입력의 선행 차원은 모두 행(M)으로 평탄화하여 처리한다.

    Args:
        x: (..., N) CUDA 텐서 (fp16/fp32). 마지막 차원이 정규화 축.
        weight: (N,) gamma.
        bias: (N,) beta.
        eps: 분모 안정화 상수.

    Returns:
        x와 동일 shape/dtype의 출력 텐서.
    """
    assert x.is_cuda, "Triton 커널은 CUDA 텐서에서만 동작한다"
    assert weight.shape == bias.shape == (x.shape[-1],), "weight/bias는 (N,)이어야 한다"

    N = x.shape[-1]
    x_2d = x.reshape(-1, N)
    x_2d = x_2d.contiguous()  # 행 단위 coalesced 접근 보장
    M = x_2d.shape[0]

    out = torch.empty_like(x_2d)

    BLOCK_SIZE = _next_power_of_2(N)
    # hidden이 단일 블록을 초과하면 본 구현 범위를 벗어난다 (작업 범위: ≤8192).
    assert BLOCK_SIZE <= 16384, f"N={N}이 단일 블록 한계를 초과한다"
    num_warps = _pick_num_warps(BLOCK_SIZE)

    weight_c = weight.contiguous()
    bias_c = bias.contiguous()

    grid = (M,)
    _fused_layernorm_gelu_kernel[grid](
        x_2d,
        out,
        weight_c,
        bias_c,
        x_2d.stride(0),
        out.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return out.reshape(x.shape)
