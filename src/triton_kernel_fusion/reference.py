"""PyTorch 레퍼런스 구현 (Eager / torch.compile).

Triton 융합 커널과 동일한 수식을 PyTorch 기본 연산으로 표현한다.
- LayerNorm: 마지막 차원(hidden) 기준 정규화 + affine(weight·bias)
- 활성화: GELU tanh 근사 (`approximate="tanh"`) — Triton 커널과 동일 공식

세 가지 비교 대상 중 둘(Eager, torch.compile)을 여기서 제공한다.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def eager_layernorm_gelu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """PyTorch Eager 모드: LayerNorm 후 GELU(tanh 근사).

    두 개의 분리된 연산으로 실행되어 중간 정규화 결과 텐서를 HBM에
    한 번 쓰고 다시 읽는다(GELU 입력). 융합 커널과의 메모리 트래픽 차이를
    드러내는 기준선이다.

    Args:
        x: (..., N) 입력. 마지막 차원(N=hidden)에 대해 정규화한다.
        weight: (N,) LayerNorm scale(gamma).
        bias: (N,) LayerNorm shift(beta).
        eps: 분모 안정화 상수.

    Returns:
        x와 동일 shape/dtype의 출력 텐서.
    """
    normalized_shape = (x.shape[-1],)
    normed = F.layer_norm(x, normalized_shape, weight=weight, bias=bias, eps=eps)
    return F.gelu(normed, approximate="tanh")


def make_compiled_layernorm_gelu(
    mode: str = "max-autotune-no-cudagraphs",
):
    """`torch.compile`로 감싼 LayerNorm+GELU 함수를 반환한다.

    반환된 함수의 **첫 호출은 컴파일을 트리거**하므로, 벤치마크 timing 전에
    반드시 동일 입력으로 warmup 호출을 해 컴파일 비용을 제외해야 한다.

    Args:
        mode: torch.compile 모드. 기본값은 cudagraphs 없이 autotune을 수행하여
            peak-memory 측정이 cudagraph 풀에 의해 왜곡되지 않도록 한다.

    Returns:
        eager_layernorm_gelu와 동일 시그니처의 컴파일된 callable.
    """
    return torch.compile(eager_layernorm_gelu, mode=mode)
