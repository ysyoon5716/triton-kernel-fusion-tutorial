"""벤치마크 하니스: Eager / torch.compile / Triton 융합 커널 비교.

측정 항목
---------
* latency(ms): `triton.testing.do_bench`의 중앙값(median). 충분한 warmup으로
  steady-state를 측정하며, torch.compile의 첫 호출 컴파일 비용은 별도 warmup으로 제외.
* peak memory(MB): 해당 연산이 추가로 점유한 최대 메모리. 입력 텐서를 기준선으로
  두고 `reset_peak_memory_stats` 이후의 `max_memory_allocated` 증분을 측정한다.
  → 융합 커널이 중간 정규화 텐서를 만들지 않아 메모리를 절약함을 정량화한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton

from triton_kernel_fusion.kernel import fused_layernorm_gelu
from triton_kernel_fusion.reference import (
    eager_layernorm_gelu,
    make_compiled_layernorm_gelu,
)

# 대표 Transformer shape: 행 M(=batch*seq), hidden N
DEFAULT_ROWS = [2048, 4096, 8192]
DEFAULT_HIDDENS = [1024, 2048, 4096, 8192]
DEFAULT_DTYPE = torch.float16

# 플롯에서 hidden을 변화시킬 때 고정하는 대표 행 수
PLOT_FIXED_ROWS = 4096

METHOD_EAGER = "PyTorch Eager"
METHOD_COMPILE = "torch.compile"
METHOD_TRITON = "Triton Fused"
METHOD_ORDER = [METHOD_EAGER, METHOD_COMPILE, METHOD_TRITON]


@dataclass
class BenchResult:
    M: int
    N: int
    dtype: str
    method: str
    latency_ms: float
    peak_mem_mb: float
    speedup_vs_eager: float = 1.0
    mem_ratio_vs_eager: float = 1.0


def _warmup(fn, x, w, b, n=5) -> None:
    """측정 전 명시적 warmup. torch.compile의 shape별 재컴파일 비용을
    do_bench 추정 단계에서 배제하기 위함."""
    for _ in range(n):
        fn(x, w, b)
    torch.cuda.synchronize()


def _latency_ms(fn, x, w, b) -> float:
    """do_bench 중앙값(ms). 호출 전 warmup으로 컴파일 비용 제외."""
    _warmup(fn, x, w, b)
    return float(triton.testing.do_bench(lambda: fn(x, w, b), warmup=25, rep=100))


def _peak_mem_mb(fn, x, w, b) -> float:
    """연산이 추가로 점유한 peak memory(MB) 증분."""
    _warmup(fn, x, w, b)  # compile / 할당자 안정화
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn(x, w, b)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return (peak - base) / (1024 ** 2)


def _build_methods():
    """이름→함수 매핑. torch.compile은 한 번만 생성해 재사용(shape별 재컴파일은 정상)."""
    compiled = make_compiled_layernorm_gelu()
    return {
        METHOD_EAGER: eager_layernorm_gelu,
        METHOD_COMPILE: compiled,
        METHOD_TRITON: fused_layernorm_gelu,
    }


def run_benchmarks(
    rows=DEFAULT_ROWS,
    hiddens=DEFAULT_HIDDENS,
    dtype=DEFAULT_DTYPE,
    device="cuda",
    seed=0,
) -> list[BenchResult]:
    """(M, N) 그리드 전반에 대해 세 방식의 latency·peak memory를 측정한다."""
    torch.manual_seed(seed)
    methods = _build_methods()
    results: list[BenchResult] = []

    for M in rows:
        for N in hiddens:
            x = torch.randn(M, N, device=device, dtype=dtype)
            w = torch.randn(N, device=device, dtype=dtype)
            b = torch.randn(N, device=device, dtype=dtype)

            row_results: dict[str, BenchResult] = {}
            for name in METHOD_ORDER:
                fn = methods[name]
                lat = _latency_ms(fn, x, w, b)
                mem = _peak_mem_mb(fn, x, w, b)
                row_results[name] = BenchResult(
                    M=M, N=N, dtype=str(dtype).replace("torch.", ""),
                    method=name, latency_ms=lat, peak_mem_mb=mem,
                )

            # eager 기준 상대 지표 채우기
            eager = row_results[METHOD_EAGER]
            for name in METHOD_ORDER:
                r = row_results[name]
                r.speedup_vs_eager = eager.latency_ms / r.latency_ms if r.latency_ms else float("nan")
                r.mem_ratio_vs_eager = r.peak_mem_mb / eager.peak_mem_mb if eager.peak_mem_mb else float("nan")
                results.append(r)

            del x, w, b
            torch.cuda.empty_cache()

    return results


def print_table(results: list[BenchResult]) -> str:
    """결과를 콘솔 표로 출력하고 동일 텍스트를 반환한다."""
    from tabulate import tabulate

    headers = [
        "Shape (M×N)", "dtype", "Method",
        "Latency (ms)", "Speedup", "Peak Mem (MB)", "Mem vs Eager",
    ]
    table = []
    for r in results:
        table.append([
            f"{r.M}×{r.N}",
            r.dtype,
            r.method,
            f"{r.latency_ms:.4f}",
            f"{r.speedup_vs_eager:.2f}×",
            f"{r.peak_mem_mb:.1f}",
            f"{r.mem_ratio_vs_eager:.2f}×",
        ])
    text = tabulate(table, headers=headers, tablefmt="github")
    print(text)
    return text


if __name__ == "__main__":
    res = run_benchmarks()
    print_table(res)
