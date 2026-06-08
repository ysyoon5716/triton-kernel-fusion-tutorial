"""matplotlib 기반 벤치마크 그래프 생성.

hidden(N)을 x축으로, 고정 행 수(PLOT_FIXED_ROWS)에서의 세 방식 latency·peak
memory를 비교하는 라인 그래프를 PNG로 저장한다.
"""

from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless 환경용 백엔드
import matplotlib.pyplot as plt  # noqa: E402

from triton_kernel_fusion.benchmark import (  # noqa: E402
    METHOD_ORDER,
    PLOT_FIXED_ROWS,
    BenchResult,
)

# 방식별 막대 색상 (line plot 겹침 문제를 피해 grouped bar로 표시)
_COLORS = {
    "PyTorch Eager": "#1f77b4",
    "torch.compile": "#ff7f0e",
    "Triton Fused": "#2ca02c",
}


def _series(results: list[BenchResult], rows: int):
    """고정 행 수에서 method별 (hiddens, latency, mem) 시리즈를 추출한다."""
    by_method: dict[str, list[BenchResult]] = {m: [] for m in METHOD_ORDER}
    for r in results:
        if r.M == rows and r.method in by_method:
            by_method[r.method].append(r)
    for m in by_method:
        by_method[m].sort(key=lambda r: r.N)
    return by_method


def _plot_metric(by_method, metric: str, ylabel: str, title: str, path: str) -> None:
    """hidden 크기별 grouped bar chart. 방식마다 막대를 나란히 배치해
    line plot에서 곡선이 겹쳐 안 보이던 문제를 해소한다."""
    # x축 그룹: hidden 크기 (아무 method에서나 동일하게 추출)
    hiddens = sorted({r.N for items in by_method.values() for r in items})
    if not hiddens:
        return
    x = np.arange(len(hiddens))
    methods = [m for m in METHOD_ORDER if by_method[m]]
    n = len(methods)
    width = 0.8 / n  # 그룹 내 막대 폭

    plt.figure(figsize=(9, 5.5))
    for i, method in enumerate(methods):
        lookup = {r.N: getattr(r, metric) for r in by_method[method]}
        ys = [lookup.get(h, 0.0) for h in hiddens]
        offset = (i - (n - 1) / 2) * width
        bars = plt.bar(x + offset, ys, width, label=method, color=_COLORS.get(method))
        plt.bar_label(bars, fmt="%.3g", padding=2, fontsize=8)

    plt.xlabel("Hidden size (N)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(x, [str(h) for h in hiddens])
    plt.grid(True, axis="y", ls="--", alpha=0.4)
    plt.legend()
    plt.margins(y=0.12)  # bar_label 라벨이 잘리지 않도록 여백 확보
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_results(
    results: list[BenchResult],
    rows: int = PLOT_FIXED_ROWS,
    latency_path: str = "results/latency.png",
    memory_path: str = "results/memory.png",
) -> tuple[str, str]:
    """latency / memory 그래프를 저장하고 경로를 반환한다."""
    by_method = _series(results, rows)
    dtype = next((r.dtype for r in results if r.M == rows), "fp16")

    _plot_metric(
        by_method, "latency_ms", "Latency (ms)",
        f"Fused LayerNorm+GELU forward latency (M={rows}, {dtype})",
        latency_path,
    )
    _plot_metric(
        by_method, "peak_mem_mb", "Peak memory (MB)",
        f"Fused LayerNorm+GELU forward peak memory (M={rows}, {dtype})",
        memory_path,
    )
    return latency_path, memory_path
