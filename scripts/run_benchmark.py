"""Fused LayerNorm + GELU 벤치마크 일괄 실행 엔트리포인트.

벤치마크 → 콘솔 표 → 그래프(PNG) → Markdown 리포트까지 한 번에 수행한다.

사용법:
    uv run python scripts/run_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

# src 레이아웃을 직접 실행할 때도 import 가능하도록 경로 보강 (editable 설치 시엔 불필요)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from triton_kernel_fusion.benchmark import (  # noqa: E402
    DEFAULT_DTYPE,
    DEFAULT_HIDDENS,
    DEFAULT_ROWS,
    PLOT_FIXED_ROWS,
    print_table,
    run_benchmarks,
)
from triton_kernel_fusion.plotting import plot_results  # noqa: E402
from triton_kernel_fusion.report import generate_report  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU가 필요합니다 (Triton 커널은 GPU 전용).")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"dtype: {DEFAULT_DTYPE} | rows(M): {DEFAULT_ROWS} | hiddens(N): {DEFAULT_HIDDENS}\n")

    print("벤치마크 실행 중 (Eager / torch.compile / Triton)...\n")
    results = run_benchmarks(
        rows=DEFAULT_ROWS, hiddens=DEFAULT_HIDDENS, dtype=DEFAULT_DTYPE
    )

    print_table(results)

    RESULTS_DIR.mkdir(exist_ok=True)
    latency_path = RESULTS_DIR / "latency.png"
    memory_path = RESULTS_DIR / "memory.png"
    plot_results(
        results,
        rows=PLOT_FIXED_ROWS,
        latency_path=str(latency_path),
        memory_path=str(memory_path),
    )

    report_path = RESULTS_DIR / "report.md"
    # report.md 기준 상대 경로로 그래프 링크 (같은 results/ 디렉터리)
    generate_report(
        results,
        latency_png="latency.png",
        memory_png="memory.png",
        path=str(report_path),
    )

    print("\n생성된 결과물:")
    print(f"  - 콘솔 표 (위 출력)")
    print(f"  - {latency_path}")
    print(f"  - {memory_path}")
    print(f"  - {report_path}")


if __name__ == "__main__":
    main()
