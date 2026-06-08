# Triton Kernel Fusion — Fused LayerNorm + GELU

Transformer에서 자주 쓰이는 **LayerNorm + GELU(tanh 근사)** forward 연산을
하나의 **Triton 커널로 융합**하고, PyTorch **Eager** / **torch.compile** / **직접 작성한
Triton 융합 커널**의 속도·메모리를 비교 분석하는 프로젝트.

핵심 포인트: Triton의 **블록 단위 프로그래밍(block-level programming)** 과
**메모리 결합(memory coalescing)** 을 활용한 memory-bound 연산 최적화.

## 요구 사항
- NVIDIA GPU (CUDA) — Triton 커널은 GPU에서만 실행됨
- Python ≥ 3.12, [uv](https://docs.astral.sh/uv/)

## 설치
```bash
uv sync
```
`torch`, `triton`, `matplotlib`, `numpy`, `tabulate`가 설치된다.

## 실행
전체 벤치마크(콘솔 표 + 그래프 + 리포트)를 한 번에:
```bash
uv run python scripts/run_benchmark.py
```
산출물:
- 콘솔: 속도·메모리 비교 표
- `results/latency.png` — hidden 크기별 latency 그래프
- `results/memory.png` — hidden 크기별 peak memory 그래프
- `results/report.md` — 측정 결과 + 분석 리포트

## 정확성 테스트
```bash
uv run pytest -q
```
여러 shape·dtype(fp16/fp32)에서 Triton 출력이 PyTorch 레퍼런스와 일치하는지 검증한다.

## 구조
```
src/triton_kernel_fusion/
  kernel.py      # Triton 융합 LayerNorm+GELU forward 커널 + 래퍼
  reference.py   # PyTorch Eager / torch.compile 레퍼런스
  benchmark.py   # latency / peak memory 측정 + 콘솔 표
  plotting.py    # matplotlib 그래프 생성
  report.py      # Markdown 리포트 생성
scripts/run_benchmark.py  # 일괄 실행 엔트리포인트
tests/test_correctness.py # 수치 정확성 pytest
results/                  # 산출물(PNG, report.md)
```

## 커널 설계 요약
- **1-program-per-row**: 입력을 `(M, N)`로 보고 한 행(토큰의 hidden 벡터)을 한
  프로그램이 처리. mean/var reduction이 프로그램 내부에 닫혀 동기화 불필요.
- **메모리 결합**: row-major 연속 메모리를 `tl.arange`로 한 번에 로드/스토어해
  워프 접근을 인접 주소로 묶음(coalesced) → HBM 대역폭 활용 극대화.
- **융합**: 정규화 → affine → GELU 를 SRAM/레지스터에서 연속 수행, 결과만 1회
  HBM에 기록 → 중간 텐서 제거로 메모리·트래픽 절감.
- **활성화**: GELU tanh 근사 `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`,
  PyTorch `approximate="tanh"`와 동일식.
