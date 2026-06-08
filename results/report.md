# Fused LayerNorm + GELU(tanh) — 성능 비교 리포트

Transformer에서 자주 쓰이는 **LayerNorm + GELU(tanh 근사)** forward 연산을
단일 Triton 커널로 융합하고, PyTorch **Eager** / **torch.compile** / **Triton 융합 커널**의
속도와 메모리를 비교한다.

- **GPU**: NVIDIA A100-SXM4-40GB
- **dtype**: float16
- **활성화**: GELU tanh 근사 `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`
- **범위**: forward(추론) 전용
- **비교 대상**: PyTorch Eager / torch.compile / 직접 작성한 Triton 융합 커널

## 요약

- Triton 융합 커널은 Eager 대비 **평균 1.98×** 속도
  (최소 1.60× ~ 최대 2.45×, 총 12개 구성).
- Triton 융합 커널의 peak memory는 Eager 대비 **평균 0.50×**
  (중간 정규화 텐서를 만들지 않아 메모리 절약).

## 측정 결과

| Shape (M×N) | dtype | Method | Latency (ms) | Speedup | Peak Mem (MB) | Mem vs Eager |
|---|---|---|---|---|---|---|
| 2048×1024 | float16 | PyTorch Eager | 0.0306 | 1.00× | 8.0 | 1.00× |
| 2048×1024 | float16 | torch.compile | 0.0199 | 1.53× | 4.0 | 0.50× |
| 2048×1024 | float16 | Triton Fused | 0.0184 | 1.67× | 4.0 | 0.50× |
| 2048×2048 | float16 | PyTorch Eager | 0.0387 | 1.00× | 16.0 | 1.00× |
| 2048×2048 | float16 | torch.compile | 0.0506 | 0.76× | 8.0 | 0.50× |
| 2048×2048 | float16 | Triton Fused | 0.0241 | 1.60× | 8.0 | 0.50× |
| 2048×4096 | float16 | PyTorch Eager | 0.0672 | 1.00× | 32.0 | 1.00× |
| 2048×4096 | float16 | torch.compile | 0.0715 | 0.94× | 16.0 | 0.50× |
| 2048×4096 | float16 | Triton Fused | 0.0357 | 1.88× | 16.0 | 0.50× |
| 2048×8192 | float16 | PyTorch Eager | 0.1462 | 1.00× | 64.0 | 1.00× |
| 2048×8192 | float16 | torch.compile | 0.1317 | 1.11× | 32.0 | 0.50× |
| 2048×8192 | float16 | Triton Fused | 0.0620 | 2.36× | 32.0 | 0.50× |
| 4096×1024 | float16 | PyTorch Eager | 0.0370 | 1.00× | 16.0 | 1.00× |
| 4096×1024 | float16 | torch.compile | 0.0501 | 0.74× | 8.0 | 0.50× |
| 4096×1024 | float16 | Triton Fused | 0.0222 | 1.67× | 8.0 | 0.50× |
| 4096×2048 | float16 | PyTorch Eager | 0.0628 | 1.00× | 32.0 | 1.00× |
| 4096×2048 | float16 | torch.compile | 0.0686 | 0.91× | 16.0 | 0.50× |
| 4096×2048 | float16 | Triton Fused | 0.0352 | 1.78× | 16.0 | 0.50× |
| 4096×4096 | float16 | PyTorch Eager | 0.1233 | 1.00× | 64.0 | 1.00× |
| 4096×4096 | float16 | torch.compile | 0.1253 | 0.98× | 32.0 | 0.50× |
| 4096×4096 | float16 | Triton Fused | 0.0601 | 2.05× | 32.0 | 0.50× |
| 4096×8192 | float16 | PyTorch Eager | 0.2652 | 1.00× | 128.0 | 1.00× |
| 4096×8192 | float16 | torch.compile | 0.2317 | 1.14× | 64.0 | 0.50× |
| 4096×8192 | float16 | Triton Fused | 0.1112 | 2.38× | 64.0 | 0.50× |
| 8192×1024 | float16 | PyTorch Eager | 0.0652 | 1.00× | 32.0 | 1.00× |
| 8192×1024 | float16 | torch.compile | 0.0724 | 0.90× | 16.0 | 0.50× |
| 8192×1024 | float16 | Triton Fused | 0.0353 | 1.85× | 16.0 | 0.50× |
| 8192×2048 | float16 | PyTorch Eager | 0.1214 | 1.00× | 64.0 | 1.00× |
| 8192×2048 | float16 | torch.compile | 0.1257 | 0.97× | 32.0 | 0.50× |
| 8192×2048 | float16 | Triton Fused | 0.0599 | 2.03× | 32.0 | 0.50× |
| 8192×4096 | float16 | PyTorch Eager | 0.2276 | 1.00× | 128.0 | 1.00× |
| 8192×4096 | float16 | torch.compile | 0.2404 | 0.95× | 64.0 | 0.50× |
| 8192×4096 | float16 | Triton Fused | 0.1090 | 2.09× | 64.0 | 0.50× |
| 8192×8192 | float16 | PyTorch Eager | 0.5131 | 1.00× | 256.0 | 1.00× |
| 8192×8192 | float16 | torch.compile | 0.4520 | 1.13× | 128.0 | 0.50× |
| 8192×8192 | float16 | Triton Fused | 0.2093 | 2.45× | 128.0 | 0.50× |

> Speedup·Mem ratio는 동일 shape의 PyTorch Eager 대비 상대값이다.
> Speedup > 1 이면 더 빠름, Mem ratio < 1 이면 메모리 절약.

## 그래프

![Latency](latency.png)

![Peak memory](memory.png)

## 분석

### 1. 커널 융합(fusion)으로 인한 메모리 트래픽 절감
PyTorch Eager는 `layer_norm`과 `gelu`를 **별도 커널**로 실행한다. LayerNorm의
출력 텐서를 HBM(글로벌 메모리)에 쓰고, GELU가 이를 다시 읽는 **왕복(round-trip)**이
발생한다. 이 연산은 연산량 대비 메모리 접근이 지배적인 **memory-bound** 연산이므로,
이 왕복이 곧 성능 병목이다.

융합 커널은 정규화 → affine(weight·bias) → GELU 를 **레지스터/SRAM 위에서 연속
수행**하고 결과만 한 번 HBM에 쓴다. 입력 1회 읽기 + 출력 1회 쓰기로 메모리
트래픽이 줄어 속도가 향상된다. 측정에서 Eager 대비 peak memory가 약 **0.5×**로
줄어든 것은, 융합 커널이 중간 정규화 텐서(≈ 출력과 동일 크기)를 만들지 않기
때문이다.

### 2. 블록 단위 프로그래밍 모델(Block-level programming)
커널은 입력을 2D `(M, N)`로 보고 **한 행(row)을 한 프로그램**이 처리한다
(`tl.program_id(0)` = 행 인덱스). 한 행은 transformer 토큰 하나의 hidden 벡터이며,
LayerNorm의 mean/var reduction이 **한 프로그램 안에 닫혀** program 간 통신·동기화가
필요 없다. hidden 차원 전체를 `BLOCK_SIZE`(N 이상 2의 거듭제곱)로 잡아 단일 블록으로
처리하고, hidden 크기에 따라 `num_warps`를 조절해 병렬도를 확보한다.

### 3. 메모리 결합(Memory coalescing)
입력은 row-major(contiguous)이므로 한 행의 원소들은 메모리상 **연속**이다.
`tl.arange(0, BLOCK_SIZE)`로 연속 주소를 한 번에 로드/스토어하면 워프 내
스레드들의 접근이 인접 주소로 **묶여(coalesced)** HBM 버스트 전송에 맞아떨어진다.
정렬되지 않은/산재된 접근 대비 메모리 대역폭 활용도가 높아져 memory-bound
커널의 처리량이 향상된다. 래퍼에서 입력을 `contiguous()`로 보장해 이 결합 조건을
유지한다.

### 4. torch.compile과의 비교
torch.compile(Inductor)도 두 연산을 융합해 메모리 사용은 융합 커널과 동등(≈0.5×)
수준으로 줄인다. 속도는 구성에 따라 Eager보다 빠르기도, 느리기도 하다. 직접 작성한
Triton 커널은 LayerNorm+GELU라는 특정 패턴에 특화되어 본 측정 구성 전반에서
가장 빠른 결과를 보였다.

## 결론
- LayerNorm+GELU 같은 memory-bound 연산은 **융합**이 핵심이며, 융합만으로도
  중간 텐서 제거에 따른 메모리 절감과 속도 향상을 얻는다.
- Triton의 **블록 단위 프로그래밍**과 **메모리 결합**을 활용하면, 범용
  컴파일러(torch.compile)와 동등하거나 더 나은 성능을 특정 패턴에서 달성할 수 있다.

## 재현 방법
```bash
uv sync
uv run python scripts/run_benchmark.py
```
