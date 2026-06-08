"""편의용 진입점: 전체 벤치마크 파이프라인을 실행한다.

`uv run python scripts/run_benchmark.py` 와 동일한 동작.
"""

from scripts.run_benchmark import main

if __name__ == "__main__":
    main()
