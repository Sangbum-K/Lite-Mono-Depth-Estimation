# Environment

- `server_info.md`: GPU, driver, CUDA, OS, Python, PyTorch 버전
- `requirements-lock.txt`: 실험에 사용한 가상환경의 `pip freeze` 결과

설치 예: `python3.11 -m venv .venv && .venv/bin/pip install -r environment/requirements-lock.txt`
(PyTorch는 CUDA 12.8 wheel index에서 설치: `--extra-index-url https://download.pytorch.org/whl/cu128`)
