# 실험 환경 (모든 학습·평가 공통)

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070, 12 GB (학습 중 사용량 약 8.4 GB) |
| Driver / CUDA | 580.178.04 / CUDA 12.8 |
| OS | Ubuntu 24.04.4 LTS |
| Python | 3.11.15 |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |

전체 패키지 버전은 `requirements-lock.txt`(`pip freeze`)에 있다. 공식 Lite-Mono 코드와 다른 점은 `../CHANGES.md`와 `../vendor/changes_from_upstream.patch`에 있다.
