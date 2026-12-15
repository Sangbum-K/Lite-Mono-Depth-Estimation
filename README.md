# Improving Lite-Mono via Boundary-Band Distillation (BBD)

경량 자기지도 단안 깊이 추정 모델 **Lite-Mono (CVPR 2023)**를 KITTI Eigen-Zhou split에서 재현하고, 주요 한계인 깊이 경계 번짐(edge fattening)을 분석·개선한 프로젝트입니다.

## 핵심 요약
- **문제 분석:** Decoder 구조(3종)와 smoothness loss(2종)를 바꾼 자기지도 내부 수정 후보는 모두 경계 번짐을 줄이지 못했으며, photometric loss가 경계 바로 옆 배경(1–2px)에서 물체·배경 깊이를 구분하지 못함을 확인했습니다.
- **개선 방법 (BBD):** 지도학습 모델 **Depth Pro 2-S (24.3M)**를 학습 전에 한 번만 실행하는 offline teacher로 두고, teacher 경계 주변 `±4px`(모델 해상도 640×192 기준, 전체의 약 21%) 영역 안에서만 `scale·shift` 정규화된 깊이 구조(`L_ssi + α L_grad`, `λ = 0.033`)를 증류합니다.
- **추론 비용:** 추론 모델 구조·파라미터(`3.07M`, `5.03 GMACs`, GPU `3.59ms` / CPU `51.5ms`)는 baseline과 완전히 동일합니다.
- **30 epoch 결과 (KITTI Eigen test 697장):**
  - `AbsRel`: `0.107 → 0.099` (`−8%`), `SqRel`: `0.821 → 0.643` (`−22%`), `RMSE`: `4.608 → 4.318` (`−6%`)
  - `경계 정확률(≤4px)`: `25.4% → 39.7%`, `배경 쪽 번짐`: `27.7% → 18.7%`

## 폴더 구조
- `vendor/Lite-Mono/` — Lite-Mono 공식 코드 기반(BBD 손실·마스크·teacher 로딩·pilot 옵션 추가; 수정 내역은 [CHANGES.md](CHANGES.md) 참고)
- `scripts/` — 학습·평가·예비 실험 실행 스크립트 (`train_baseline.sh`, `eval_eigen.sh`, `run_pilots.sh`, `fetch_improved_gt.py` 등)
- `analysis/` — 실패 분석, photometric loss 분석, teacher label 생성, `λ` 측정, improved GT 평가, 장면 유형·오류 전달 분석 및 그림 생성 스크립트
- `configs/` — 데이터·사전학습 가중치·출력 경로 설정 예시 (`paths.env.example`)
- `experiments/` — 전체 실험 기록 (`EXPERIMENT_LOG.md`)
- `reports/` — Proposal / Intermediate / Final 보고서 초안 및 빌드 스크립트

## 실행 방법

### 1. 환경 및 경로 설정
- 테스트 환경: RTX 5070 12GB, PyTorch 2.11 (CUDA), Python `.venv`
- `configs/paths.env.example`을 `configs/paths.env`로 복사해 `KITTI_ROOT`, `PRETRAINED_ROOT`, `OUTPUT_ROOT`를 설정합니다.
- KITTI raw (Eigen-Zhou train 39,810장 / val 4,424장, Eigen test 697장)와 Lite-Mono ImageNet 사전학습 가중치(`lite-mono-pretrain.pth`)를 준비합니다.

```bash
cp configs/paths.env.example configs/paths.env
python3 scripts/check_split_files.py
```

### 2. Baseline 학습 및 평가 (30 epoch)
```bash
bash scripts/train_baseline.sh baseline_run1
bash scripts/eval_eigen.sh "$OUTPUT_ROOT/baseline_run1/models/weights_29" "$OUTPUT_ROOT/baseline_run1/eval_e30.log"
```

### 3. Offline Teacher Label 생성 및 BBD 학습
```bash
# 1) 학습 데이터(eigen_zhou/train)에 대해 Depth Pro 2-S offline pseudo-label 생성 (test 미사용)
.venv/bin/python analysis/make_teacher_labels.py --model s --split eigen_zhou --subset train

# 2) BBD 및 대조군(자기 teacher, 위치 섞기, 5-epoch 예비 실험 등) 실행
bash scripts/run_pilots.sh
```

### 4. 주요 분석 및 평가 스크립트
```bash
# λ 자동 측정 (baseline ep30, train 50 batch)
.venv/bin/python analysis/distill_lambda.py

# KITTI improved GT (652장) 보조 평가
.venv/bin/python analysis/eval_improved_gt.py

# 모델 파라미터·MACs·추론 속도 측정
.venv/bin/python analysis/model_cost.py

# 최종 보고서 DOCX 빌드
python3 reports/final_src/build_final.py
```

## 참고 문서
- [코드 수정 이력](CHANGES.md)
- [실험 로그](experiments/EXPERIMENT_LOG.md)
- [과제 안내](HW2.pdf)
