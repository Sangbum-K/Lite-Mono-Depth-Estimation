<!-- title2: 재현 및 한계 분석 -->

# 1. Proposal 요약

본 프로젝트는 RGB 영상 한 장에서 픽셀별 깊이를 추정하는 자기지도 단안 깊이 추정을 다룬다. 깊이 추정은 자율주행에서 주변 물체까지의 거리 판단에 쓰이며, 자기지도 방식은 LiDAR 정답 없이 주행 영상만으로 학습할 수 있어 데이터를 확보하는 비용이 낮다. Baseline인 Lite-Mono(CVPR 2023)는 파라미터가 3.1M으로 Monodepth2(14.3M)보다 적으면서도 더 정확하다. 학습·검증에는 KITTI raw의 Eigen-Zhou split(39,810/4,424장)을, 평가에는 Eigen test 697장과 LiDAR 깊이를 사용한다. Eigen-Zhou split은 Eigen test 영상이 속한 주행 장면을 학습에서 제외하고, 카메라가 정지한 프레임을 뺀 split이다. 검증 split은 학습 중 손실을 확인하는 데만 쓰고 checkpoint 선택에는 쓰지 않는다. 평가는 원 논문과 같이 median scaling, 80m 이내, Garg crop 조건에서 진행한다.

Proposal과 달라진 점은 입력 영상을 JPG로 변환하지 않고 원본 PNG를 그대로 사용한 것이다. 공개 checkpoint를 PNG로 평가해도 논문과 같은 수치가 나와 평가에는 영향이 없었고, 학습에서의 차이는 확인하지 않았다.

# 2. Baseline 재현

## 2.1 학습 설정

공식 저장소의 코드와 학습 명령을 사용했으며, batch와 epoch는 코드 기본값(16, 50) 대신 논문 설정(12, 30)으로 지정했다.

<!-- table widths=1500,3106 caption="학습 설정" -->
| 항목 | 설정 |
|---|---|
| 코드 | 공식 저장소 (commit 4874b35) |
| 입력 해상도 | 640 × 192 |
| 입력 영상 | 원본 PNG (논문: JPG) |
| Encoder 초기화 | ImageNet 사전학습 가중치, drop path 0.2 |
| Pose network | ResNet-18 (ImageNet 사전학습), 두 프레임 입력 |
| 학습 프레임 | 대상 프레임과 앞뒤 프레임 (0, −1, +1) |
| Augmentation | Color jitter (밝기·대비·채도 ±0.2, 색조 ±0.1), 좌우 반전, 각각 50% 확률 |
| Batch / Epoch | 12 / 30 |
| Optimizer | AdamW (weight decay 0.01) |
| Learning rate | Depth 1e-4→5e-6, Pose 1e-4→1e-5 (31 epoch 주기 cosine) |
| Loss | Photometric(0.85×SSIM+0.15×L1), min. reprojection, auto-masking, smoothness(가중치 1e-3) |
| Loss scale | Decoder의 3개 scale 출력을 모두 입력 해상도로 키워 계산 |
| Depth 범위 | 0.1–100m |
| 평가 checkpoint | 마지막 epoch (30번째) |
| Seed | 고정하지 않음 (공식 코드와 같음) |

최신 라이브러리에서 실행되도록 Pillow, torchvision, NumPy에서 삭제된 함수만 대체하고, 평가 코드가 PNG 옵션에서도 JPG를 읽는 오류를 수정했다. 학습과 평가의 계산은 바꾸지 않았다.

## 2.2 실험 환경

학습은 RTX 5070 12GB 한 장(PyTorch 2.11, CUDA 12.8)에서 진행했다. GPU 메모리는 약 8.4GB를 사용했고, 30 epoch에 약 9시간이 걸렸다. 모델의 파라미터 수는 3.07M, 연산량은 5.03 GMACs다.

<!-- full -->
<!-- table widths=2938,950,950,950,950,950,950,1000 bold=3 caption="KITTI Eigen test 재현 결과" -->
| 방법 | AbsRel↓ | SqRel↓ | RMSE↓ | RMSE log↓ | δ1↑ | δ2↑ | δ3↑ |
|---|---|---|---|---|---|---|---|
| Lite-Mono 논문 | 0.107 | 0.765 | 4.561 | 0.183 | 0.886 | 0.963 | 0.983 |
| 공개 checkpoint (PNG 영상으로 평가) | 0.107 | 0.766 | 4.560 | 0.183 | 0.886 | 0.963 | 0.983 |
| 재현 (30 epoch) | 0.107 | 0.821 | 4.608 | 0.184 | 0.887 | 0.962 | 0.982 |

<!-- figure fig1_qualitative.png width=full -->
그림 1. 재현한 Lite-Mono의 예측 결과. 왼쪽부터 입력 영상, 예측 disparity, LiDAR 점에서의 AbsRel(방향과 무관한 오차 크기, 파란색 0에서 빨간색 0.5 이상).
<!-- /full -->

## 2.3 정량 결과

AbsRel, RMSE log, δ1~δ3는 논문과 0.001 이내로 일치한다. SqRel(0.821)은 논문보다 약 7%, RMSE(4.608)는 약 1% 높다. SqRel은 큰 오차에 민감해 학습 후반 epoch 사이에서도 0.795~0.867로 변동했으므로, 이 차이가 PNG 입력 때문인지 seed 편차인지는 구분할 수 없다. 같은 평가 코드로 공개 checkpoint를 평가하면 논문 수치가 나오므로 평가 과정의 문제는 아니다.

## 2.4 정성 결과

그림 1은 무작위로 고른 test 영상 세 장의 예측이다. 도로, 차량, 나무 등 장면의 전체 깊이 구조는 대체로 맞게 예측한다. 오차는 도로처럼 평평한 영역에서 작고, 차량과 나무의 윤곽, 먼 건물과 수풀 근처에서 크다.

# 3. 재현에서 확인한 한계

## 3.1 오차 분포

AbsRel이 가장 큰 상위 10% 이미지가 전체 오차에서 차지하는 비율은 약 18%로, 오차가 특정 이미지에 몰려 있지 않다.

LiDAR 점 단위로는 깊이 경계와 거리에 따라 오차를 나누었다. 깊이 경계는 주변 9×9 영역 안에서 깊이가 1.25배 이상 차이 나는 점으로 정의했다. 경계 근처의 점은 전체의 11.5%이지만 오차의 28.1%를 차지하며, AbsRel은 0.260으로 평평한 영역(0.086)의 약 3배다.

<!-- table widths=1406,750,850,750,850 bold=2 caption="영역별 오차 (평균 편향 = 예측/실제 깊이 비의 기하평균 − 1, 음수면 실제보다 가깝게 예측)" -->
| 영역 | 점 비율 | 오차 비율 | AbsRel | 평균 편향 |
|---|---|---|---|---|
| 평평한 영역 | 88.5% | 71.9% | 0.086 | +0.4% |
| 깊이 경계 근처 | 11.5% | 28.1% | 0.260 | −8.4% |
|   배경 쪽 | 4.9% | 13.5% | 0.293 | −29.4% |
|   물체 쪽 | 4.8% | 12.7% | 0.282 | +17.6% |
| 0–20m | 76.5% | 63.3% | 0.088 | +1.3% |
| 20–40m | 17.8% | 25.9% | 0.155 | −4.3% |
| 40–80m | 5.7% | 10.8% | 0.201 | −13.7% |

경계 근처의 점은 주변보다 1.25배 이상 먼 점(배경 쪽)과 가까운 점(물체 쪽)으로 나누었다(어느 쪽에도 속하지 않는 1.8%는 제외). 배경 쪽 점은 실제보다 평균 29% 가깝게, 물체 쪽 점은 18% 멀게 예측되었다. 경계 근처에서 물체와 배경의 깊이가 섞여, 물체의 깊이 영역이 배경 쪽으로 뭉개지는 edge fattening이 나타난다.

## 3.2 Edge fattening

그림 2의 차량 지붕(1, 2), 나무 기둥(3), 보행자(5)에서 예측 경계가 실제 윤곽보다 바깥에 있어, 물체가 실제보다 크게 예측된다. 그림 3에서 LiDAR 깊이는 보행자와 도로의 경계에서 바로 바뀌지만, 예측 깊이는 몇 픽셀에 걸쳐 배경 쪽으로 뭉개진다.

이 현상을 수치로 나타내기 위해, 양쪽 깊이가 일정한 LiDAR 경계 3,263개에서 예측 경계(예측 깊이가 물체와 배경의 중간 깊이를 지나는 위치)와 실제 경계 사이의 거리를 원본 영상(폭 1242px)의 픽셀 단위로 측정했다. 4px 이내는 25.4%였고, 배경 쪽으로 4px 이상 밀린 경우가 27.7%로 물체 쪽(7.1%)의 약 4배였다. 나머지는 물체 안쪽 15px에서 이미 중간 깊이보다 멀게 예측한 경우(물체를 배경으로 예측, 22.9%)와 배경 쪽 40px까지 중간 깊이에 닿지 않은 경우(배경에 닿지 않음, 16.9%)다.

<!-- full -->
<!-- figure fig2_overlay.png width=7900 -->
그림 2. Edge fattening 예시. 왼쪽부터 LiDAR 깊이, Lite-Mono 예측 깊이, 입력 영상 위에 표시한 예측 경계(빨간 선).

<!-- figure fig3_idx529.png width=full -->
그림 3. 보행자 경계 확대. (a) 입력 영상, (b) LiDAR 깊이, (c) 예측 깊이, (d) LiDAR 점에서의 오차(빨간색은 실제보다 멀게, 파란색은 가깝게 예측), (e)~(h) 상자 영역 확대. (h)는 예측 깊이 위에 LiDAR 점을 겹쳐 표시한 것이다.
<!-- /full -->

## 3.3 Depth Pro 2와의 비교

Depth Pro 2는 Apple이 공개한 지도학습 단안 깊이 추정 모델로, 물체 경계에서 선명한 깊이를 예측하는 것을 목표로 한다. 경계 오차 중 모델이 줄일 수 있는 부분과 정답 문제로 생긴 부분을 구분하기 위해, 공개된 모델 중 가장 작은 S(24.3M)와 가장 큰 H+(872M)로 Eigen test 697장을 예측하고 Lite-Mono와 같은 평가 코드로 평가했다. 이하 두 모델은 DP2-S, DP2-H+로 표기한다. Depth Pro 2는 합성 데이터를 중심으로 19개 데이터셋에서 학습했으며, 실제 KITTI의 영상과 LiDAR는 학습에 쓰지 않고 zero-shot 평가에만 사용했다.

<!-- table widths=1906,900,900,900 bold=5 caption="Lite-Mono와 Depth Pro 2 비교" -->
| 항목 | Lite-Mono | DP2-S | DP2-H+ |
|---|---|---|---|
| 파라미터 | 3.1M | 24.3M | 872M |
| AbsRel | 0.107 | 0.108 | 0.074 |
| δ1 | 0.887 | 0.890 | 0.945 |
| 경계 위치 정확 (4px 이내) | 25.4% | 42.1% | 51.1% |
| Edge fattening (배경 쪽 4px 이상) | 27.7% | 15.0% | 14.1% |
| 물체 쪽 밀림 (4px 이상) | 7.1% | 7.4% | 7.1% |
| 물체를 배경으로 예측 | 22.9% | 22.5% | 19.5% |
| 배경에 닿지 않음 | 16.9% | 13.0% | 8.2% |
| 투과 점 AbsRel | 0.357 | 0.359 | 0.355 |

**모델이 줄일 수 있는 오차.** DP2-S는 전체 AbsRel이 0.108로 Lite-Mono와 비슷하지만, edge fattening은 27.7%에서 15.0%로 절반 가까이 적다. 약 36배 큰 DP2-H+도 14.1%로 차이가 작으므로, 이 오차는 모델을 키우지 않고도 줄일 수 있다. 다만 Depth Pro 2는 구조와 학습 방식이 모두 다르므로, 원인이 구조인지 자기지도 손실인지는 이 비교로 나눌 수 없다.

**정답 문제로 생긴 오차.** 유리창이나 철망처럼 LiDAR가 물체를 통과해 뒤쪽을 측정한 점(투과 점)은 세 모델 모두 AbsRel이 약 0.355로, 모델과 무관한 정답 문제로 보고 제외한다. 물체를 배경으로 예측한 비율도 세 모델 모두 20% 안팎이지만, baseline 학습 중에 이 비율이 바뀌므로(5.2절) 정답 문제로 단정하지 않고 보조 지표로 본다.

**두 모델에 공통인 오차와 Lite-Mono에서만 큰 오차.** Lite-Mono의 오차 상위 30%(209장) 중 134장은 DP2-H+에서도 상위 30%였다(그림 4(a)). DP2-H+에서만 오차가 작은 25장(그림 4(b))은 오차가 경계보다 수풀과 길가의 넓은 영역에 퍼져 있어 이번 범위에서 제외한다.

<!-- full -->
<!-- figure fig4_depthpro2.png width=full -->
그림 4. Lite-Mono와 Depth Pro 2-H+ 비교. 오른쪽 두 열은 LiDAR 점에서의 오차(빨간색은 실제보다 멀게, 파란색은 가깝게 예측). (a) 두 모델 모두 오차가 큰 장면: 주차 차량, 유리 진열창이 있는 건물. (b) Lite-Mono에서만 오차가 큰 장면: 트인 도로의 먼 수풀을 멀게 예측한 장면(위), 정체 차량과 길가 수풀을 가깝게 예측한 장면(아래).
<!-- /full -->

따라서 개선할 한계를 edge fattening으로 정했다. Depth Pro 2에서는 이 비율이 절반 수준이므로, 모델이 줄일 수 있는 오차다. Proposal에서 예상한 한계 중 가려짐은 4장의 가설 2와 6장에서 함께 다룬다. 움직이는 물체는 오차 상위 영상에서 앞 차량 일부를 실제보다 멀게 예측한 사례가 있었지만, 움직이는 물체만 따로 나눈 정량 분석은 하지 않아 이번 범위에서 제외하고 최종 보고서에서 다룬다.

# 4. 가설

그 원인으로 decoder 구조와 자기지도 손실의 두 가설을 세웠다.

**가설 1: decoder 구조.** Lite-Mono의 encoder가 만드는 1/2 해상도 feature는 decoder에 전달되지 않아, decoder가 쓰는 가장 세밀한 feature는 1/4 해상도(160×48)다. 이 해상도의 픽셀 하나는 원본 영상(폭 1242px)의 약 8픽셀에 해당한다. 또 최종 disparity는 1/2 해상도 출력을 bilinear upsampling으로 키운 것이어서, 경계에서 물체와 배경 사이의 중간 깊이가 생긴다. HR-Depth도 같은 문제를 보고했다.

**가설 2: 자기지도 손실.** 물체 바로 뒤의 배경 픽셀은 인접 프레임에서 가려지기 쉬워, photometric loss는 그 픽셀에 물체 깊이를 줄 때 오히려 작아질 수 있다. Chen 등(WACV 2023)은 이를 edge fattening의 원인으로 분석했다. 또 smoothness loss의 가중치 exp(−|∂I|)는 0.37 아래로 내려가지 않아, 밝기 경계에서도 깊이 경계를 평평하게 만든다.

모델은 물체를 실제보다 크게 예측한 경계(27.7%)가 작게 예측한 경계(7.1%)보다 약 4배 많았다. Bilinear upsampling만이 원인이라면 두 경우가 비슷하게 나타나야 하므로, 이 비대칭은 가설 2를 더 지지한다. 다만 경계 위치가 4px 이내로 맞는 비율이 25.4%에 그친 것은 해상도 한계와도 맞으므로, 두 가설을 모두 실험으로 확인했다.

# 5. 예비 실험

## 5.1 실험 설계

Lite-Mono의 장점인 가벼운 추론을 유지하기 위해, 예비 실험의 목표를 **추론 시간 증가를 10% 이내로 유지하면서 edge fattening을 줄이는 것**으로 정했다. 추론 시간은 baseline(RTX 5070에서 1장씩 3.59ms, 16장씩 2.02ms, CPU 1장씩 51.5ms) 대비 증가율로 비교한다. 입력 해상도를 키우는 방법은 연산량이 약 2.7배가 되어 제외했다.

<!-- full -->
<!-- table widths=700,600,4738,1800,1800 caption="수정 후보 (연산량은 baseline 5.03 GMACs 대비, 추론 시간은 세 측정 조건 중 가장 큰 증가)" -->
| 후보 | 가설 | 변경 내용 | 연산량 / 추론 시간 | 출처 |
|---|---|---|---|---|
| A | 1 | Encoder의 1/2 해상도 feature(48채널)를 decoder 마지막 단계에 skip으로 연결하고, 마지막 2배 upsampling을 transposed convolution으로 대체 | +10.3% / +14% | HR-Depth, Depth Pro |
| B | 1 | A의 skip을 8채널로 줄이고, 마지막 2배 upsampling을 sub-pixel convolution으로 대체 | +1.7% / +2% | SuperDepth |
| C | 1 | Decoder의 모든 단계를 residual block과 transposed convolution으로 구성한 구조(24채널)로 교체 | +2.0% / +8% | Depth Pro 2 (DPT) |
| D | 2 | Smoothness loss 전체의 가중치를 1e-3에서 1e-4로 낮춤 | 없음 | – |
| E | 2 | Smoothness loss의 픽셀별 가중치를 exp(−∣∂I∣)에서 exp(−10∣∂I∣)로 바꿔, 밝기 경계에서만 smoothness를 크게 약화 | 없음 | Zhou와 Dong |
<!-- /full -->

C는 A와 B가 decoder의 마지막 단계만 바꾸어 효과가 작았을 가능성을 확인하려고 추가했다. 각 후보는 5 epoch만 학습해 방향을 확인했다. Learning rate가 31 epoch 주기의 cosine이므로 baseline의 5번째 epoch와 같은 조건에서 비교할 수 있다. Seed를 고정하지 않으므로 baseline을 한 번 더 학습하고, 두 학습의 4, 5번째 epoch 값을 기준 범위로 두었다. 두 checkpoint 모두에서 이 범위를 벗어나야 후보의 효과로 본다.

## 5.2 결과

<!-- full -->
<!-- table widths=2138,1700,1900,1900,2000 caption="예비 실험 결과 (5번째 epoch, 괄호는 4번째 epoch)" -->
| 모델 | AbsRel | 경계 위치 정확 (4px 이내) | Edge fattening (배경 쪽 4px 이상) | 물체를 배경으로 예측 |
|---|---|---|---|---|
| Baseline (1회) | 0.118 (0.122) | 19.3% | 28.7% (25.8%) | 25.9% (29.8%) |
| Baseline (2회) | 0.117 (0.118) | 21.7% | 25.1% (26.7%) | 27.0% (26.8%) |
| A | 0.116 (0.116) | 20.0% | 27.8% (29.1%) | 25.3% (22.8%) |
| B | 0.116 (0.116) | 19.4% | 32.9% (30.4%) | 21.7% (22.6%) |
| C | 0.114 (0.120) | 19.1% | 29.5% (30.3%) | 23.7% (25.5%) |
| D | 0.114 (0.119) | 19.7% | 31.3% (25.5%) | 22.1% (29.0%) |
| E | 0.127 (0.122) | 20.5% | 26.7% (24.0%) | 27.8% (31.2%) |
<!-- /full -->

**전체 지표.** E를 제외한 후보의 AbsRel은 baseline보다 0.002–0.004 낮았지만, baseline의 4~6번째 epoch 사이 차이(0.122–0.116)보다 작다. E는 AbsRel이 0.009 나빠졌다.

**경계 지표.** 4px 이내 비율은 모든 후보에서 기준 범위(19.3–21.7%)를 넘지 못했고, edge fattening을 기준 범위(25.1–28.7%) 아래로 줄인 후보도 없었다. 오히려 B와 C는 두 checkpoint 모두에서 이 비율이 늘고 물체를 배경으로 예측한 비율이 줄었다. 다만 baseline도 10번째 epoch 이후 물체를 배경으로 예측한 비율이 22–23%로 줄어들므로, 이 감소는 후보의 효과가 아니라 학습이 조금 빨리 진행된 결과일 수 있다. D와 E는 epoch마다 값이 크게 바뀌어 방향을 판단할 수 없었다. 또 baseline의 30 epoch 학습에서도 이 비율은 5번째부터 30번째 epoch까지 26.1–30.1%에 머물러, 학습을 더 해도 줄지 않았다.

구조 후보(A, B, C)와 smoothness 후보(D, E)는 모두 edge fattening을 줄이지 못했다.

# 6. 학습 신호 진단

두 종류의 후보가 모두 효과가 없었으므로, photometric loss가 경계에서 주는 학습 신호를 직접 측정했다. Baseline 30번째 epoch의 depth·pose network를 사용해, 3.2절의 경계 중 차량이 움직인 2,690개에서 경계와 같은 행의 픽셀마다 물체 깊이와 배경 깊이를 각각 넣고 학습과 같은 방식으로 손실을 계산했다.

<!-- table widths=1906,1350,1350 caption="경계 주변 픽셀에서 손실이 물체 깊이를 고른 비율 (모델 해상도 1px은 원본 약 2px)" -->
| 경계로부터의 위치 | 인접 프레임 ±1 (학습과 같음) | 인접 프레임 ±1, ±2 |
|---|---|---|
| 물체 내부 1–6px | 68% | 66% |
| 배경 1–2px | 50% | 48% |
| 배경 3–4px | 35% | 34% |
| 배경 5–8px | 29% | 28% |
| 배경 9–16px | 26% | 26% |

물체 내부에서도 68%에 그쳐, 손실은 픽셀 하나 단위로는 정확하지 않다. 그러나 배경 쪽 약 4px(원본 약 8px) 이내에서는 경계에서 먼 배경(26%)보다 물체 깊이를 고르는 비율이 뚜렷이 높고, 경계 바로 옆(50%)에서는 두 깊이를 구분하지 못한다. 인접 프레임을 ±2까지 늘려도 결과는 거의 같았다.

<!-- table widths=1606,1000,1000,1000 caption="손실이 고른 깊이와 학습 후 edge fattening 비율 (30번째 epoch)" -->
| 경계 | 경계 수 | 손실이 물체 깊이를 고른 경계 | 나머지 경계 |
|---|---|---|---|
| 전체 | 2,690 | 35% | 24% |
| 밝기 대비 하위 1/3 | 929 | 32% | 24% |
| 밝기 대비 중간 1/3 | 914 | 34% | 24% |
| 밝기 대비 상위 1/3 | 847 | 40% | 25% |

배경 1–4px에서 손실이 물체 깊이를 고른 경계는 edge fattening 비율이 35%로 나머지(24%)보다 11%p 높았고, smoothness가 약해지는, 밝기 차이가 큰 경계에서도 차이가 유지되었다. 경계 바로 옆에서 손실이 물체 깊이와 배경의 정답 깊이를 구분하지 못하면, decoder를 바꾸어도 경계를 바로잡을 학습 신호가 없다. 이는 구조 후보가 효과를 보이지 못한 결과와 일치한다. 다만 상관관계이므로 인과를 증명하지는 않으며, 원인이 가려짐인지 경계 픽셀의 색 혼합인지도 구분하지 못한다.

# 7. 개선 방향 및 제안

6장의 결과에 따라, 경계에 photometric loss 외의 학습 신호를 주고 이를 살리도록 decoder의 upsampling도 함께 바꾸는 방법을 제안한다. 신호는 Depth Pro 2를 teacher로 삼아, 학습할 때만 그 예측 깊이를 보조 정답으로 준다. Photometric loss는 그대로 두고, 영상마다 정규화한 disparity로 Lite-Mono와 teacher의 차이를 줄이는 손실을 더한다. Teacher는 학습에만 쓰므로 추론 비용은 upsampling 변경분만 늘어난다.

이 제안의 근거는 세 가지다. 3.3절에서 Depth Pro 2는 edge fattening 비율이 Lite-Mono의 절반이었다. 5장의 후보는 모두 효과가 없었다. 6장에서 photometric loss는 경계 바로 옆에서 두 깊이를 구분하지 못했고, 손실이 물체 깊이를 고른 경계는 edge fattening 비율이 11%p 높았다. 즉 Lite-Mono에 부족한 것은 경계의 학습 신호이며, Depth Pro 2는 이를 줄 수 있다.

5장의 구조 후보는 경계에 학습 신호가 없어 실패했을 수 있으므로, 신호를 주면 bilinear upsampling의 한계(가설 1)가 다시 드러날 수 있다. 실험은 두 단계로 진행한다. 먼저 baseline 구조에서 teacher 손실을 영상 전체에 같은 가중치로 주는 형태와, teacher 깊이의 경계 주변 약 4px(모델 해상도 기준)에서 가중치를 높이는 형태를 비교한다. 다음으로 teacher 손실을 고정하고 upsampling만 bilinear, transposed convolution, convex upsampling으로 바꾸어 비교한다. Convex upsampling은 주변 3×3 값의 가중치를 픽셀마다 예측하므로 경계에서 한쪽 값만 고를 수 있다. Teacher 손실 유무의 차이로 학습 신호의 기여를, upsampling 방식 사이의 차이로 구조의 기여를 본다. 여러 checkpoint와 두 번 이상의 학습으로 비교하고, 가장 좋은 조합은 30 epoch로 학습해 최종 보고서에서 baseline과 비교한다. 다만 teacher는 깊이 정답으로 학습한 모델이므로 외부 지식을 쓰는 방법이다.

5장 후보의 출처는 표에 적었고, teacher 학습은 BoRe-Depth 등의 pseudo-label에서, convex upsampling은 RAFT(ECCV 2020)에서 가져왔다. 직접 설계한 부분은 네 가지다. (1) 학습 신호를 고정하고 upsampling만 바꾸어 구조의 기여를 확인하는 설계와 경계 가중 teacher 손실. (2) LiDAR 경계 위치로 edge fattening을 측정하는 평가 방법. (3) 구조 원인과 손실 원인을 하나씩 바꾸어 나누는 실험 설계. (4) 경계 주변 픽셀마다 photometric loss가 고르는 깊이를 측정하는 진단.

# 참고문헌

<!-- refs -->
[1] C. Godard, O. Mac Aodha, M. Firman, and G. J. Brostow, "Digging Into Self-Supervised Monocular Depth Estimation," ICCV, 2019.
[2] N. Zhang, F. Nex, G. Vosselman, and N. Kerle, "Lite-Mono: A Lightweight CNN and Transformer Architecture for Self-Supervised Monocular Depth Estimation," CVPR, 2023.
[3] A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, "Vision meets Robotics: The KITTI Dataset," IJRR, 2013.
[4] D. Eigen, C. Puhrsch, and R. Fergus, "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network," NeurIPS, 2014.
[5] T. Zhou, M. Brown, N. Snavely, and D. G. Lowe, "Unsupervised Learning of Depth and Ego-Motion from Video," CVPR, 2017.
[6] R. Garg, V. Kumar B.G., G. Carneiro, and I. Reid, "Unsupervised CNN for Single View Depth Estimation: Geometry to the Rescue," ECCV, 2016.
[7] P. Hu, M. Mihajlovic, L. Duong, L. Lipson, W. Dong, A. Delaunoy, S. R. Richter, and V. Koltun, "Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth," arXiv:2611.26603, 2026.
[8] A. Bochkovskii, A. Delaunoy, H. Germain, M. Santos, Y. Zhou, S. R. Richter, and V. Koltun, "Depth Pro: Sharp Monocular Metric Depth in Less Than a Second," ICLR, 2025.
[9] X. Lyu, L. Liu, M. Wang, X. Kong, L. Liu, Y. Liu, X. Chen, and Y. Yuan, "HR-Depth: High Resolution Self-Supervised Monocular Depth Estimation," AAAI, 2021.
[10] S. Pillai, R. Ambruș, and A. Gaidon, "SuperDepth: Self-Supervised, Super-Resolved Monocular Depth Estimation," ICRA, 2019.
[11] X. Chen, R. Zhang, J. Jiang, Y. Wang, G. Li, and T. H. Li, "Self-Supervised Monocular Depth Estimation: Solving the Edge-Fattening Problem," WACV, 2023.
[12] Z. Zhou and Q. Dong, "Learning Occlusion-Aware Coarse-to-Fine Depth Map for Self-supervised Monocular Depth Estimation," ACM MM, 2022.
[13] C. Liu, J. Li, S. Zhang, C. Liu, J. Li, and X. Zhang, "BoRe-Depth: Self-supervised Monocular Depth Estimation with Boundary Refinement for Embedded Systems," arXiv:2511.04388, 2025.
[14] R. Ranftl, A. Bochkovskiy, and V. Koltun, "Vision Transformers for Dense Prediction," ICCV, 2021.
[15] Z. Teed and J. Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow," ECCV, 2020.
<!-- /refs -->
