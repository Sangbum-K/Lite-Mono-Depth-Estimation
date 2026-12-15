<!-- title2: 경계 번짐 분석과 경계 영역 증류를 통한 개선 -->

<!-- abstract -->
본 프로젝트는 경량 자기지도 단안 깊이 추정 모델 Lite-Mono(CVPR 2023)를 KITTI Eigen-Zhou split에서 재현(AbsRel 0.107)하고, 주요 한계인 깊이 경계 번짐(edge fattening)을 개선한다. Decoder 구조와 smoothness loss를 수정한 다섯 후보는 모두 번짐을 줄이지 못했고, loss 분석에서 photometric loss가 경계 바로 옆 배경에서 정답 깊이를 구분하지 못함을 확인했다. 이에 지도학습 모델 Depth Pro 2를 Offline Knowledge Distillation의 teacher로 두고(학습 전 1회 추론), teacher 경계 주변 ±4px 영역 안에서만 student가 teacher의 정규화된 깊이 구조를 따르게 하는 경계 영역 증류(Boundary-Band Distillation, BBD)를 적용했다. 추론 모델은 그대로 두어 추론 비용 증가가 없다. 30 epoch 2회 평균에서 BBD는 AbsRel을 0.107에서 0.099로 8%, SqRel을 22% 낮추고 경계 정확률(≤4px)을 25%에서 39%로 높였으며 번짐을 28%에서 18%로 줄여 teacher인 Depth Pro 2-S(0.108)와 Lite-Mono-8M(0.101)을 모두 앞섰다. 기존 모델을 그대로 teacher로 쓰거나 다른 영상의 경계 영역을 섞은 비교 실험 결과, AbsRel 개선의 약 81%는 teacher의 경계 구조 지식에서, 경계 정확률 개선의 약 35%는 실제 경계 위치에 맞춘 증류에서 왔다. 다만 외부 teacher에 의존하므로 순수 자기지도가 아니며, teacher 오류가 함께 전달되는 문제와 정제된 평가 정답(KITTI improved GT)에서의 개선 폭 축소(AbsRel 3%)가 한계로 남는다.
<!-- /abstract -->

# 1. 서론

단안 깊이 추정은 RGB 영상 한 장에서 픽셀별 깊이를 추정하는 문제로, LiDAR 없이 연속 프레임만으로 학습하는 자기지도 방식이 자율주행 분야에서 널리 연구되고 있다. 본 프로젝트는 Monodepth2 [1]보다 파라미터가 약 78% 적으면서 정확도도 높은 경량 모델 Lite-Mono [2]를 재현하고, 주요 한계인 깊이 경계의 배경 쪽 번짐(edge fattening)을 분석·개선한다.

자기지도 내부에서 decoder 구조(3종)와 smoothness loss(2종)를 수정한 다섯 후보는 모두 번짐을 줄이지 못했고, 분석 결과 photometric loss 자체가 경계 바로 옆에서 정답 깊이를 구분하지 못했다. 이에 지도학습 모델 Depth Pro 2 [7]를 offline teacher로 두고, teacher가 찾은 깊이 경계 ±4px 영역에서만 student의 정규화된 깊이 구조를 맞추는 **경계 영역 증류(Boundary-Band Distillation, BBD)**를 적용했다.

이 프로젝트의 결과는 크게 세 가지다. 첫째, photometric loss의 경계 모호성 분석에 근거해 경계 영역에만 증류를 적용해 **추론 비용 증가 없이** AbsRel 8%·SqRel 22% 개선을 달성했다. 둘째, 기존 모델 자신을 teacher로 쓴 경우, 다른 영상의 경계 영역을 섞은 경우, 영상 전체에 증류를 적용한 경우를 비교해 **외부 teacher를 쓴 효과와 경계에만 적용한 효과를 따로 확인**했고, teacher(DP2-S)와 baseline의 장점이 서로 보완되어 둘 모두를 앞서는 결과를 얻었다. 셋째, loss가 깊이를 구분하지 못한 경계, KITTI improved GT, teacher 오류가 student로 전달되는 경우까지 함께 검증해 한계를 정리했다.

# 2. 데이터셋, Baseline 재현 및 한계 분석

## 2.1 데이터셋과 Baseline 재현

KITTI raw [3](CC BY-NC-SA 3.0)의 Eigen-Zhou split [5](학습 39,810장, 검증 4,424장)과 Eigen test [4](697장)를 사용했다. 원본 PNG 영상을 640×192로 축소해 연속 세 프레임(t−1, t, t+1)으로 학습하고(50% 좌우 반전·color jitter), LiDAR는 평가에만 사용한다. 평가는 median scaling, 80m 이내, Garg crop [6] 기준이며, 보조 평가에는 2017년에 공개된 개선된 정답인 KITTI improved GT [14](652장)도 함께 사용했다. 경계 번짐은 LiDAR 기준 깊이 차이가 1.25배 이상이고 양쪽이 일정한 면인 3,263개 경계에서 예측 경계(물체와 배경의 중간 깊이에 해당하는 지점)와 실제 경계의 거리(원본 폭 1,242px 기준)로 쟀다. 4px 이내를 **경계 정확률(≤4px)**, 배경 쪽 4px 초과를 **배경 쪽 번짐**, 물체를 배경 깊이로 예측한 경우를 **물체 놓침**으로 집계한다.

<!-- top -->
<!-- figure fig_overlay.png width=4900 -->
그림 1. Baseline의 깊이 경계 번짐 예시(LiDAR 깊이, Lite-Mono 예측, 입력 영상 위 예측 경계). 차량 지붕, 나무 기둥, 보행자 모두 예측 경계가 실제 윤곽 바깥으로 밀려 있다.
<!-- /top -->

Lite-Mono(3.07M, 5.03 GMACs)는 공식 코드로 batch 12, 30 epoch, AdamW, cosine LR 조건에서 RTX 5070 12GB(PyTorch 2.11, 실제 GPU 메모리 약 8.4GB)로 2회 재현했다. AbsRel(0.107 / 0.108, 실행 편차 0.0003), RMSE log(0.184), δ1(0.887 / 0.886)은 원 논문(0.107, 0.183, 0.886) 및 동일 코드로 평가한 공개 checkpoint(0.107, 0.766)와 0.001 이내로 일치했고, SqRel만 0.821 / 0.828로 논문(0.765)보다 약 7% 높았다(표 3).

## 2.2 경계 번짐과 Loss 분석

재현 모델에서 깊이 경계 점은 전체의 11.5%이지만 오차의 28.1%를 차지하며(AbsRel 0.260 vs 평평한 영역 0.086), 배경 쪽을 평균 29% 가깝게 예측하는 번짐이 두드러졌다. 경계 정확률(≤4px)은 25.4%이고 배경 쪽 번짐이 27.7%로 물체 쪽 밀림(7.1%)의 약 4배였다(그림 1). 지도학습 모델 Depth Pro 2 [7]는 S(24.3M)·B(97M)·L(334M)·H+(872M) 4종으로 공개되어 있으며, 가장 작은 DP2-S(24.3M)도 AbsRel 0.108로 같지만 번짐이 15.0%로 절반 수준이었고(≤4px 42.1%), LiDAR가 물체를 통과해 뒤에 찍힌 점의 오차는 세 모델(Lite-Mono, DP2-S, DP2-H+) 모두 약 0.355로 같아 GT 자체의 문제는 아닌 것으로 판단했다. 즉 번짐은 학습으로 줄일 수 있는 오차다.

원인 분석을 위해 baseline 30 epoch pose 모델로 차량이 움직인 2,690개 경계 주변 픽셀에 물체·배경 깊이를 각각 대입해 photometric loss를 비교했다. 물체 내부(1–6px)에서는 68%가 물체 깊이를 골랐지만, 경계 바로 옆 배경(1–2 모델 px)에서는 50%로 두 깊이를 구분하지 못했고 배경 3–4px(35%), 5–8px(29%), 9–16px(26%)로 멀어지며 점차 줄어들었다(모델 1px ≈ 원본 2px). 배경 1–4px에서 물체 깊이를 고른 경계(전체의 33%, 이하 **모호한 경계**)는 학습 후 번짐이 35%로 나머지(25%)보다 약 10%p 높았으며, 인접 프레임을 ±2로 늘려도 변화가 없었다.

# 3. 자기지도 내부 수정 시도

**추론 시간 증가 10% 이내에서 번짐과 AbsRel 개선**을 목표로 decoder 구조(3종)와 smoothness loss(2종)를 바꾼 다섯 후보를 5 epoch 예비 학습해 baseline 2회(4·5 epoch) 범위와 비교했다(표 1).

다섯 후보 모두 경계 정확률이 baseline 범위를 넘지 못했고 DPT 디코더도 번짐을 줄이지 못했다. Baseline도 30 epoch까지 번짐이 26–30% 수준이었다. 학습 신호 자체가 경계에서 모호하므로, ① 경계 선명도에 특화되어 Eigen test 번짐이 Lite-Mono의 절반(15.0% vs 27.7%)이고, ② 합성 데이터 중심 학습으로 KITTI가 미포함되어 유출이 없으며, ③ 경량 S(24.3M)로 label을 7분 만에 생성할 수 있고 비상업 연구가 허용되는 Depth Pro 2를 Offline Knowledge Distillation의 teacher로 도입했다.

<!-- top -->
<!-- table widths=1550,650,3938,1550,1950 caption="표 1. 자기지도 내부 수정 후보와 5 epoch 결과 (5 epoch 값, 추론 시간은 GPU 1 / 16장 / CPU 1장 대비)" -->
| 후보 | 축 | 변경 내용 | 추론 시간 | AbsRel / ≤4px / 번짐 |
|---|---|---|---|---|
| Baseline (2회 범위) | – | – | 3.59 / 2.02 / 51.5ms | 0.117–0.122 / 19.3–21.7% / 25.1–28.7% |
| 1/2 Skip | 구조 | 1/2 해상도 feature skip + transposed conv [9] | +4 / +14 / −1% | 0.116 / 20.0% / 27.8% |
| 경량 Skip | 구조 | 8채널 skip + sub-pixel convolution [10] | +1 / +2 / −9% | 0.116 / 19.4% / 32.9% |
| DPT 디코더 | 구조 | Decoder 전체를 DPT [13] 구조(24채널)로 교체 | +6 / +8 / +3% | 0.114 / 19.1% / 29.5% |
| Smooth 축소 | 손실 | Smoothness 가중치 1e-3 → 1e-4 | 0% | 0.114 / 19.7% / 31.3% |
| Smooth 감쇠 | 손실 | 가중치 exp(−g) → exp(−10g) (경계 감쇠 강화) | 0% | 0.127 / 20.5% / 26.7% |

<!-- figure fig1_method.png width=full -->
그림 2. 학습 영상에서 teacher가 제공하는 신호(입력, DP2-S pseudo-label, 실제 경계 영역(BBD), 다른 영상의 경계 영역(위치 섞기 대조군)).
<!-- /top -->

# 4. 경계 영역 증류 (BBD)

## 4.1 방법 개요, 손실 함수 및 경계 영역

**경계 영역 증류(BBD)**는 ① 지도학습 teacher 신호를 photometric loss에 보조 항으로 더하고, ② scale·shift 정규화 깊이 구조만 따르게 하며, ③ 2.2절에서 loss가 모호했던 경계 주변 ±4px 영역에만 Offline Knowledge Distillation을 적용한다. Eigen-Zhou train 39,810장에 Depth Pro 2(S, H+)를 실행해 640×192 fp16 inverse depth를 사전 저장했고(평가 영상은 제외하고, 좌우 반전 증강도 동일하게 적용), 전체 손실과 MiDaS [16] 정규화는 다음과 같다.

<!-- eq -->
L = L_photo + L_smooth + λ · (L_ssi + α · L_grad)
<!-- /eq -->

<!-- eq -->
d̃ = (d − median(d)) / mean|d − median(d)|
<!-- /eq -->

여기서 L_photo는 연속 프레임 간 색 차이 기반 photometric loss, L_smooth는 smoothness loss이며, d̃와 t̃는 각각 정규화한 student·teacher의 깊이 예측이다. 경계 영역 안에서 계산한 정규화 깊이 L1 오차(L_ssi)와 4단계 gradient matching 오차(L_grad, α = 1)를 평균해 세 출력 스케일에 적용한다. Teacher 예측 깊이(inverse depth)에서 주변 3×3 픽셀의 최댓값·최솟값 비가 1.25를 넘는 경계 주변 ±4px(모델 해상도 기준, 영상 약 21%, 그림 2)를 증류 영역으로 정했다. 증류 가중치 λ는 L_distill = L_ssi + α L_grad일 때 baseline 30 epoch의 학습 50 batch에서 식 (3)(∇는 깊이 모델 파라미터에 대한 gradient)으로 계산해 **0.033**에 고정했다(증류를 끄면 기존 코드와 완전히 동일하며, 스케일·이동 변환에 결과가 변하지 않음을 확인). 추론에는 기존 Lite-Mono depth 모델만 사용한다.

<!-- eq -->
λ = 0.5 × median(|∇L_photo| / |∇L_distill|)
<!-- /eq -->

## 4.2 기존 깊이 증류·경계 개선 연구와의 차이

기존 깊이 증류 [15, 17–22]와 경계 개선 연구 [9, 11, 12, 23, 24]와 비교한 BBD의 차이는 크게 세 가지다(표 2). 첫째, 기존 증류는 영상 전체에 신호를 적용하지만 BBD는 2.2절 분석에 맞춰 경계 약 21%에만 teacher 구조를 주고 나머지 79%는 자기지도 학습을 유지한다. 둘째, 구조·후처리 경계 개선과 달리 추론 모델과 파라미터(3.07M)를 늘리지 않는다. 셋째, NimbleD [15]·BoRe-Depth [12]처럼 여러 변경을 묶지 않고 조건을 맞춘 비교 실험(4.3절)으로 teacher 자체의 효과와 경계에만 적용한 효과를 따로 나누어 검증한다.

<!-- top -->
<!-- table widths=1350,2450,2800,3038 bold=5 caption="표 2. 기존 깊이 증류·경계 개선 연구와 BBD의 핵심 차이" -->
| 연구 흐름 | 대표 논문 | 신호 출처 및 적용 위치 | BBD와의 차이 |
|---|---|---|---|
| 자기 예측 재학습 | Poggi et al. [18], Refine&Distill [19] | 자기지도 모델 자신의 예측을 영상 전체에 재학습 | 외부 지식 없음(본 연구의 비교 실험으로 활용) |
| 전역 지도 증류 / 스테레오 보조 | NimbleD [15], Depth Anything [20], Wu et al. [21], Depth Hints [22] | 대형 teacher 구조(영상 전체) 또는 스테레오 SGM 보완 [22] | 영상 전체 증류 또는 외부 사전학습 병행으로 경계 한정·teacher 효과 미분리 |
| 구조·후처리 경계 개선 | HR-Depth [9], BoRe-Depth [12], Ramamonjisoa et al. [23] | 고해상도 skip [9], feature 융합 [12], 별도 후처리 모델 [23] | 추론 비용 증가(8.7–14.6M 등). BBD는 추론 모델·파라미터 변화 없음 |
| 경계 전용 손실 | Chen et al. [11], Mind The Edge [24] | 분할 triplet loss [11] 또는 LiDAR 지도학습 경계 검출기 [24] | 깊이 구조를 직접 주지 않거나 [11] LiDAR 지도학습이 필요함 [24] |
| 본 연구 (BBD) | Lite-Mono + Depth Pro 2 | Depth Pro 2 정규화 깊이 구조를 경계 ±4px(약 21%)에만 offline 증류 | ① 분석 기반 경계 한정 ② 추론 비용 0% 증가 ③ 요인별 효과 분리 |

<!-- figure fig2_pilots.png width=6500 -->
그림 3. 5 epoch 예비 실험 전체(5 epoch 값). 회색은 baseline 2회 범위, 주황색은 자기지도 내부 수정(3장), 파란색은 BBD·영상 전체, 초록색은 위치 섞기 대조군이다.
<!-- /top -->

## 4.3 효과 분리를 위한 대조군 설계

외부 teacher를 쓴 효과와 경계에만 적용한 효과를 나눠 보기 위해, BBD와 동일한 λ(0.033)·손실·학습 설정으로 다음 대조군을 구성했다.

- **Self-teacher 대조군 (30 epoch):** 동일 네트워크 내부 증류(self-distillation)가 아니라 사전 학습된 baseline 자신의 예측을 teacher로 사용해 새 외부 지식 없이 같은 경계 loss 항만 추가했을 때의 효과를 분리한다.
- **위치 섞기 대조군 (30 epoch):** 개선이 실제 경계 위치에 맞춘 덕분인지, 위치와 무관하게 Depth Pro 2를 약 21% 면적만큼 적용하기만 해도 좋아지는지 확인하기 위해 같은 batch 내 다른 영상의 경계 영역을 가져와 붙인다(그림 2 넷째 열). Depth Pro 2 지식과 적용 면적은 동일하고 위치만 달라진다.
- **예비 비교 (5 epoch):** 기존 방식과 같은 **영상 전체 증류(100%)**, teacher 크기 비교(**DP2-S vs H+**), **DPT 디코더 결합**을 비교해 최종 설정을 선정한다.

최종 개선은 30 epoch에서 BBD 2회 모두 baseline 2회보다 AbsRel이 낮을 때(범위가 겹치지 않을 때)만 인정하며, **Q1(성능·추론 효율)**, **Q2(teacher 효과 vs 경계 위치 효과)**, **Q3(모호한 경계·improved GT·teacher 오류 전달)**을 검증한다.

# 5. 실험 결과

## 5.1 5 epoch 예비 실험 및 최종 설정 선택

3장과 동일한 5 epoch 조건으로 증류 변형들을 비교했다(그림 3). 모든 증류 변형(AbsRel 0.107–0.114)이 자기지도 내부 수정(3장)과 뚜렷한 차이를 보였고, **경계 정확률(≤4px)은 실제 경계 영역에 적용한 BBD(H+ 33.6–34.6%, S 34.6–35.0%)가 위치 섞기(26.7–30.5%)와 영상 전체(26.2–29.3%)를 모두 앞섰다.** 영상 전체는 5 epoch에서 위치 섞기와 비슷한 경계 정확률을 보여 30 epoch 분해는 λ가 BBD와 동일한 위치 섞기(면적 동일)와 Self-teacher 대조군에 집중했다. DP2-S(24.3M)는 H+(872M)와 결과가 동등하면서 label 생성이 12배 빠르고, DPT 결합은 번짐이 늘어(21.3–21.5%) 구조 수정 방식은 제외했다. Self-teacher 대조군은 5 epoch에서 경계 지표(25.0–25.3%, 번짐 26.7–29.5%)가 teacher인 baseline 30 epoch 수준(25.4%)에 그쳤다. 이에 **DP2-S 기반 BBD**를 최종 30 epoch 설정으로 채택했다.

<!-- top -->
<!-- table widths=2388,800,1300,850,850,850,700,950,950 bold=4 caption="표 3. KITTI Eigen test 30 epoch 최종 성능·경계·추론 비용 비교 (LiDAR 697장, 경계 3,263개, RTX 5070 FP32)" -->
| 방법 | Params | GPU 1 / 16장 | AbsRel↓ | SqRel↓ | RMSE↓ | δ1↑ | ≤4px↑ | 번짐↓ |
|---|---|---|---|---|---|---|---|---|
| Lite-Mono 논문 [2] | 3.07M | – | 0.107 | 0.765 | 4.561 | 0.886 | – | – |
| Baseline* | 3.07M | 3.59 / 2.02ms | 0.107 | 0.821 | 4.608 | 0.887 | 25.4% | 27.7% |
| Self-teacher 대조군 | 3.07M | 3.59 / 2.02ms | 0.107 | 0.814 | 4.555 | 0.889 | 26.2% | 27.3% |
| BBD* | 3.07M | 3.59 / 2.02ms | 0.099 | 0.643 | 4.318 | 0.894 | 39.7% | 18.7% |
| 위치 섞기 | 3.07M | 3.59 / 2.02ms | 0.100 | 0.674 | 4.349 | 0.896 | 34.2% | 20.5% |
| 참고: Lite-Mono-8M [2] | 8.78M | +25% / +64% | 0.101† | 0.729† | 4.454† | 0.897† | – | – |
| 참고: Teacher DP2-S | 24.3M | 약 9.4ms‡ / – | 0.108 | 0.814 | 4.540 | 0.890 | 42.1% | 15.0% |
| 참고: Teacher DP2-H+ | 872M | 약 118ms‡ / – | 0.074 | 0.575 | 3.684 | 0.945 | 51.1% | 14.1% |

\* 2회 재현 중 1회차 기준(2회차 AbsRel 편차 0.001 이내). † 원 논문 640×192 보고값(외부 teacher 미사용) 및 동일 코드 상대 시간(CPU +75%). ‡ 원본 해상도 label 생성 중 측정값.

<!-- figure fig3_epochs.png width=full -->
그림 4. 5, 15, 30 epoch 지표 추이(실선 1회, 점선 2회). AbsRel과 경계 개선이 30 epoch까지 유지된다.
<!-- /top -->

## 5.2 30 epoch 최종 성능 및 계산 효율

최종 30 epoch 비교는 모두 **DP2-S teacher** 기준으로 수행했다(표 3). BBD 2회(AbsRel 0.0988–0.0991)는 baseline 2회(0.1074–0.1077)와 범위가 겹치지 않으며(−8%), SqRel −22%, RMSE −6%, 물체 놓침 22.9%→19.8–20.3%, RMSE log 0.184→0.174–0.175로 전 지표가 개선되었다. 697장 중 69–72%에서 BBD가 우수했고 bootstrap 95% 신뢰구간이 0을 포함하지 않았다. 추론 checkpoint 파라미터(3,074,747개), 연산량(5.03G), GPU·CPU(51.5ms) 시간은 baseline과 완전히 동일해 파라미터 2.9배인 Lite-Mono-8M보다 낮은 오차를 추론 비용 증가 없이 달성했다. 학습 때 추가로 드는 비용도 offline label 7분(9.2GB), 학습 시간 +1%(6시간 37분→42분), GPU 메모리 동일(약 8.4GB)이었다. 그림 4처럼 격차는 5→30 epoch 내내 유지되어 초반에만 잠깐 좋아진 현상이 아니다(순수 자기지도 Mono-ViFI [8]는 0.103을 보고했으나 외부 teacher 유무가 달라 직접 비교하지 않는다).

## 5.3 정성 비교 및 장면 유형별 검증

그림 5 (a)–(b)에서 BBD는 baseline의 차량 윤곽 번짐을 제거하고 경계 주변이 주로 개선(파란색)되었다. 특히 (b)는 BBD(0.081)가 teacher(0.110)보다 정확하며, (c)는 teacher가 복잡한 배경(수목·울타리 등)에서 낸 오차(0.334)를 photometric loss가 바로잡았다(0.130). 중앙값 사례인 (d)에서도 기둥과 표지판 윤곽이 뚜렷해졌다.

KITTI tracklet과 깊이 경계 비율별 분류에서도 모든 유형에서 경계 정확률이 8–25%p 오르고 번짐이 3–21%p 줄었으며 범위가 겹친 유형은 없었다(그림 6). 가까운 차량(200장, AbsRel 0.111→0.100–0.102, ≤4px 26%→40%), 보행자(20장, 0.103→0.095, ≤4px 29%→45%), 경계가 많은 장면(140장, 0.135→0.125, ≤4px 20%→31%)에서 크게 개선됐고, 평평한 장면(140장, 0.079→0.077)은 baseline도 이미 정확해 변화가 작았다. 자전거(35장, ≤4px 25%→48%)는 배경이 복잡한 주행 구간 20장의 영향으로 평균 AbsRel(0.090)이 유지됐으나 나머지 15장은 개선되었다(0.089→0.085).

<!-- top -->
<!-- figure fig4_qualitative.png width=full -->
그림 5. Eigen test 정성 비교(입력, DP2-S, baseline, BBD, LiDAR AbsRel 차이; 파란색은 BBD 개선). (a)–(c)는 큰 개선, (d)는 중앙값 사례다.

<!-- figure fig10_scene_zoom.png width=full -->
그림 6. 유형별 중앙값 영상 확대 비교(입력, baseline, BBD). 차량(a, f, g), 표지판·기둥(b), 자전거(c), 나무(e)의 경계가 뚜렷해지며 평평한 (d)는 변화가 작다.

<!-- table widths=2838,2400,2200,2200 bold=5 caption="표 4. 30 epoch 개선 효과의 단계별 분해 (LiDAR). 비율은 직전 단계 차이를 전체 평균 개선으로 나눈 값(반올림)." -->
| 단계 | AbsRel↓ | ≤4px↑ | 번짐↓ |
|---|---|---|---|
| Baseline (2회) | 0.1074–0.1077 | 24.7–25.4% | 27.7–28.8% |
| + Self-teacher 대조군 | 0.1066 | 26.2% | 27.3% |
| + 위치 섞기 | 0.0996 | 34.2% | 20.5% |
| + 실제 경계 (BBD) | 0.0988–0.0991 | 38.6–39.7% | 17.8–18.7% |
| 기여 (손실/지식/위치) | 11 / 81 / 8% | 8 / 57 / 35% | 10 / 68 / 23% |
<!-- /top -->

# 6. 분석

## 6.1 요인별 효과 분리와 두 신호의 역할 분담

4.3절 대조군을 통해 외부 teacher를 쓴 효과와 경계에만 적용한 효과를 따로 확인했다(그림 7, 표 4).

**요인 분리(Q2).** ① **Loss 항 자체:** Self-teacher 대조군은 30 epoch에서도 경계 지표가 baseline과 1.5%p 이내여서 loss 형태만으로는 경계가 개선되지 않으며, 약한 정규화 효과로 AbsRel 개선의 약 11%만 설명했다. ② **DP2 지식:** 위치 섞기 대조군도 AbsRel 0.0996으로 BBD와 거의 같아 AbsRel 개선의 약 81%와 경계 개선의 57–68%가 teacher 지식에서 왔다(단, 주행 영상 특성상 경계가 주로 상단 2/3에 몰려 있어 위치 섞기 영역도 실제 경계와 약 30% 겹친다). ③ **경계 위치 한정:** 실제 경계 영역에 적용한 BBD는 위치 섞기 대비 **경계 정확률을 +4.4~+5.5%p(전체 개선의 약 35%), 번짐을 −1.8~−2.7%p(약 23%) 추가로 개선**했다.

**두 신호의 역할 분담.** Teacher DP2-S는 전체 정확도(AbsRel 0.108, SqRel 0.814)가 baseline과 같고 경계만 선명하지만, BBD는 AbsRel 0.099·SqRel 0.643–0.645로 둘 모두를 앞섰고 더 정확한 DP2-H+(0.074)로 바꿔도 5 epoch 예비 실험 결과는 같았다. Scale·shift 정규화 구조만 증류하므로 **전체적인 깊이 배치는 photometric loss가, 경계 구조는 teacher가 보완하는 역할 분담**이 일어난 결과다.

<!-- top -->
<!-- figure fig7_ablation.png width=full -->
그림 7. 5 epoch 효과 분리(회색은 baseline 범위). Self-teacher 대조군(노란색)은 teacher(baseline 30 epoch, 25.4%) 수준에 그치고, 실제 경계 영역(BBD)이 위치 섞기·영상 전체보다 경계 정확률이 높다.

<!-- table widths=2638,2400,2400,2200 bold=2 caption="표 5. KITTI improved GT 평가 (652장, 표준 mask)" -->
| 방법 | AbsRel↓ | SqRel↓ | δ1↑ |
|---|---|---|---|
| Baseline (2회) | 0.0817–0.0819 | 0.469–0.477 | 0.925–0.926 |
| BBD (2회) | 0.0791–0.0794 | 0.408–0.409 | 0.926–0.927 |
| 위치 섞기 (1회) | 0.0779 | 0.410 | 0.930 |
| DP2-S / H+ | 0.0867 / 0.0499 | 0.524 / 0.236 | 0.928 / 0.979 |

<!-- figure fig5_edges.png width=full -->
그림 8. LiDAR 경계 확대 및 깊이 단면(청록 점선이 LiDAR 경계). (a) 28px 번짐 해소, (b) 모호한 경계 해소, (c) teacher도 번지는 경계에서 악화된 사례.
<!-- /top -->

## 6.2 모호한 경계와 Improved GT 검증

예상과 달리 2.2절의 모호한 경계 번짐 감소(35.6%→27.9%)는 나머지 경계(25.1%→14.0%)보다 작았다. 추가로 분석한 결과 teacher DP2-S도 모호한 경계에서 더 자주 번졌고(26.4% vs 10.7%), **teacher가 4px 이내로 맞춘 모호한 경계에서는 번짐이 baseline 44–48%에서 BBD 16–21%로 절반 이상 줄었지만**(그림 8 (b)), teacher도 번지는 경계에서는 더 번져(66%→71%, 그림 8 (c)) 잔여 번짐의 74%를 차지했다.

LiDAR 자체의 오차(카메라·LiDAR 장착 위치 차이로 가려진 점이 겹쳐 찍히는 문제)를 확인하기 위해 2017년에 공개된 KITTI improved GT(652장)로 재평가했다(표 5). Improved GT에서도 BBD는 baseline을 앞섰으나 경계 점 제거 영향으로 개선 폭이 AbsRel 3%·SqRel 14%로 줄었고(≤4px 35%→38%), 위치 섞기(0.0779)가 소폭 앞선 것도 AbsRel이 위치와 무관하다는 6.1절 결과와 일치한다. 또한 LiDAR에서 배경 점이 물체 안쪽에 잘못 찍히는 오류는 전체 8.4%(DP2-S 4px 이내 경계 4.2%) 대비 DP2-S "번짐" 경계에서 26.8%(6.4배)로, 잔여 번짐의 최소 1/4은 LiDAR 오류였다.

<!-- top -->
<!-- figure fig6_failures.png width=full -->
그림 9. BBD 악화 대표 사례(주행당 1장, 빨간색은 악화된 LiDAR 점). 세부 구조가 복잡하고 LiDAR 인식도 불분명한 배경 영역에서 teacher의 오차가 student로 전달되었다.
<!-- /top -->

## 6.3 Teacher 오류 전달 및 실패 사례

DP2-H+가 LiDAR와 1.25배 이상 차이 나는 픽셀(전체의 5.4%)을 세 모델(Baseline·DP2-S·BBD)에서 공통으로 비교하고 과적합을 점검한 결과, 평평한 영역 오차는 오히려 줄어(0.091→0.084) 평평한 영역까지 teacher 예측을 그대로 따라가는 현상은 없었고 학습·검증 간 teacher loss 차이(0.011–0.018)도 커지지 않아 과적합은 없었다. 반면 두 모델이 같은 방향으로 틀린 비율(64.7%→68.1–68.4%)과 오차 상관(0.64→0.71)은 상승했다. 697장 중 약 30%에서 BBD가 나빴으며, 악화 폭이 큰 상위 8장 중 6장은 DP2-S 자체가 baseline보다 틀린 장면으로, 주로 길가 수목·울타리처럼 세부 구조가 복잡하고 LiDAR 깊이 인식도 불분명한 배경 영역이었다(그림 9). 이러한 영역에서 teacher가 복잡한 배경 무늬를 깊이 경계로 잘못 인식한 오류(그림 5 (c))가 student로 그대로 전달된 것이다.

# 7. 한계 및 결론

## 7.1 한계와 향후 연구

**외부 모델 의존 및 teacher 오류 전달.** Depth Pro 2에 의존하므로 순수 자기지도 학습이 아니며, 세부 구조가 복잡해 LiDAR 인식도 불분명한 영역이나 모호한 경계에서는 teacher의 오류가 그대로 전달된다. 향후에는 스테레오 일관성·경량 분할로 외부 teacher를 대체하거나, photometric loss와 teacher의 일치도에 따라 픽셀마다 증류 가중치를 줄이는 신뢰도 기반 방식을 적용할 수 있다.

**실험·평가 한계.** Self-teacher 대조군(적용 면적 9.0%)과 위치 섞기는 30 epoch 1회 학습이고 영상 전체는 5 epoch만 수행해 6.1절 기여 비율은 대략적인 참고 값이다. 또한 예비 비교와 teacher(S) 선택에 Eigen test를 사용했으며, 차량 윤곽의 잔여 번짐(25–26%)과 다른 데이터셋에서의 성능 확인은 향후 과제다.

## 7.2 결론

본 프로젝트는 Lite-Mono의 경계 번짐이 decoder 구조보다 photometric loss의 경계 모호성에서 비롯됨을 확인하고, Offline Knowledge Distillation의 teacher(Depth Pro 2)가 예측한 정규화 깊이 구조를 경계 영역(±4px, 약 21%)에만 증류하는 BBD를 적용했다. BBD는 추론 파라미터(3.07M)·연산량(5.03G)·추론 시간을 늘리지 않고 30 epoch 2회 평균에서 baseline 대비 AbsRel 8%(0.107→0.099)·SqRel 22% 감소, 경계 정확률 14%p 향상(25%→39%), 번짐 10%p 감소(28%→18%)를 달성해 teacher DP2-S(0.108)와 Lite-Mono-8M(0.101)을 모두 앞섰다. 비교 실험을 통해 AbsRel 개선의 약 81%는 teacher의 경계 지식에서, 경계 정확률 개선의 약 35%는 실제 경계 위치에 맞춘 증류에서 왔음을 확인했으며, photometric loss와 teacher 경계 구조가 서로 보완되면서 경량 모델의 효율을 그대로 유지한 채 경계 번짐을 크게 줄일 수 있음을 보였다.

# 참고문헌

<!-- refs -->
[1] C. Godard, O. Mac Aodha, M. Firman, and G. J. Brostow, "Digging Into Self-Supervised Monocular Depth Estimation," ICCV, 2019.
[2] N. Zhang, F. Nex, G. Vosselman, and N. Kerle, "Lite-Mono: A Lightweight CNN and Transformer Architecture for Self-Supervised Monocular Depth Estimation," CVPR, 2023.
[3] A. Geiger, P. Lenz, C. Stiller, and R. Urtasun, "Vision meets Robotics: The KITTI Dataset," IJRR, 2013.
[4] D. Eigen, C. Puhrsch, and R. Fergus, "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network," NeurIPS, 2014.
[5] T. Zhou, M. Brown, N. Snavely, and D. G. Lowe, "Unsupervised Learning of Depth and Ego-Motion from Video," CVPR, 2017.
[6] R. Garg, V. Kumar B.G., G. Carneiro, and I. Reid, "Unsupervised CNN for Single View Depth Estimation: Geometry to the Rescue," ECCV, 2016.
[7] P. Hu, M. Mihajlovic, L. Duong, L. Lipson, W. Dong, A. Delaunoy, S. R. Richter, and V. Koltun, "Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth," arXiv:2611.26603, 2026.
[8] J. Liu, L. Kong, B. Li, Z. Wang, H. Gu, and J. Chen, "Mono-ViFI: A Unified Learning Framework for Self-supervised Single- and Multi-frame Monocular Depth Estimation," ECCV, 2024.
[9] X. Lyu, L. Liu, M. Wang, X. Kong, L. Liu, Y. Liu, X. Chen, and Y. Yuan, "HR-Depth: High Resolution Self-Supervised Monocular Depth Estimation," AAAI, 2021.
[10] S. Pillai, R. Ambruș, and A. Gaidon, "SuperDepth: Self-Supervised, Super-Resolved Monocular Depth Estimation," ICRA, 2019.
[11] X. Chen, R. Zhang, J. Jiang, Y. Wang, G. Li, and T. H. Li, "Self-Supervised Monocular Depth Estimation: Solving the Edge-Fattening Problem," WACV, 2023.
[12] C. Liu, J. Li, S. Zhang, C. Liu, J. Li, and X. Zhang, "BoRe-Depth: Self-supervised Monocular Depth Estimation with Boundary Refinement for Embedded Systems," arXiv:2511.04388, 2025.
[13] R. Ranftl, A. Bochkovskiy, and V. Koltun, "Vision Transformers for Dense Prediction," ICCV, 2021.
[14] J. Uhrig, N. Schneider, L. Schneider, U. Franke, T. Brox, and A. Geiger, "Sparsity Invariant CNNs," 3DV, 2017.
[15] A. Luginov and M. Shahzad, "NimbleD: Enhancing Self-supervised Monocular Depth Estimation with Pseudo-labels and Large-scale Video Pre-training," ECCV Workshops, 2024.
[16] R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, and V. Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer," TPAMI, 2022.
[17] G. Hinton, O. Vinyals, and J. Dean, "Distilling the Knowledge in a Neural Network," NIPS Deep Learning Workshop, 2015.
[18] M. Poggi, F. Aleotti, F. Tosi, and S. Mattoccia, "On the Uncertainty of Self-Supervised Monocular Depth Estimation," CVPR, 2020.
[19] A. Pilzer, S. Lathuilière, N. Sebe, and E. Ricci, "Refine and Distill: Exploiting Cycle-Inconsistency and Knowledge Distillation for Unsupervised Monocular Depth Estimation," CVPR, 2019.
[20] L. Yang, B. Kang, Z. Huang, X. Xu, J. Feng, and H. Zhao, "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data," CVPR, 2024.
[21] C.-Y. Wu, J. Wang, M. Hall, U. Neumann, and S. Su, "Toward Practical Monocular Indoor Depth Estimation," CVPR, 2022.
[22] J. Watson, M. Firman, G. J. Brostow, and D. Turmukhambetov, "Self-Supervised Monocular Depth Hints," ICCV, 2019.
[23] M. Ramamonjisoa, Y. Du, and V. Lepetit, "Predicting Sharp and Accurate Occlusion Boundaries in Monocular Depth Estimation Using Displacement Fields," CVPR, 2020.
[24] L. Talker, A. Cohen, E. Yosef, A. Dana, and M. Dinerstein, "Mind The Edge: Refining Depth Edges in Sparse-Supervised Monocular Depth Estimation," CVPR, 2024.
<!-- /refs -->
