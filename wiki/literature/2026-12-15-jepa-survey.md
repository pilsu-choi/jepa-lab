---
type: literature
title: JEPA 연구 계보와 속도 학습의 검증 조건
description: 2022년의 설계안부터 SADL과 TI-JEPA까지 실험 001에 비추어 읽기
tags: [jepa, collapse, dynamics]
timestamp: 2026-12-15T12:59:13Z
---

# JEPA는 언제 속도를 배울까?

[실험 001](../experiments/2026-12-15-001-review.md)에서는 학습 후 분산 제약을 적용한 모델의 다음 위치를 선형으로 읽을 수 있었지만 속도 R²는 낮았다. **다음 질문은 두 프레임을 볼 수 있을 때 입력과 목표 사이에 복제된 잡음이 속도 판독을 방해하는가**이다. [실험 002 설계](../experiments/2026-12-15-002-plan.md)는 물체 운동과 시간 간격을 고정하고 잡음을 공유하는 위치만 바꾼다.

## 세 갈래의 연구 계보

아래 화살표는 질문의 전개를 나타낸다. 모든 논문이 앞 모델을 직접 상속하는 것은 아니다. 연도는 최초 공개 기준이며 2021년 선행 연구 하나를 포함했다. 초록으로 표시한 논문은 세부 프로토콜과 시드 수를 확인하지 않았다. 행마다 링크에 원문 식별자가 있다.

### 1. 무엇을 예측하고 어떻게 행동할까?

| 연구와 확인 범위 | 기여 | 결론의 경계 |
|---|---|---|
| 2022 [A Path Towards Autonomous Machine Intelligence](https://openreview.net/pdf/315d43ba26f55357a84cec9a7ed15a6610094f79.pdf), JEPA와 계층적 월드 모델 설계 | 관측에서 추상화한 상태를 예측하고 비용에 따라 행동을 선택하는 구상 | 설계 제안이므로 성공률이나 시드 비교 대상에서 제외 |
| 2023 [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243), 초록 | I-JEPA가 이미지 내 문맥으로 가려진 영역의 특징을 예측 | 공간적 의미를 학습해도 시간 변화 검증은 별개 |
| 2024 [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471), 초록 | V-JEPA가 비디오 특징 예측을 학습하고 영상 및 이미지 과제로 평가 | 비디오 분류 점수에서 속도 판독 가능성을 추론할 수 없음 |
| 2025 [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985), 초록 | 관찰 영상 사전학습 이후 로봇 궤적으로 행동 조건부 예측과 계획을 검증 | 행동 데이터가 없는 실험 001로 계획 능력을 평가할 수 없음 |
| 2026 [INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models](https://arxiv.org/html/2607.26056), 도입부와 모델 설명 | 목표와 현재 표현을 사용해 탐색 없이 행동 블록을 산출 | 행동 감독과 제어 성공률이 필요한 별도 과제. 시드 미확인 |

### 2. 어떤 붕괴를 막을 수 있을까?

| 연구와 확인 범위 | 제약이 작용하는 대상 | 실험 001과의 차이 |
|---|---|---|
| 2021 [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906), 초록 | 두 뷰의 정합과 차원별 분산, 공분산을 함께 제어 | 파일럿은 표준편차 하한만 차용했다. 차원 간 복제 가능성이 남는다. |
| 2025 [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/html/2511.08544), 도입부 | SIGReg로 등방 가우스 분포에 맞추는 방향으로 제약 | 분포 전체와 각 차원의 표준편차는 다른 검사다. |
| 2026 [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/html/2603.19312), 초록 | 픽셀에서 다음 임베딩 예측과 가우스 정규화를 함께 학습 | 서로 다른 구현의 안정성을 비교하려면 정규화 위치와 백엔드를 맞춰야 한다. |
| 2026 [When Does LeJEPA Learn a World Model?](https://arxiv.org/html/2605.26379), 초록과 도입부 | 정상적 가법 잡음 전이 등 특정 조건에서 가우스 잠재변수의 선형 식별성을 분석 | 실험 001의 균등분포 초기 위치와 등속 궤적에 이 보장을 적용할 수 없다. 이론 주장에는 시드 수가 해당되지 않는다. |
| 2026 [SADL: On the Demand-Supply Geometry of Representation Collapse](https://arxiv.org/html/2611.21596), §4.1–4.2, 표 1 | 프로젝터 출력 Z의 요구를 인코더 H가 충족하지 못할 때 H에 직접 제약 | 파일럿에는 해당 프로젝터가 없으며 아래 판정에 필요한 통계를 저장하지 않았다. |

**SADL의 0%를 읽는 법.** 논문은 고정 평가 표본에서 H의 전체 에너지 중 표본 사이 변동이 차지하는 비율을 계산한다. 학습 종료 시 이 비율이 0.05 미만이면 붕괴, 0.05 이상 0.5 미만이면 저하로 분류한다. 0.5 이상에서도 공식 성공률이 30% 미만이면 과도한 정규화로 분류한다. Flash와 SIGReg를 쓴 별도 진단에서 2 epoch 종료 시 10개 중 5개가 붕괴했고 SADL 적용 후 0개였다. 주 성능 비교는 설정별 학습 시드 3개와 체크포인트별 과제당 300 에피소드다. 두 분모를 혼용하지 않는다. [공식 저장소](https://github.com/zju3dv/SADL)의 시드별 제어 결과도 별도 항목이다.

유효 랭크는 중심화한 뒤 분산이 몇 방향에 분포하는지를 나타낸다. 모든 표본에 같은 큰 벡터를 더해도 유효 랭크는 그대로지만 변동 에너지 비율은 작아진다. 파일럿의 랭크와 표준편차로 SADL 붕괴율을 역산할 수 없다. 공개 당시의 포괄적 해결 주장은 이 측정의 범위를 넘으므로 근거에서 제외했다.

### 3. 다양성이 남아도 어느 정보가 사라질까?

| 가까운 선행 연구 | 비교 조건과 근거 | 우리 질문과 겹치는 부분 |
|---|---|---|
| 2022 [Joint Embedding Predictive Architectures Focus on Slow Features](https://arxiv.org/html/2211.10831), 그림 3·5 | 움직이는 점에 고정 또는 매 시점 바뀌는 잡음을 넣고 VICReg·SimCLR 기반 JEPA와 복원 모델을 비교했다. 17시점 위치 RMSE와 시드 3개의 변동을 보고했다. | 점과 배경을 바꾸는 실험 자체는 선행 사례가 있다. 위치 오차와 속도 R²는 직접 비교할 수 없다. |
| 2026 [Contrast Encodes Inductive Bias: Separating Slow Noise from Dynamics in Predictive Representation Learning](https://arxiv.org/abs/2606.07770), 초록 | 궤적 사이에서 음성 표본을 뽑는 대조 목적의 느린 잡음 선호를 분석 | 파일럿에는 명시적인 음성 표본이 없어 같은 원인이라고 단정하기 어렵다. |
| 2026 [LRC-JEPA: Disentangling Dynamics and Residual Context for Efficient World Models](https://arxiv.org/abs/2609.34375), 초록 | 행동에 따른 변화와 예측 가능한 시각 문맥이 제한된 표현 용량을 두고 경쟁하는 문제를 다룬다. | 배경과 동역학의 분리라는 일반적 아이디어는 이미 있다. |
| 2026 [MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space](https://arxiv.org/html/2609.23881), 초록·§2 | DISReg가 차분 이미지의 임베딩을 예측하도록 유도한다. 시드 미확인 | 차분은 배경 잡음 변화도 포함한다. 차분 학습만으로 물체의 속도 보존을 주장할 수 없다. |
| 2026 [Frozen in a Frame: The Velocity Blind Spot in JEPA World Models](https://arxiv.org/html/2610.04585), 그림 1·3, 표 3, 부록 A·D | RateIdent의 판독, 반대 속도 분기, 계획 평가와 TI-JEPA의 명시적 운동 코드를 제안한다. 기억 조건을 맞춘 기준선과 비교하며 부록 D에 일부 독립 두 번째 시드 결과가 있다. | 단일 프레임에 운동 단서가 없으면 같은 장면의 두 속도를 구별할 수 없다. 두 프레임 입력과 반대 속도 검사는 이미 다뤘다. [공식 코드](https://github.com/OliverZ-dot/TI-JEPA)도 명시적 차분을 사용한다. |

## 실험 001에서 바로 확인되는 함정

[생성식](../../pilot.py)에서 한 축의 시작점 X와 속도 V는 독립이며 분산은 각각 16/3과 1/3이다. 다음 위치 X+2V의 분산은 20/3이다. 마지막 정답 위치 X+V를 그대로 쓰면 오차는 V이므로 모집단 R²는 **1 − (1/3)/(20/3) = 0.95**다. 첫 위치 X만 복사해도 0.80이다. 정답 좌표를 쓰는 이론적 참고치이며 이미지 입력 모델과의 공정한 성능 비교에는 사용할 수 없다.

또한 마지막 위치와 속도의 공분산은 1/3이다. 마지막 정답 위치만으로 속도를 최적 선형 회귀해도 R²는 1/17이다. 실험 002에서는 마지막 위치를 먼저 뽑고 그와 독립인 속도를 배정한다. 이때 정지 가정의 속도 R²는 모집단에서 0이다.

## 검색 범위와 남은 불확실성

2026-12-15 UTC에 OpenReview, arXiv 원문과 저자 저장소를 대상으로 목적에 맞게 선별했다. 검색어는 `JEPA velocity moving dots position velocity probing dynamics shortcut collapse`, `JEPA predictive nuisance background shortcut temporal correlation slow features world models`, `LeJEPA LeWorldModel collapse` 및 각 제목이다. MotionJEPA의 참고문헌도 역추적했다. 일반 영상 분류 순위, 출처가 불명확한 게시물과 중복 소개 글은 제외했다.

이 글은 범위를 좁힌 문헌 조사다. 코드 저장소의 설명과 논문을 대조했지만 특정 릴리스의 실행 재현이나 모든 출판본의 변경 이력 검토는 수행하지 않았다. 공유 잡음의 시간 위치를 바꾸는 실험은 연구 후보이며 최초성은 미확정이다.
