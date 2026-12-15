# JEPA 연구 원칙

연구 질문은 “표현의 다양성이 증가할 때 어떤 상태와 변화가 추가로 읽히는가?”이다. [작업 지침](AGENTS.md)은 저장소 운영을, 이 문서는 결론을 내릴 때 필요한 근거를 다룬다.

## 요청에 맞는 스킬

저장소 루트에서 아래 요청을 사용할 수 있다. 스킬이 목록에 보이지 않으면 링크한 파일을 직접 읽어 적용한다. 단계별로 필요한 작업만 수행한다.

| 단계 | 요청 예시 |
|---|---|
| 선행 연구 | [`$literature-review`](.agents/skills/literature-review/SKILL.md) SADL의 붕괴 판정 기준과 실험 001의 지표가 비교 가능한지 원문에서 확인해 줘. |
| 가설 | [`$hypothesis-generation`](.agents/skills/hypothesis-generation/SKILL.md) 속도 R²가 낮은 이유를 서로 다른 예측으로 구별해 줘. |
| 설계 | [`$experiment-design`](.agents/skills/experiment-design/SKILL.md) 마지막 위치가 같은 두 궤적으로 정지 가정을 검증할 계획을 써 줘. |
| 실행 | [`$autoresearch`](.agents/skills/autoresearch/SKILL.md) GPU 실행 없이 분산 제약 가중치 두 후보의 탐색 계획만 검토해 줘. |
| 분석 | [`$statistical-analysis`](.agents/skills/statistical-analysis/SKILL.md) 실험 001에서 배경별로 시드를 짝지어 분산 제약 효과를 계산해 줘. |
| 반론 | [`$scientific-critique`](.agents/skills/scientific-critique/SKILL.md) 위치 점수가 동역학 학습을 입증한다는 주장을 반박할 대조군을 제안해 줘. |
| 집필 | [`$paper-writing`](.agents/skills/paper-writing/SKILL.md) 실험 001로 뒷받침되는 범위에서 결과 절을 써 줘. |
| 심사 | [`$peer-review`](.agents/skills/peer-review/SKILL.md) 초록의 각 주장과 표를 대조하고 수정 우선순위를 정해 줘. |

## 근거를 관리하는 방식

- 문헌에서 가져온 주장에는 원문 위치와 적용 조건을 붙인다. 관측, 해석, 미검증 예측을 구분한다. 연구자가 선호하는 결론과 배치되는 결과도 같은 기준으로 다룬다.
- 탐색에서 발견한 규칙을 확인하려면 가설과 분석 방법을 먼저 버전 관리한 뒤 미사용 궤적과 시드에서 검증한다. 결과를 본 뒤 바꾼 기준은 변경 이유와 함께 탐색으로 기록한다.
- 임베딩 표준편차, 유효 랭크, 선형 판독 성능, 예측기 자체의 미래 오차, 행동 계획 성공률을 구분한다. 한 지표의 개선을 다른 능력의 증거로 쓰려면 연결 실험이 필요하다.
- 긍정, 부정, 판단 유보의 근거를 모두 남긴다. 표본이 적어 차이를 찾지 못한 경우 동등성 결론을 유보한다. 실패한 실행은 성능 0으로 합산하지 않는다.

## 실험 기록 양식

[실험 위키](wiki/experiments/index.md)에 날짜와 실험 번호를 붙인다. 계획과 사후 분석의 시점을 분리한다.

| 시점 | 남길 내용 |
|---|---|
| 설계 | 질문, 탐색 또는 확인, 경쟁 설명별 예측, 주 지표와 방향, 최소 의미 있는 차이와 근거, 기각 및 불확실 판정 기준 |
| 실행 전 | 기준 커밋, 변경 범위, 대조군, 데이터 분할 단위, 시드, 계산 예산, 중단 조건, 평가기 버전 |
| 실행별 | 실행 ID, 코드 버전과 미커밋 차이, 환경, 명령, 설정, 소요 시간, 상태, 원자료 위치와 오류 |
| 분석 후 | 포함 및 제외 근거, 시드별 차이와 불확실성, 사후 변경, 반례, 남은 질문, 후속 검증 |

[실험 001 사후 분석](wiki/experiments/2026-12-15-001-review.md) · [외부 지침 검토](wiki/literature/2026-12-15-research-guidance.md)
