---
type: literature
title: AI 연구 지침 비교
description: 외부 연구 절차를 JEPA 실험에 적용한 이유와 한계
tags: [jepa, methodology]
timestamp: 2026-12-15T12:54:36Z
---

# AI 연구 지침 비교

2026-12-15에 검토한 세 저장소의 MIT 지침에서 방법을 선별했다. 아래 링크는 각각의 기본 브랜치를 가리키므로 이후 내용이 달라질 수 있다. 외부 스킬을 설치하거나 원문을 배포하지 않고 [프로젝트 지침](../../RESEARCH.md)을 한국어로 작성했다.

| 검토 자료 | 채택한 방법 | JEPA 적용 시 주의점 |
|---|---|---|
| Karpathy [program.md](https://github.com/karpathy/autoresearch/blob/master/program.md) | 학습 변경 범위 제한, 고정 예산, 기준선과 실패 기록 | 공유 장비에서 무기한 반복하지 않는다. 단일 점수로 채택하면 탐색 표본에 과적합할 수 있다. |
| Orchestra [아이디어 발굴](https://github.com/Orchestra-Research/AI-Research-SKILLs/blob/main/21-research-ideation/brainstorming-research-ideas/SKILL.md) | 실패 경계와 상충하는 관측에서 질문 도출 | 분산이 늘고 랭크가 낮아지는 경우부터 설명한다. |
| Orchestra [논문 작성](https://github.com/Orchestra-Research/AI-Research-SKILLs/blob/main/20-ml-paper-writing/ml-paper-writing/SKILL.md) | 인용 검증과 주장별 근거 연결 | 외부 실험과 내부 재현 수치를 구별한다. |
| K-Dense [가설](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/hypothesis-generation/SKILL.md)과 [비판적 검토](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/scientific-critical-thinking/SKILL.md) | 관측을 고정하고 경쟁 설명과 교란 요인을 비교 | 정지 예측이나 평가기 용량으로 설명 가능한 결과를 분리한다. |
| K-Dense [통계 분석](https://github.com/K-Dense-AI/scientific-agent-skills/blob/main/skills/statistical-analysis/SKILL.md) | 분석 가정, 효과 크기와 불확실성 보고 | 세 시드에서는 개별 차이를 공개하고 탐색적 기술 통계로 한정한다. |

이 자료들은 작업 방법의 출처다. JEPA 학습법의 성능을 입증하는 근거는 각 실험에서 별도로 검토한다.
