# AGENTS.md — jepa-lab

## 작업 시작

- [README](README.md), [위키](wiki/index.md), [최근 기록](wiki/log.md)을 읽고 관련 실험의 가설과 한계를 확인한다.
- 단기 목표는 새로운 JEPA 학습법을 제안하고 검증해 논문으로 정리하는 것이다. 장기 목표는 행동 조건부 월드 모델이다.
- 기본 브랜치는 `dev`다. 새 작업은 `git worktree add ../jepa-lab-<task> -b <task> dev`로 분리한다. 검증 후 dev에 병합하고 작업 트리가 깨끗한지 확인한다.

## 실험과 검증

- 연구 작업은 [연구 원칙과 단계별 스킬](RESEARCH.md)을 확인한다. 선행 연구 검토는 wiki/literature에, 가설과 분석은 해당 실험 문서에 연결한다.

- 실험 전에 가설, 대조군, 기각 기준, 시드, 평가 지표를 적는다. 탐색 실험은 탐색이라고 표시하고 최종 검증 표본과 분리한다.
- 데이터 생성부터 평가까지 난수와 분할 방식을 기록한다. 비교 조건 간 초기화와 평가 표본을 맞춘다. 학습용 입력에 평가 정답이 섞이지 않는지 확인한다.
- 논문 수치, 직접 얻은 측정값, 추정을 구분한다. 재현 범위와 차이를 명시하고 실패한 실행과 반례도 보존한다.
- 공용 GPU에서 다른 작업을 중단하지 않는다. [실행 절차](wiki/runbooks/2026-12-15-pilot.md)를 따른다. 기존 시드 결과를 덮어쓰기 전에 별도 경로에 보존한다.
- 기본 검증은 `bash -n run.sh`, `python3 -m py_compile pilot.py summarize.py`, `python3 summarize.py`다. 학습 코드가 바뀌면 GPU에서 영향을 받는 조건을 재실행하고 결과 차이를 보고한다.

## 작업 기록과 공개

- 매 변경마다 한국어로 [작업 로그](wiki/log.md)에 UTC 날짜, 변경 이유, 검증 결과와 남은 질문을 적는다. 최신 항목을 위에 둔다.
- 위키 문서는 `분류/YYYY-MM-DD-주제.md`로 작성한다. 각 폴더의 index.md에 상대 링크를 추가한다. YAML 머리말에 type, title, description, tags, timestamp를 쓰고 코드 관련 문서에는 resource도 넣는다.
- 개념은 concepts, 실험은 experiments, 설계 결정은 decisions, 재실행 방법은 runbooks, 실패와 해석의 한계는 lessons에 남긴다.
- 공개 전에 README의 실행법과 수치를 확인하고 `git diff --cached --check`와 변경 파일 검토를 마친다. 인증값, 사설 주소, 개인 경로, 대형 가중치는 커밋하지 않는다.
