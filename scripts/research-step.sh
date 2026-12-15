#!/usr/bin/env bash
# One bounded Codex session. A scheduler may invoke this script repeatedly.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
state="$(git rev-parse --absolute-git-dir)/research-step"
mkdir -p "$state"
exec 9>"$state/lock"
flock -n 9 || exit 0
[[ ! -e "$state/paused" ]] || exit 0
[[ "$(git branch --show-current)" == dev ]] || exit 1
[[ -z "$(git status --porcelain)" ]] || { echo "dev has uncommitted changes"; exit 1; }
if [[ "${1:-}" == --check ]]; then
    command -v codex
    test -s wiki/log.md
    test -s RESEARCH.md
    exit 0
fi
[[ $# == 0 ]] || exit 2
run="$(mktemp -d "$state/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")"
printf '%s\n' "$run"
timeout --kill-after=60s 50m codex exec --approve-for-me --ephemeral --color never \
    -C "$PWD" -o "$run/report.md" - >"$run/session.log" 2>&1 <<'PROMPT'
jepa-lab에서 사용자가 요청한 자율 연구를 한 단계 진행하라. 저장소 밖의 다른 프로젝트는 건드리지 않는다.
AGENTS.md, RESEARCH.md, wiki/log.md, 최근 계획·결과, git worktree list와 진행 중인 작업을 확인한다.
이전 실행의 미완료 단계가 있으면 해당 단계만 복구하거나 검증한다. 다른 사람의 변경과 충돌하면 중단한다.
이미 완료한 실험을 반복하지 않는다. 최근 결과가 제안한 가장 중요한 미해결 질문 하나를 택한다.
EXP-004 다음에는 학습 중간의 속도 판독 변화와 표현 스펙트럼을 함께 측정하는 방안을 우선 검토한다.
실험이 적절하면 가설, 반례, 판단 기준, 표본 분할과 실행 상한을 먼저 커밋한다. 이어서 구현, 측정, 검증, 분석을 수행한다.
공용 pgx의 여유와 중복 작업을 확인하고 GPU는 한 번에 하나, 총 30분 이내로 제한한다. 기존 이미지와 합성 데이터만 사용한다.
기존 결과를 덮어쓰지 않는다. 유료 자원 사용, 다른 작업 중단, 권한 확대, 비밀값 공개, 논문 제출은 금지한다.
접속이나 승인 문제로 막히면 권한을 우회하지 않는다. 가능한 독립 검증을 마치고 차단 원인을 보고한다.
성공과 실패를 모두 한국어 위키에 기록하고 다음 질문을 하나 남긴다. 독립적인 증거가 부족한 결과는 탐색으로 표시한다.
테스트와 공개 전 검토를 마친 변경만 dev에 병합하고 기존 origin이 pilsu-choi/jepa-lab일 때만 일반 push한다.
자기 자신, 예약 서비스, 자동화 지침은 수정하지 않는다. 추가 에이전트를 시작하지 않는다.
최종 보고에는 측정값, 한계, 커밋, 남은 질문 및 차단 사항을 한국어로 적는다.
PROMPT
