---
type: runbook
title: 한 단계씩 이어가는 연구 실행기
description: 로컬 Codex의 중복 실행 방지와 상태 확인
tags: [automation, research]
timestamp: 2026-12-15T13:13:40Z
resource: scripts/research-step.sh
---

# 한 단계씩 이어가는 연구 실행기

[실행기](../../scripts/research-step.sh)는 로컬 Codex CLI와 기존 인증을 사용한다. 저장소를 복제하는 것만으로는 예약되지 않는다. 1회 실행은 최대 50분이고 PGX 실험 예산은 회당 30분 이내다. 별도 리눅스 사용자 예약 서비스가 실행기를 호출한다. 로컬 컴퓨터와 사용자 서비스가 작동하는 동안에만 실행되며 놓친 회차는 보충하지 않는다.

- 사전 검사는 `bash scripts/research-step.sh --check`로 한다. dev가 아닌 상태나 미커밋 변경이 있으면 실행하지 않는다.
- 실행 시 잠금과 기록은 메인 저장소의 `.git/research-step/`에 둔다. 회차별 report.md는 요약이고 session.log는 로컬 진단 기록이다. 버전 관리에 포함하지 않는다.
- 메인 저장소에서 `touch .git/research-step/paused`로 이후 실행을 막는다. 진행 중인 작업은 완료될 때까지 둔다. 예약 자체는 `systemctl --user stop jepa-lab-research.timer`로 멈춘다.
- 다음 예약은 `systemctl --user list-timers --all jepa-lab-research.timer`로, 최근 상태는 `journalctl --user -u jepa-lab-research.service -n 20`으로 확인한다.
- 로컬 변경 충돌, 인증 만료, 승인 거절, 사용량 한도나 원격 장비 점유로 회차가 차단될 수 있다. 실패 시 기존 기록과 미완료 작업부터 확인한다.
