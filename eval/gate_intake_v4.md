# 질문 해석 v4 관문 (12-01 고정 — v4 실행 전, 사용자 결정 · 평가 시니어 권장 "워크플로만 짝지어 비교")

> 새 held-out(1b28627) 42문항에서 워크플로 경로의 baseline(v3.1 + 0단계, 170453c)과 v4를 같은 문항으로 비교한다. 아래를 모두 만족할 때만 v4를 채택한다.
> ① 7개 기준 정확: v4만 맞힌 문항 수 − baseline만 맞힌 문항 수 ≥ +3
> ② 대조 12문항: v4가 baseline보다 더 틀린 문항이 1개 이하
> ③ 물은 표현 칸 채움: v4 ≥ baseline
> ④ dev 워크플로 46문항: 회귀 0
> 하나라도 실패하거나 동률이면 baseline을 유지한다. 에이전트 경로는 held-out에서 측정하지 않았다고 보고에 적는다. n=30이므로 결과는 방향성 판단이며, 통계적으로 유의한 개선이라고 주장하지 않는다.

## 측정 방법 (위 문구를 기계적으로 적용하기 위한 정의, 실행 전에 고정)

- 코드: v4 = 50f2324 (`INTAKE_PROMPT_TAG=v4`), baseline = 같은 코드에 `INTAKE_PROMPT_TAG=v3.1` (v4 커밋은 v3.1 경로를 바꾸지 않음 — 저장 출력 재실행 결과가 170453c 때와 같음)
- 실행: `eval/intake_v2_runner.py --graph workflow --no-build --no-early-stop`, 각 실행을 `eval/cost_meter.py`로 감쌈
- 7개 기준 정확 (H01–H30): 그 문항의 최종 `user_needs`(정렬)가 정답 `needs`와 같으면 맞음
- 대조 (K01–K12): 최종 `user_needs`가 비어 있으면 맞음 (7개로 끌려오지 않음). "더 틀린 문항" = baseline은 맞고 v4는 틀린 문항
- 물은 표현 칸 채움: 42문항 중 `asked_terms`가 비어 있지 않은 문항 수 (러너의 '채움률'과 같은 정의)
- ④ dev 회귀: dev 46(`--split dev`)에서 기준선 `eval/stage_logs/v31_dev_intake_workflow.json`(v3.1) 대비 L1 · L2 · L3 중 하나라도 통과 → 실패로 바뀐 문항 수. S14는 v3.2 관문과 같이 --no-build로 측정 불가라 L3 회귀 수에서 뺌
- 순서: 작은 시험(옛 dev Q07 · Q14 · Q15 · Q17 · Q20, 워크플로) → dev 46 → (④ 통과 시에만) 새 held-out baseline · v4 각 1회. dev에서 회귀가 있으면 멈추고 보고
- held-out은 한 번만, 결과를 보고 다시 고치지 않는다. 이후 관문 해석은 바꾸지 않는다
- 보고: 문항별 짝 결과표(둘 다 맞음 · v4만 · baseline만 · 둘 다 틀림), ①~④ 판정, 누적 금액

## 판정 (12-01, 사용자 결정 A — 여기서 끝)

④ 실패(X01 · T02) → baseline 유지. held-out 미사용. v4는 dev 채움 19→25/25로 빈 칸 문제를 풀었으나 제품 이름 칸 회귀.

- ①~③은 held-out을 돌리지 않아 판정 없음. 에이전트 경로도 측정하지 않음
- 운영 = v3.1 + 0단계. 새 held-out v3(1b28627)는 돌리지 않은 채 다음 개선용으로 보관
- 숫자 · 출처 · 비용 · 다음 과제: `eval/stage_logs/intake_final_summary.md`
