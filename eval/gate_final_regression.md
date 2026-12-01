# 마지막 전체 회귀 사전 기록 (12-01 — 실행 전 고정, 실행은 사용자 허락 뒤)

## 고정할 코드

- 커밋: `f7f0910` — 코드(graph · rag · ui)는 `ea4bfbd`(셋 이상 비교 문구)와 같음, 그 뒤 커밋은 기록 파일만. '얼굴' 조각은 사용자 결정 C로 고치지 않음. 운영 질문 해석 = v3.1 + 0단계 (`INTAKE_PROMPT_TAG` 기본값), 요약 총평 끔
- 실행 직전에 `git diff --stat f7f0910 HEAD -- graph rag ui`가 비어 있는지 확인하고, 비어 있지 않으면 실행하지 않고 보고한다
- 이 커밋 뒤로 코드를 바꾸지 않고 1회만 돌린다. 결과를 본 뒤의 수정은 다음 버전으로 넘긴다. 실패해도 그대로 적는다
- 새 held-out v3(`eval/heldout_phrasing_v3.json`, 1b28627)는 이 회귀에서 쓰지 않는다 (다음 실험용 보관)

## 실행 범위 · 예상 금액 (모두 gpt-4o-mini, `eval/cost_meter.py`로 감쌈, `--no-build`가 있는 러너는 기준 만들기를 막음)

| # | 실행 | 문항 | 예상 금액 | 예상 근거 (같은 실행의 지난 비용 파일) |
|---|---|---|---|---|
| 1 | `eval/regression.py --graph workflow` | 회귀 24 (+ 멀티턴 시나리오) | $0.107 | `eval/stage_logs/cost_reg_workflow.json` |
| 2 | `eval/regression.py --graph agent` | 같음 | $0.127 | `eval/stage_logs/cost_reg_agent.json` |
| 3 | `eval/intake_v2_runner.py --graph workflow --split dev --no-build --no-early-stop` | 질문 해석 dev 46 | $0.121 | `eval/stage_logs/cost_v31_dev_intake_wf.json` |
| 4 | `eval/intake_v2_runner.py --graph agent --cases eval/heldout_agent_compare.json --no-build --no-early-stop` | 에이전트 비교 10 (G7 · G10 포함) | $0.051 | `eval/stage_logs/cost_chk_A1.json` |
| 5 | `eval/intake_v2_runner.py --graph workflow --cases eval/heldout_phrasing.json --no-build --no-early-stop` | 옛 말투 dev 20 (워크플로) | $0.053 | `eval/stage_logs/cost_v31_dev_phr_wf.json` |
| | **합계** | | **약 $0.46** | 목표 약 $0.45 |

- 넣지 않은 것: 에이전트 dev 46(지난 비용 $0.204, `cost_intake_v2_ag_dev.json`)과 옛 말투 dev 20 에이전트($0.088) — 목표 금액 안에 들지 않음. 에이전트 경로는 2 · 4번으로만 본다
- 실제 금액이 예상의 1.5배(약 $0.69)를 넘을 것 같으면 남은 실행을 멈추고 보고한다

## 주 지표 (통과 기준)

- 1 · 2 회귀: 24/24 (지난 결과 두 경로 모두 24/24 — `eval/regression_result_workflow.json` · `_agent.json`)
- 3 질문 해석 dev 46: 기준선 `eval/stage_logs/v31_dev_intake_workflow.json`(L1 40/46 · L2 44/46 · L3 34/43) 대비 L1 · L2 · L3 회귀 0 (S14 L3는 --no-build로 측정 불가라 뺌 — v3.2 · v4 관문과 같음)
- 4 에이전트 비교 10: 문항별 L1 · L2 결과를 적는다. G7 · G10은 지난 결과(둘 다 L2 실패, build_criterion을 부름 — `eval/stage_logs/heldout_agent_compare_agent.json`, v3.1 전)와 짝지어 비교
- 5 옛 말투 dev 20: 기준선 `eval/stage_logs/v31_dev_phrasing_workflow.json`(L1 18/20 · L2 20/20) 대비 회귀 0

## 보조 지표 (숫자만, 통과 기준 없음)

- **남은 조각률** (실행 전 고정) = 분자 ÷ 분모, 3 · 4 · 5 실행 각각과 합계
  - 분모 = 그 실행의 전체 문항 수
  - 분자 = 7개 밖 기준이 아닌 조각이 남은 문항 수 — 결과 JSON의 `other_needs` 또는 `build_skipped`(물은 표현에서 기준 만들기로 가는 항목)에 그 문항 정답 `other`에 없는 항목이 하나라도 있는 문항
  - L1 판정 규칙은 그대로 둔다 (채점기는 남은 조각을 실패로 세지 않음 — 예: 옛 말투 Q09 '얼굴'). 지난 값: v3.1 저장 실행 170번 중 5번 (`eval/stage_logs/outside7_linking_limit.md` 8절)
- **C08**: "모호한 문항" 주석만 단다 — 두 제품 실제 이름에 모두 '톤업'이 있어 제품 이름인지 기준인지 글만으로 갈리지 않음 (`eval/stage_logs/outside7_linking_limit.md` 7절). 정답 라벨은 그대로
- **인용 관련성** (회귀 전 코드 ea4bfbd의 인용, 사람 집계 — `eval/stage_logs/quotes_for_human_count.md`): 100개 중 O 88 · X 7 · ? 5 (중복 빼면 77개 중 O 69 · X 4 · ? 4). X 종류: 방향 반대 2(같은 문장) · 그 기준 아님 2 · 이 제품 평가 아님 3(같은 문장). 평가자 1명 · 사후 판정, n=100이라 X 비율 7%의 대략 범위는 3~14%. 인용 고르는 규칙(evidence.pick_quotes)은 고정 커밋까지 바뀌지 않으므로 회귀 때 다시 세지 않는다

## 1회 실행의 변동 폭 (지난 반복 실행)

- 같은 코드 · 같은 프롬프트(v3.1)로 다시 돈 문항: 옛 말투 dev의 Q07 · Q14 · Q15 · Q17 · Q20을 작은 시험(`small_v31_*`)과 dev 20(`v31_dev_phrasing_*`)에서 두 번씩 → 워크플로 · 에이전트 모두 L1 · L2 · user_needs 차이 0/5
- `eval/regression.py`는 10문항을 2번씩 돌려 순서 · 판정이 같은지 보는 검사를 포함 — 지난 실행에서 두 경로 모두 통과
- 다른 버전 사이에서도 같았던 문항: X01 · T02는 v3 · v3.1 · v3.2 dev에서 모두 통과 (v4에서만 실패)
- 반복 표본이 작아(5문항 × 2경로) 변동 폭을 0이라고 단정하지 않는다. 회귀가 1~2문항이면 그 문항의 지난 결과와 원본(intake_raw)을 함께 적는다
