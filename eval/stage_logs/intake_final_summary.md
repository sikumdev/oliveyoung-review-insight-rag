# 질문 해석 개선 최종 정리 (12-01, 사용자 결정 A — 여기서 끝)

## 운영 버전

| 경로 | 질문 해석 프롬프트 | 출력 칸 | 0단계 활용형 맞춤 | 코드 위치 |
|---|---|---|---|---|
| 워크플로 | v3.1 (`INTAKE_PROMPT_TAG` 기본값) | IntakeResultV3 (asked_items + other_needs + needs), strict | 켬 (`needs.align_term`, 170453c) | `graph/nodes.py:82` `INTAKE_SYSTEM` |
| 에이전트 | v3.1 (같은 `INTAKE_SYSTEM`) | 같음 | 켬 (같은 `refine_needs`) | `graph/agent_tools.py:249` `INTAKE_SYSTEM` |

- v3.2(16b5fa8)는 관문 `eval/gate_intake_v32.md`를 못 넘어서 보관. v4(50f2324)는 관문 `eval/gate_intake_v4.md` ④를 못 넘어서 보관. 둘 다 `INTAKE_PROMPT_TAG`로만 켜짐
- 새 held-out v3(`eval/heldout_phrasing_v3.json`, 1b28627)는 **한 번도 돌리지 않음** — 다음 개선 때 쓸 깨끗한 시험지

## 숫자 (결과 JSON에서 다시 읽은 값)

### dev 워크플로 46 (`--split dev --no-build`)

| 버전 | L1 | L2 | L3 | 물은 표현 칸 채움 | 출처 |
|---|---|---|---|---|---|
| v3.1 (운영) | 40/46 | 44/46 | 34/43 | 19/25 | `eval/stage_logs/v31_dev_intake_workflow.json` |
| v4 (보관) | 41/46 | 42/46 | 35/42 | 25/25 | `eval/stage_logs/v4_dev_intake_workflow.json` |

- v4 회귀: X01 L2 · L3, T02 L2 (아래 다음 과제). S14 L3는 --no-build로 측정 불가라 셈에서 뺌 (관문 정의)

### 옛 말투 dev 20 (`eval/heldout_phrasing.json`, 12-01부터 dev)

| 경로 | L1 | L2 | 채움 | 출처 |
|---|---|---|---|---|
| 워크플로 v3.1 | 18/20 | 20/20 | 18/20 | `eval/stage_logs/v31_dev_phrasing_workflow.json` |
| 에이전트 v3.1 | 18/20 | 19/20 | 18/20 | `eval/stage_logs/v31_dev_phrasing_agent.json` |

### 옛 held-out v2 42 (`eval/heldout_phrasing_v2.json`, 실패를 열어 봤으므로 지금은 dev 전용)

| 경로 | 값 | 7개 기준 정확 (30) | 대조가 7개로 안 끌려옴 (12) | 칸 채움 | 출처 |
|---|---|---|---|---|---|
| 워크플로 | 저장값 | 17/30 | 11/12 | 23/42 | `eval/stage_logs/v31_heldout_phrasing_v2_workflow.json` |
| 워크플로 | 0단계 재실행 | 19/30 | 11/12 | 23/42 | `eval/stage_logs/v31_heldout_phrasing_v2_workflow.json` + `eval/intake_replay.py` |
| 에이전트 | 저장값 | 18/30 | 10/12 | 23/42 | `eval/stage_logs/v31_heldout_phrasing_v2_agent.json` |
| 에이전트 | 0단계 재실행 | 19/30 | 10/12 | 23/42 | `eval/stage_logs/v31_heldout_phrasing_v2_agent.json` + `eval/intake_replay.py` |

- '0단계 재실행' = 저장된 intake_raw로 `refine_needs`만 다시 돌린 값(LLM 안 부름). **본 뒤 고침, 저장 출력 재실행** — held-out 점수로 쓰지 않음
- 0단계로 살아난 표현: 워크플로 P04 · P06, 에이전트 P04 (모두 정답 기준). dev 파일들(dev 46 · 옛 말투 dev 2경로 · small 2경로)은 출력 변화 0 — `eval/stage_logs/intake_replay_step0.txt`
- 재실행 한계: 맞춤을 끄고 다시 돌려도 저장값과 다른 문항 3개(T04 여러 턴, 에이전트 Q12 · P13)가 있어, 비교는 같은 재실행끼리만 함

## 비용

**cost 파일 15개 합계 $0.98157 / 한도 $1.45**

(인수인계 G절의 '$0.94'는 반올림해 적은 값이었음 — 12-01 문서 세션 · 코딩 세션이 각각 파일을 더해 같은 합계 확인)

| cost 파일 | 금액 |
|---|---|
| `eval/stage_logs/cost_v3_dev_intake_wf.json` | $0.12017 |
| `eval/stage_logs/cost_v3_dev_phr_wf.json` | $0.05314 |
| `eval/stage_logs/cost_v3_dev_phr_ag.json` | $0.08717 |
| `eval/stage_logs/cost_small_v31_workflow.json` | $0.01296 |
| `eval/stage_logs/cost_small_v31_agent.json` | $0.02174 |
| `eval/stage_logs/cost_small_v21_workflow.json` | $0.01326 |
| `eval/stage_logs/cost_small_v21_agent.json` | $0.02374 |
| `eval/stage_logs/cost_v31_dev_phr_wf.json` | $0.05338 |
| `eval/stage_logs/cost_v31_dev_phr_ag.json` | $0.0876 |
| `eval/stage_logs/cost_v31_dev_intake_wf.json` | $0.12114 |
| `eval/stage_logs/cost_v32_dev_intake_wf.json` | $0.10867 |
| `eval/stage_logs/cost_v31_held_phr2_wf.json` | $0.09205 |
| `eval/stage_logs/cost_v31_held_phr2_ag.json` | $0.14824 |
| `eval/stage_logs/cost_small_v4_workflow.json` | $0.00413 |
| `eval/stage_logs/cost_v4_dev_intake_wf.json` | $0.03418 |

- 0단계 · held-out v3 작성 · v4 코드 · 관문 문서 · 'AI 작성' 표시 · 안내 문구 작업은 돈 0 (LLM은 가짜 또는 주소를 막고 실행)

## 다음 개선 과제 (코드는 고치지 않음 — NLU 시니어 진단)

1. **X01 — 30개에 없는 제품 이름을 비움**: `graph/prompts.py:304` products_mentioned 안내가 "비교/필터해석 시"로 범위가 묶여 있어, 규칙대로라면 '기타' 질문에서 이름을 비울 수 있음. v4는 '기타'로 분류하고 이름을 비워 코드 검색이 '데일리'로 제로이드 데일리를 잡음. 운영 v3.1도 같은 규칙이라 숨은 약점(v3.1은 규칙과 달리 이름을 넣어 통과). `graph/prompts.py:56` products_mentioned 칸에는 description이 없음
2. **T02 — 제품 이름 칸에 '어때?'까지 통째로**: v4의 "글자 그대로 · 말끝 안 바꿈" 지시(`graph/prompts.py:123`, `:404`)가 제품 이름 칸으로 번진 것으로 추정 (확인 안 함). asked_items에 요청하는 말 '비교'도 들어감
3. 위 두 실패 꼴은 다음 개선 때 새 dev 문항으로 만든다 (지금 만들지 않음)
