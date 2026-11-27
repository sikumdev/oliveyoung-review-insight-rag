# 워크플로 대 에이전트 측정 (3회 실행)

| 지표 | 워크플로 (v1) | 에이전트 (v2) |
|---|---|---|
| ① 조합 질문 처리율 | 3/30 (10%) | 30/30 (100%) |
| ② 단일 질문 일치율 (워크플로 기준) | 48/48 (100%) | 42/48 (88%) · 다른 문항 ['R15', 'R20'] |
| ③ 경로 일관성 (3회 같은 도구 순서) | 26/26 (100%) | 25/26 (96%) |
| ④ 숫자 보존 (답변 숫자가 블록에 있음) | 870/870 (100%) | 1122/1122 (100%) |
| ⑤ 불필요한 도구 호출 수 (단일 · 한 턴 2번 이상) | 0 | 1 |
| ⑤ 되묻기 중복 수 | 0 | 0 |
| ⑤-2 범위 밖: 도구 0번 + 안내 문구 | 21/27 (78%) | 27/27 (100%) |
| ⑤-2 범위 안을 도구 없이 답한 수 | 0 | 0 |
| ⑥ 평균 응답 시간 (대화당) | 7.3s | 10.8s |
| ⑥ 평균 LLM 호출 (대화당) | 1.86 | 4.47 |
| ⑥ 평균 토큰 (대화당) | 14,609 | 23,223 |

## 조합 질문별 불린 도구 (첫 실행)

| 질문 | 기대 | 워크플로 | 에이전트 (3회) |
|---|---|---|---|
| C1 지성인데 백탁 없는 거 추천해주고, 그중 1위랑 라운드랩 자작나무 수분 선크림 비교해줘 | recommend → compare | recommend | recommend → compare / recommend → compare / recommend → compare |
| C2 닥터지 그린 마일드 업 선이랑 구달 어성초 선크림 각각 어떤지 알려줘 | summarize → summarize | compare | summarize → summarize / summarize → summarize / summarize → summarize |
| C3 달바 퍼플 어떤지 알려주고, 그것 말고 순한 제품도 추천해줘 | summarize → recommend | - | summarize → recommend / summarize → recommend / summarize → recommend |
| C4 건성인데 촉촉한 거 추천해주고 1위 제품 리뷰도 요약해줘 | recommend → summarize | recommend | recommend → summarize / recommend → summarize / recommend → summarize |
| C5 닥터지랑 구달 비교하고 라운드랩 자작나무 수분 선크림도 어떤지 알려줘 | compare → summarize | compare | compare → summarize / compare → summarize / compare → summarize |
| C6 민감성인데 순한 거 추천해주고 1위랑 2위 비교해줘 | recommend → compare | recommend | recommend → compare / recommend → compare / recommend → compare |
| C7 풀리 쌀 세라 수분 선크림이랑 코스알엑스 물막 선세럼 각각 리뷰 요약해줘 | summarize → summarize | compare | summarize → summarize / summarize → summarize / summarize → summarize |
| C8 지성인데 안 끈적이는 거 추천해주고 가격도 알려줘 | recommend | recommend | recommend / recommend / recommend |
| C9 아누아 어성초 선크림 어때? 그리고 지성인데 비슷하게 촉촉한 거 추천해줘 | summarize → recommend | recommend | summarize → recommend / summarize → recommend / summarize → recommend |
| C10 구달이랑 닥터지 백탁 비교해주고 이긴 쪽 리뷰 요약해줘 | compare → summarize | compare | compare → summarize / compare → summarize / compare → summarize |

## 위 측정 뒤 고친 것과 해당 항목만 다시 잰 결과 (3회)
- 워크플로 범위 밖: "선크림 언제 발라야 해?"(조건 없는 해석 → 일반 답), "비타민C 세럼 추천해줘"(피부타입 되물음)
  → 범위 밖 판정 규칙 보강. 범위 밖 9문항: 워크플로 21/27 → 27/27, 에이전트 27/27
- 에이전트 R20("닥터지랑 비교해줘" → "몰라요"): 추천 도구로 새거나 같은 요약을 두 번 만듦
  → 비교 되묻기 뒤에는 비교 도구로만, 같은 턴 같은 제품 요약 중복 금지. R20 일치 2/3, 불필요한 호출 0
- R15(없는 제품)는 두 그래프 모두 "30개 제품에 없어요" 안내 — 측정 키만 달라 불일치로 셈
