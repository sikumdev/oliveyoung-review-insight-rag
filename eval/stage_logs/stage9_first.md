# 워크플로 대 에이전트 측정 (3회 실행)

| 지표 | 워크플로 (v1) | 에이전트 (v2) |
|---|---|---|
| ① 조합 질문 처리율 | 3/30 (10%) | 30/30 (100%) |
| ② 단일 질문 일치율 (워크플로 기준) | 47/48 (98%) · 다른 문항 ['R14'] | 35/48 (73%) · 다른 문항 ['R02', 'R05', 'R14', 'R15', 'R20'] |
| ③ 경로 일관성 (3회 같은 도구 순서) | 25/26 (96%) | 25/26 (96%) |
| ④ 숫자 보존 (답변 숫자가 블록에 있음) | 925/925 (100%) | 1073/1073 (100%) |
| ⑤ 불필요한 도구 호출 수 (단일) | 3 | 22 |
| ⑤ 되묻기 중복 수 | 0 | 0 |
| ⑤-2 범위 밖: 도구 0번 + 안내 문구 | 24/27 (89%) | 23/27 (85%) |
| ⑤-2 범위 안을 도구 없이 답한 수 | 0 | 0 |
| ⑥ 평균 응답 시간 (대화당) | 6.9s | 10.9s |
| ⑥ 평균 LLM 호출 (대화당) | 1.80 | 4.45 |
| ⑥ 평균 토큰 (대화당) | 14,582 | 22,871 |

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

## 에이전트가 더 나빴던 지표의 원인 (첫 측정 뒤 수정)
- ② 일치율 73%: R05(빈 답) · R20(비교 되묻기에 "몰라요") — 에이전트가 직전 되묻기의 답을 다른 도구로 처리하거나 답하지 않음
  → 직전에 도구가 물었으면 같은 도구를 다시 부르라는 안내를 문맥에 붙임 (pending_tool)
  R20에서는 사용자가 말하지 않은 '구달'을 지어내 비교 → 도구 안 검사로 "사용자가 말하지 않은 제품" 거절
  R14 · R15: 워크플로가 "달바 어때?"를 가끔 '기타'로 분류(코드 규칙 보강) / 없는 제품은 두 그래프 모두 안내(측정 키만 다름)
- ⑤ 불필요한 도구 호출 22: 되묻기 턴과 답 턴의 호출을 대화 단위로 합쳐 센 측정 오류가 대부분 → 턴 단위로 세도록 고침
- ⑤-2 범위 밖: "선크림 언제 발라야 해?" · "비타민C 세럼 추천해줘"에 에이전트가 추천 도구를 부름
  → 선크림이 아닌 제품 요청은 도구가 out_of_scope로 돌려줌, 프롬프트 범위 예시 보강, 되돌림 메시지를 사용자 말로 읽던 버그 수정
