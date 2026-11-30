"""eval/ai_badge_check.py — 'AI 작성' 표시 (12-01 사용자 결정 A · B · C) 확인. 돈 0: 에이전트 LLM은 가짜, 질문 해석은 고정 값
  - B: 에이전트 마무리 문장 → final.ai = True, 추천 안내(코드 글)는 final.notice로 따로 (text에 섞지 않음)
  - C: 도구 없이 앞 답을 설명하는 글 → final.ai = True
  - 코드 글(범위 밖 안내)은 ai = False
  - A: 워크플로 비교 final 글에 conclusion을 넣지 않음 (nodes.py 소스 확인)
    python eval/ai_badge_check.py  → eval/stage_logs/ai_badge_check.json (마지막 final 이벤트들은 화면 캡처용으로도 씀)"""
import json
import os
import sys
import uuid

os.environ["OPENAI_API_KEY"] = "sk-blocked"               # 혹시 진짜 호출이 나가도 실패하게 (돈 0)
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
sys.path.insert(0, ".")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

import graph.agent_graph as AG  # noqa: E402
import graph.agent_tools as AT  # noqa: E402
from graph.nodes import NO_RECOMMEND_MESSAGE  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + json.dumps(detail, ensure_ascii=False)) if detail else "")


class FakeAgentLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


# 질문 해석(돈 드는 LLM)은 고정 값으로: 보습만 물음
AT.extract_needs_v1 = lambda state: (["보습"], ["보습"], [])
AT.v1_skin = lambda state: ("", "")


def run(text, replies):
    AG.ChatOpenAI = lambda **kw: FakeAgentLLM(messages=iter(replies))
    g = AG.build_agent_graph()
    finals = []
    for ev in g.stream({"messages": [HumanMessage(content=text)]}, {"configurable": {"thread_id": str(uuid.uuid4())}},
                       stream_mode="custom"):
        if isinstance(ev, dict) and ev.get("type") == "final":
            finals.append(ev)
    return finals[-1] if finals else {}


CLOSING = "다른 제품과 나란히 비교해 볼 수도 있어요."   # 평가 말은 _linking_only가 지우므로 연결 문장으로
call = lambda: AIMessage(content="", tool_calls=[{"name": "summarize_product", "args": {"product": "닥터지 그린 마일드"},
                                                  "id": "c1", "type": "tool_call"}])
f1 = run("닥터지 그린 마일드 보습 어때?", [call(), AIMessage(content=f"[[블록:1]]\n{CLOSING}")])
check("B 마무리 문장: ai=True · 코드 안내 없음", f1.get("ai") is True and f1.get("text") == CLOSING and not f1.get("notice"), f1)

f2 = run("닥터지 그린 마일드 보습 어때? 그리고 선크림 추천도 해줘", [call(), AIMessage(content=f"[[블록:1]]\n{CLOSING}")])
check("B 추천 안내는 notice로 따로, text는 AI 문장만", f2.get("ai") is True and f2.get("notice") == NO_RECOMMEND_MESSAGE
      and f2.get("text") == CLOSING and NO_RECOMMEND_MESSAGE not in f2.get("text", ""), f2)

f3 = run("닥터지 그린 마일드 보습 어때?", [call(), AIMessage(content="[[블록:1]]")])
check("B AI 문장이 비면 표시 없음 (ai=False)", f3.get("ai") is False and not f3.get("text"), f3)

EXPLAIN = "앞에서 말한 칭찬 비율은 그 기준을 말한 리뷰 중 칭찬한 리뷰의 비율이에요."
f4 = run("방금 그 비율은 무슨 뜻이야?", [AIMessage(content=EXPLAIN)])
check("C 도구 없이 앞 답 설명: ai=True", f4.get("ai") is True and f4.get("text") == EXPLAIN, f4)

f5 = run("오늘 날씨 어때?", [AIMessage(content="[범위 밖] 날씨는 몰라요")])
check("코드 글(범위 밖 안내)은 ai=False", f5.get("ai") is False and f5.get("kind") == "notool", f5)

src = open("graph/nodes.py", encoding="utf-8").read()
check("A 워크플로 final 글에 conclusion 없음", 'data.get("closing") or data.get("conclusion")' not in src
      and '"text": data.get("closing") or ""' in src)

json.dump({"results": RESULTS, "finals": {"B": f1, "B_notice": f2, "C": f4}}, open("eval/stage_logs/ai_badge_check.json", "w"),
          ensure_ascii=False, indent=1)
print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과")
