"""eval/stream_leak_check.py — 걸러지기 전 LLM 원문이 화면 이벤트로 나가지 않는지 (12-01 사용자 결정, 돈 0)
  - 가짜 에이전트 LLM이 마무리 글로 마크다운 원문(제목 · 목록 · 숫자 · 평가 문장)을 냄
  - 에이전트 화면이 받는 스트림(chat.html과 같은 stream_mode = custom)의 모든 이벤트에 그 원문이 없어야 함
  - final 글은 거른 연결 문장만 (AI 작성 표시)
  - 대조: messages 모드를 받으면 원문이 나감 → 시험이 새는 것을 잡을 수 있음을 확인
  - chat.html이 messages 모드를 받지 않고, 글자 스트림을 그리는 코드가 없는지 (소스)
    python eval/stream_leak_check.py → eval/stage_logs/stream_leak_check.json"""
import json
import os
import re
import sys
import uuid

os.environ["OPENAI_API_KEY"] = "sk-blocked"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
sys.path.insert(0, ".")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

import graph.agent_graph as AG  # noqa: E402
import graph.agent_tools as AT  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + json.dumps(detail, ensure_ascii=False)) if detail else "")


class FakeAgentLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


AT.extract_needs_v1 = lambda state: ([], [], [])
AT.v1_skin = lambda state: ("", "")

RAW_MARKERS = ["### 🏆 가짜결과", "가짜평점: 9.9", "- **가짜목록**", "가짜 제품이 훨씬 촉촉해요"]
LINK = "다른 기준으로도 나란히 비교해 볼 수 있어요."
RAW = ("두 제품을 비교해 봤어요.\n### 🏆 가짜결과\n- **가짜목록** 가짜평점: 9.9 · 리뷰 수: 12,345건\n"
       "[[블록:1]]\n가짜 제품이 훨씬 촉촉해요.\n" + LINK)
Q = "닥터지 그린 마일드랑 라운드랩 자작나무 수분 비교해줘"


def run(modes):
    call = AIMessage(content="", tool_calls=[{"name": "compare_products",
                                              "args": {"products": ["닥터지 그린 마일드", "라운드랩 자작나무 수분"]},
                                              "id": "c1", "type": "tool_call"}])
    AG.ChatOpenAI = lambda **kw: FakeAgentLLM(messages=iter([call, AIMessage(content=RAW)]), disable_streaming=True)
    g = AG.build_agent_graph()
    evs = []
    for ev in g.stream({"messages": [HumanMessage(content=Q)]}, {"configurable": {"thread_id": str(uuid.uuid4())}},
                       stream_mode=modes):
        evs.append(ev)
    return evs


def dump(e):
    return json.dumps(e, ensure_ascii=False, default=str)


ui = run(["custom"])          # chat.html이 에이전트에서 받는 stream_mode 그대로
ui_text = "\n".join(dump(e) for e in ui)
custom = [e[1] for e in ui if isinstance(e, tuple) and e[0] == "custom"]
custom_text = "\n".join(dump(e) for e in custom)
finals = [e for e in custom if isinstance(e, dict) and e.get("type") == "final"]
f = finals[-1] if finals else {}
check("에이전트가 받는 스트림 전체(네트워크)에 원문 조각 없음", not [m for m in RAW_MARKERS if m in ui_text],
      [m for m in RAW_MARKERS if m in ui_text])
check("final 글 = 거른 연결 문장만 (원문 조각 없음 · 연결 문장 있음) · AI 작성",
      LINK in f.get("text", "") and not [m for m in RAW_MARKERS if m in f.get("text", "")] and f.get("ai") is True, f)
check("블록 이벤트는 나감 (코드 표 · 숫자는 블록으로)", any(isinstance(e, dict) and e.get("type") == "block" for e in custom))
msg = run(["custom", "messages"])
msg_text = "\n".join(dump(e) for e in msg)
check("대조: messages 모드를 받으면 원문이 나감 (시험이 잡을 수 있음)", any(m in msg_text for m in RAW_MARKERS))
upd = run(["custom", "updates"])
check("대조: updates 모드에도 원문이 실림 → 에이전트는 updates를 받지 않아야 함", any(m in "\n".join(dump(e) for e in upd) for m in RAW_MARKERS))
src = open("ui/chat.html", encoding="utf-8").read()
line = re.search(r"const body = \{ assistant_id: assistant, stream_mode: (.*)\};", src)
m = line.group(1).strip() if line else ""
check("chat.html: messages 모드 없음 · 에이전트는 custom만 · updates는 워크플로만", line and "messages" not in m
      and m == "assistant === 'oliveyoung_chatbot' ? ['custom', 'updates'] : ['custom']", m)
check("chat.html: 글자 스트림을 그리는 코드 없음 (messages/partial · streamText)",
      "messages/partial" not in src and "streamText" not in src)
check("chat.html: updates는 __interrupt__만 씀", re.search(r"event === 'updates'\)\s*\{\s*const intr = p\.__interrupt__", src) is not None)
json.dump({"results": RESULTS, "final": f}, open("eval/stage_logs/stream_leak_check.json", "w"), ensure_ascii=False, indent=1, default=str)
print(f"\n{sum(r['ok'] for r in RESULTS)}/{len(RESULTS)} 통과")
