"""eval/capture_compare_table.py — 비교 표 화면 확인 · 캡처 (12-02, 돈 0, 에이전트 경로)
  진짜 에이전트 그래프 + 가짜 에이전트 LLM(compare_products를 부르고 연결 문장으로 마무리) + 질문 해석 고정 값.
  에이전트 도구는 사용자가 말한 이름만 받으므로(_said_name) 가짜 호출의 제품 이름은 질문 글 그대로.
  OpenAI 주소를 막아 비교 도구 안의 AI 결론 · 이런 분께는 실패(compare_status failed) → 캡처용으로만 '이런 분께'에 자리 글을 넣음
  화면이 받는 custom 이벤트(진행 · 블록 · 마무리)를 그대로 chat.html에 다시 흘리고, 토글은 '에이전트'로 맞춰 headless Chrome으로 찍음
    python eval/capture_compare_table.py → eval/stage_logs/screens/31_비교표_*.png · eval/stage_logs/capture_compare_table.json"""
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid

os.environ["OPENAI_API_KEY"] = "sk-blocked"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
sys.path.insert(0, ".")
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

import graph.agent_graph as AG  # noqa: E402
import graph.agent_tools as AT  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PLACEHOLDER = "(AI가 쓰는 한 줄)"


class FakeAgentLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


CASES = [
    ("2개", "닥터지랑 라운드랩 자작나무 수분 비교해줘", ["닥터지", "라운드랩 자작나무 수분"], []),
    ("3개", "닥터지 그린 마일드랑 라운드랩 자작나무 수분이랑 아누아 어성초 비교해줘",
     ["닥터지 그린 마일드", "라운드랩 자작나무 수분", "아누아 어성초"], []),
    ("백탁뒤집힘", "차앤박 애프터레이랑 로벡틴 아쿠아랑 닥터지 백탁 비교해줘",
     ["차앤박 애프터레이", "로벡틴 아쿠아", "닥터지"], [("백탁없음", "백탁")]),
]


def run(q, products, needs):
    AT.extract_needs_v1 = lambda state: ([k for k, _ in needs], [w for _, w in needs], [])
    AT.v1_skin = lambda state: ("", "")
    args = {"products": products}
    if needs:
        args["needs"] = [{"기준": k, "근거": w} for k, w in needs]
    call = AIMessage(content="", tool_calls=[{"name": "compare_products", "args": args, "id": "c1", "type": "tool_call"}])
    AG.ChatOpenAI = lambda **kw: FakeAgentLLM(messages=iter([call, AIMessage(content="[[블록:1]]\n다른 기준으로도 나란히 비교해 볼 수 있어요.")]),
                                              disable_streaming=True)
    g = AG.build_agent_graph()
    return [e for e in g.stream({"messages": [HumanMessage(content=q)]}, {"configurable": {"thread_id": str(uuid.uuid4())}},
                                stream_mode=["custom"])]


def main():
    html = open("ui/chat.html", encoding="utf-8").read()
    tmp = tempfile.mkdtemp()
    open(os.path.join(tmp, "chat.css"), "w").write(open("ui/chat.css", encoding="utf-8").read())
    out = {}
    for name, q, products, needs in CASES:
        evs = [e[1] if isinstance(e, tuple) else e for e in run(q, products, needs)]
        for e in evs:      # 캡처용: AI가 막혀 숨는 '이런 분께'에 자리 글 (실제 AI 글 아님)
            if e.get("type") == "block" and (e.get("data") or {}).get("tool") == "compare":
                d = e["data"]
                out[name] = {"rows": [{k: r.get(k) for k in ("axis", "verdict", "winner", "rank", "cells")} for r in d["rows"]],
                             "headline": d.get("headline"), "compare_status": d.get("compare_status")}
                d["compare_status"], d["conclusion"] = "ok", ""
                d["best_for"] = {p["goods_no"]: PLACEHOLDER for p in d["products"]}
        for opn in (False, True):
            inj = f"""<script>
setTimeout(() => {{ document.querySelectorAll('.seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.a === 'oliveyoung_agent')));
  assistant = 'oliveyoung_agent'; userBubble({json.dumps(q, ensure_ascii=False)});
  const ctx = {{ stack: botStart(), card: null, blocks: 0, said: false, finished: false }};
  for (const ev of {json.dumps(evs, ensure_ascii=False, default=str)}) handle(ctx, 'custom', ev);
  {"later(() => document.querySelectorAll('.oy [data-open]').forEach(b => b.click()));" if opn else ""}
  later(() => {{ chat.scrollTop = 0; }});
}}, 300);
</script></body>"""
            f = os.path.join(tmp, f"{name}_{int(opn)}.html")
            open(f, "w", encoding="utf-8").write(html.replace("</body>", inj, 1))
            png = f"eval/stage_logs/screens/31_비교표_{name}_{'펼침' if opn else '접힘'}.png"
            subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=25000",
                            f"--window-size=520,{2600 if opn else 1850}", f"--screenshot={png}", f"file://{f}"], capture_output=True, timeout=120)
            print(png)
    json.dump(out, open("eval/stage_logs/capture_compare_table.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
