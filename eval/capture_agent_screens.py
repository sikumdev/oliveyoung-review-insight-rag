"""eval/capture_agent_screens.py — 채팅 화면 캡처 (12-02, 돈 0, 에이전트 경로 · 토글 '에이전트')
  (12-02 사용자 지시: 시험 · 캡처는 무조건 에이전트 경로. 옛 이름 capture_compare_table.py)
  진짜 에이전트 그래프 + 가짜 에이전트 LLM(compare_products를 부르고 연결 문장으로 마무리) + 질문 해석 고정 값.
  에이전트 도구는 사용자가 말한 이름만 받으므로(_said_name) 가짜 호출의 제품 이름은 질문 글 그대로.
  OpenAI 주소를 막아 비교 도구 안의 AI 결론 · 이런 분께는 실패(compare_status failed) → 캡처용으로만 '이런 분께'에 자리 글을 넣음
  화면이 받는 custom 이벤트(진행 · 블록 · 마무리)를 그대로 chat.html에 다시 흘리고, 토글은 '에이전트'로 맞춰 headless Chrome으로 찍음
    python eval/capture_agent_screens.py [이름 접두어…] → eval/stage_logs/screens/*.png · eval/stage_logs/capture_agent_screens.json"""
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


# (파일 이름, 질문, 도구, 도구 인자(제품 이름은 질문 글 그대로), 물은 기준 [(키, 근거)], 찍을 화면: False = 접힘 한 장(접미사 없음) · True = 접힘 + 펼침 · "open" = 펼침만)
CASES = [
    ("26_안내문구_요약_닥터지백탁", "닥터지 선크림 백탁 어때?", "summarize_product", {"product": "닥터지"}, [("백탁없음", "백탁")], False),
    ("26_안내문구_비교_라운드랩풀리보습_AI막음", "라운드랩이랑 풀리 보습 비교해줘", "compare_products", {"products": ["라운드랩", "풀리"]}, [("보습", "보습")], False),
    ("27_AI작성표시_에이전트_마무리_가짜LLM", "닥터지 그린 마일드 보습 어때? 그리고 선크림 추천도 해줘", "summarize_product", {"product": "닥터지 그린 마일드"}, [("보습", "보습")], False),
    ("27_AI작성표시_에이전트비교_가짜LLM", "라운드랩이랑 풀리 보습 비교해줘", "compare_products", {"products": ["라운드랩", "풀리"]}, [("보습", "보습")], True),
    ("28_비교_3개_에이전트", "닥터지 그린 마일드랑 라운드랩 자작나무 수분랑 아누아 어성초 비교해줘", "compare_products",
     {"products": ["닥터지 그린 마일드", "라운드랩 자작나무 수분", "아누아 어성초"]}, [], False),
    ("29_제품사진_요약_닥터지백탁", "닥터지 그린 마일드 백탁 어때?", "summarize_product", {"product": "닥터지 그린 마일드"}, [("백탁없음", "백탁")], False),
    ("29_제품사진_비교_닥터지라운드랩", "닥터지 그린 마일드랑 라운드랩 자작나무 수분 비교해줘", "compare_products",
     {"products": ["닥터지 그린 마일드", "라운드랩 자작나무 수분"]}, [], False),
    ("31_비교표_2개", "닥터지랑 라운드랩 자작나무 수분 비교해줘", "compare_products", {"products": ["닥터지", "라운드랩 자작나무 수분"]}, [], True),
    ("31_비교표_3개", "닥터지 그린 마일드랑 라운드랩 자작나무 수분이랑 아누아 어성초 비교해줘", "compare_products",
     {"products": ["닥터지 그린 마일드", "라운드랩 자작나무 수분", "아누아 어성초"]}, [], True),
    ("31_비교표_백탁뒤집힘", "차앤박 애프터레이랑 로벡틴 아쿠아랑 닥터지 백탁 비교해줘", "compare_products",
     {"products": ["차앤박 애프터레이", "로벡틴 아쿠아", "닥터지"]}, [("백탁없음", "백탁")], True),
    # 12-02 화면설계서용 요약 (기준 없이 물은 요약 접힘 · 펼침, 백탁 요약 펼침 — 백탁 접힘은 29_제품사진_요약_닥터지백탁)
    ("32_요약_기준없음", "닥터지 그린 마일드 어때?", "summarize_product", {"product": "닥터지 그린 마일드"}, [], True),
    ("32_요약_백탁", "닥터지 그린 마일드 백탁 어때?", "summarize_product", {"product": "닥터지 그린 마일드"}, [("백탁없음", "백탁")], "open"),
    # 12-02 포트폴리오 본문용: 2배 해상도(가로 1040px), '이런 분께' 자리 글 없이 (AI를 막으면 실제로 숨는 줄 그대로)
    ("33_비교표_2개", "닥터지랑 라운드랩 자작나무 수분 비교해줘", "compare_products", {"products": ["닥터지", "라운드랩 자작나무 수분"]}, [], False,
     {"placeholder": False, "scale": 2, "suffix": "_접힘_2x"}),
]


def run(q, tool, args, needs):
    AT.extract_needs_v1 = lambda state: ([k for k, _ in needs], [w for _, w in needs], [])
    AT.v1_skin = lambda state: ("", "")
    args = dict(args)
    if needs:
        args["needs"] = [{"기준": k, "근거": w} for k, w in needs]
    call = AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": "c1", "type": "tool_call"}])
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
    only = sys.argv[1:]
    for case in CASES:
        name, q, tool, args, needs, with_open = case[:6]
        opt = case[6] if len(case) > 6 else {}      # placeholder(기본 True) · scale(기본 1) · suffix(접힘 파일 이름 끝)
        if only and not any(name.startswith(o) for o in only):
            continue
        evs = [e[1] if isinstance(e, tuple) else e for e in run(q, tool, args, needs)]
        for e in evs:      # 캡처용: AI가 막혀 숨는 '이런 분께'에 자리 글 (실제 AI 글 아님) — placeholder False면 숨는 그대로
            if e.get("type") == "block" and (e.get("data") or {}).get("tool") == "compare":
                d = e["data"]
                out[name] = {"rows": [{k: r.get(k) for k in ("axis", "verdict", "winner", "rank", "cells")} for r in d["rows"]],
                             "headline": d.get("headline"), "compare_status": d.get("compare_status")}
                if opt.get("placeholder", True):
                    d["compare_status"], d["conclusion"] = "ok", ""
                    d["best_for"] = {p["goods_no"]: PLACEHOLDER for p in d["products"]}
        for opn in ((True,) if with_open == "open" else (False, True) if with_open else (False,)):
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
            png = f"eval/stage_logs/screens/{name}{'_펼침' if opn else ('_접힘' if with_open is True else opt.get('suffix', ''))}.png"
            subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-prefers-reduced-motion", f"--force-device-scale-factor={opt.get('scale', 1)}", "--virtual-time-budget=25000",
                            f"--window-size=520,{3800 if opn else 1850}", f"--screenshot={png}", f"file://{f}"], capture_output=True, timeout=120)
            print(png)
    log = "eval/stage_logs/capture_agent_screens.json"      # 일부만 찍어도 지난 기록을 지우지 않게 합침
    old = json.load(open(log)) if os.path.exists(log) else {}
    json.dump({**old, **out}, open(log, "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
