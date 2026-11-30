"""
eval/render_tool_answer.py
요약 도구(graph.tools.summarize)를 LLM · 임베딩을 막고 돌린 data로 채팅 화면 카드를 그려 캡처 (돈 0, 질문 없음)
  AI 총평 · 좋은 점은 비고(LLM 막힘), 숫자 · 이름표 · 근거 리뷰는 실제 코드 결과
    python eval/render_tool_answer.py "제품 이름" "기준(없으면 '')" 저장경로(확장자 없이) [--fake-ai]
"""
import json
import sys
import time

sys.path.insert(0, ".")
from dotenv import load_dotenv  # noqa: E402
load_dotenv(".env")
CALLS = {"llm": 0, "embedding": 0}


def _block(kind):
    def f(*a, **k):
        CALLS[kind] += 1
        raise RuntimeError(f"{kind} 호출 금지 (확인 스크립트)")
    return f


import rag.retriever as R  # noqa: E402
import graph.llm as L  # noqa: E402
R.get_query_embedding = _block("embedding")
for n in ("get_llm", "get_judge_llm", "get_criteria_llm"):
    setattr(L, n, _block("llm"))
import langchain_openai  # noqa: E402
langchain_openai.ChatOpenAI.invoke = _block("llm")
langchain_openai.OpenAIEmbeddings.embed_query = _block("embedding")
from graph import tools  # noqa: E402
from rag.products import resolve_product  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

name, crit, out = sys.argv[1], sys.argv[2], sys.argv[3]
g = resolve_product(name)["goods_no"]
q = f"{name} {crit} 어때?" if crit else f"{name} 어때?"
res = tools.summarize(g, other_needs=[crit] if crit else [], question=q)
d = res["data"]
if "--fake-ai" in sys.argv:      # 모양 확인용: LLM을 막아 비는 AI 칸에 '자리' 글을 넣음 (실제 AI 글 아님)
    d.update(summary_status="ok", overall="(AI 총평 자리 — 모양 확인용 글)", pros=["(좋은 점 자리 1)", "(좋은 점 자리 2)"],
             cons=["(아쉬운 점 자리 1)"])
d.pop("docs", None)
print(json.dumps({"summary_status": d.get("summary_status"), "md_ai": [x for x in ("좋은 점", "아쉬운 점", "💬", "만들지 못했어요") if x in res["markdown"]],
                  "calls": CALLS, "stats": [{k: m.get(k) for k in ("label", "pct", "mention", "label_pos", "label_neg", "ai")} for m in d["stats"][:2]],
                  "notices": res["notices"]}, ensure_ascii=False))
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 520, "height": 1000}, device_scale_factor=2)
    pg.goto("http://localhost:2024/chat/"); pg.wait_for_selector("#field"); time.sleep(1)
    pg.evaluate("""([q, d, n]) => { userBubble(q); const ctx = {stack: botStart(), card: null, blocks: 0}; blockEvent(ctx, {data: d, notices: n}); }""",
                [q, json.loads(json.dumps(d, default=str)), res["notices"]])
    time.sleep(1.5)
    pg.add_style_tag(content="html,body{height:auto!important;overflow:visible!important}.chat,#chat{height:auto!important;max-height:none!important;overflow:visible!important}")
    pg.screenshot(path=out + ".png", full_page=True)
    if pg.locator(".oy [data-open]").count():
        pg.locator(".oy [data-open]").last.click(); time.sleep(0.5)
        pg.screenshot(path=out + "_펼침.png", full_page=True)
    b.close()
