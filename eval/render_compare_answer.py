"""
eval/render_compare_answer.py
비교 도구(graph.tools.compare)를 LLM · 임베딩을 막고 돌린 data로 채팅 화면 비교 카드를 그려 캡처 (돈 0, 질문 없음)
  python eval/render_compare_answer.py 저장경로 "제품1|제품2[|제품3]" [--needs 백탁없음,보습] [--other 향,다크닝] [--fake-ai] [--add-official]
  --fake-ai: 막혀서 비는 AI 결론 · 이런 분께 칸에 '자리' 글 (모양 확인용, 실제 AI 글 아님)
  --add-official: 지금 코드는 공식 판정 줄을 만들지 않음 → 화면 확인용으로 judge_official 결과(실제 함수)를 한 줄 붙임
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
import rag.instant as I  # noqa: E402
I.time.sleep = lambda s: None
from graph import tools  # noqa: E402
from rag.products import resolve_product  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402


def arg(name, default=""):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


out, names = sys.argv[1], sys.argv[2].split("|")
goods = [resolve_product(n)["goods_no"] for n in names]
needs = [x for x in arg("--needs").split(",") if x]
other = [x for x in arg("--other").split(",") if x]
q = "랑 ".join(names) + " 비교해줘"
res = tools.compare(goods, needs=needs, other_needs=other, skin_type="", question=q)
d = res["data"]
d.pop("docs", None)
if "--add-official" in sys.argv:
    j = tools.judge_official(goods)
    d["rows"].append({"axis": "발림성 (공식)", "kind": "official", "basis": j["basis"], "verdict": j["verdict"], "winner": j["winner"],
                      "winner_name": "", "cells": [j["cells"][g] for g in goods], "values": j["values"],
                      "items": tools.cell_items(j, goods), "label_pos": "부드럽게 잘 발려요"})
if "--fake-ai" in sys.argv:
    d.update(compare_status="ok", conclusion="(AI 결론 자리 — 모양 확인용 글)", best_for={g: "(이런 분께 자리)" for g in goods})
print(json.dumps({"calls": CALLS, "compare_status": d.get("compare_status"),
                  "rows": [(r["axis"], r["verdict"], r.get("label_pos"), r.get("items")) for r in d["rows"]]}, ensure_ascii=False, default=str))
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 520, "height": 1000}, device_scale_factor=2)
    pg.goto("http://localhost:2024/chat/"); pg.wait_for_selector("#field"); time.sleep(1)
    pg.evaluate("""([q, d, n]) => { userBubble(q); const ctx = {stack: botStart(), card: null, blocks: 0}; blockEvent(ctx, {data: d, notices: n}); }""",
                [q, json.loads(json.dumps(d, default=str)), res["notices"]])
    time.sleep(2.5)
    pg.add_style_tag(content="html,body{height:auto!important;overflow:visible!important}.chat,#chat{height:auto!important;max-height:none!important;overflow:visible!important}"
                             "*{animation:none!important;transition:none!important}")
    time.sleep(0.3)
    pg.screenshot(path=out + ".png", full_page=True)
    if pg.locator(".oy [data-open]").count():
        pg.locator(".oy [data-open]").last.click(); time.sleep(0.5)
        pg.screenshot(path=out + "_펼침.png", full_page=True)
    b.close()
