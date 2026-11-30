"""eval/render_saved_answer.py — python eval/render_saved_answer.py "질문" 저장경로(확장자 없이)  (서버의 저장된 답으로 화면만 다시 그림, 돈 0)"""
# 저장된 답(thread state)의 data에 새 코드가 붙이는 이름표 칸을 더해, 채팅 화면 함수(blockEvent)로 그려 캡처 — 질문 없음 · 돈 0
import json, sys, time, urllib.request
sys.path.insert(0, ".")
from playwright.sync_api import sync_playwright
from graph.needs_lexicon import NEEDS_BY_KEY
from rag.instant import ASPECT_LABELS
q, out = sys.argv[1], sys.argv[2]
req = urllib.request.Request("http://localhost:2024/threads/search", data=json.dumps({"limit": 20}).encode(), headers={"Content-Type": "application/json"})
for t in json.load(urllib.request.urlopen(req)):
    v = json.load(urllib.request.urlopen(f"http://localhost:2024/threads/{t['thread_id']}/state"))["values"]
    msgs = v.get("messages") or []
    if msgs and msgs[0].get("content") == q and (v.get("tool_result") or {}).get("data"):
        d = v["tool_result"]["data"]; notices = v["tool_result"].get("notices", [])
        break
else:
    sys.exit("저장된 답 없음")
for m in d.get("stats", []):
    n = NEEDS_BY_KEY.get(m.get("need"))
    if n:
        m["label_pos"], m["label_neg"] = n.label_pos, n.label_neg
    elif m.get("label") in ASPECT_LABELS:
        m["label_pos"], m["label_neg"] = ASPECT_LABELS[m["label"]]
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)
    pg = b.new_page(viewport={"width": 520, "height": 1000}, device_scale_factor=2)
    pg.goto("http://localhost:2024/chat/"); pg.wait_for_selector("#field"); time.sleep(1)
    pg.evaluate("""([q, d, n]) => { userBubble(q); const ctx = {stack: botStart(), card: null, blocks: 0}; blockEvent(ctx, {data: d, notices: n}); }""", [q, d, notices])
    time.sleep(1.5)
    pg.add_style_tag(content="html,body{height:auto!important;overflow:visible!important}.chat,#chat{height:auto!important;max-height:none!important;overflow:visible!important}")
    pg.screenshot(path=out + ".png", full_page=True)
    if pg.locator(".oy [data-open]").count():
        pg.locator(".oy [data-open]").last.click(); time.sleep(0.5)
        pg.screenshot(path=out + "_펼침.png", full_page=True)
    b.close()
print("ok")
