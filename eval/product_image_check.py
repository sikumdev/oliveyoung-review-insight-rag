"""eval/product_image_check.py — 제품 사진 연결 화면 확인 (12-01 사용자 결정, 돈 0: OpenAI 주소를 막고 DB 읽기만)
  12-02: data는 에이전트 경로(eval/capture_agent_screens.run — 진짜 에이전트 그래프 + 가짜 LLM)가 낸 블록, 화면 토글 '에이전트'.
  캡처는 capture_agent_screens.py가 찍음 (이 시험은 DOM만 봄)
  data를 chat.html에 넣고 headless Chrome으로 DOM을 읽음 (사진은 올리브영 서버에서 실제로 불러옴)
  - 주소 있는 제품: 사진이 실제로 불러짐 · no-referrer · lazy · '이미지 출처: 올리브영' 1줄
  - 주소 null(판매종료): 처음부터 튜브 그림, 출처 줄 없음
  - 깨진 주소: onerror로 튜브 그림, 출처 줄도 빠짐
  - 진행 표시 상자가 빈 채로 남지 않음
    python eval/product_image_check.py → eval/stage_logs/product_image_check.json"""
import copy
import json
import os
import subprocess
import sys
import tempfile

os.environ["OPENAI_API_KEY"] = "sk-blocked"
os.environ["OPENAI_BASE_URL"] = "http://127.0.0.1:9/v1"
sys.path.insert(0, ".")
from graph.tools import product_image  # noqa: E402
from eval.capture_agent_screens import run as agent_run  # noqa: E402

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("✅" if ok else "❌"), name, ("— " + json.dumps(detail, ensure_ascii=False)) if detail else "")


def agent_block(q, tool, args, needs):
    """에이전트 경로가 낸 블록 이벤트의 data · notices"""
    for e in agent_run(q, tool, args, needs):
        e = e[1] if isinstance(e, tuple) else e
        if e.get("type") == "block":
            return {"data": e["data"], "notices": e.get("notices", [])}
    return {"data": {}, "notices": []}


OK, NULL = "A000000180162", "A000000246780"        # 닥터지 그린 마일드(주소 있음) · 라운드랩 자작나무 수분(판매종료, null)
BAD = "https://image.oliveyoung.co.kr/cfimages/cf-goods/uploads/images/thumbnails/does-not-exist-test.jpg"
imgs = json.load(open("data/product_images.json"))["images"]
check("주소 목록: 30개 · 27개 https · 3개 null", len(imgs) == 30 and sum(1 for v in imgs.values() if v) == 27
      and all(v.startswith("https://image.oliveyoung.co.kr/") for v in imgs.values() if v))
check("product_image: 있음 → 주소, null → None", product_image(OK) == imgs[OK] and product_image(NULL) is None)
s_ok = agent_block("닥터지 그린 마일드 백탁 어때?", "summarize_product", {"product": "닥터지 그린 마일드"}, [("백탁없음", "백탁")])
s_null = agent_block("라운드랩 자작나무 수분 보습 어때?", "summarize_product", {"product": "라운드랩 자작나무 수분"}, [("보습", "보습")])
c = agent_block("닥터지 그린 마일드랑 라운드랩 자작나무 수분 비교해줘", "compare_products",
                {"products": ["닥터지 그린 마일드", "라운드랩 자작나무 수분"]}, [("백탁없음", "백탁")])
s_bad = copy.deepcopy(s_ok); s_bad["data"]["image"] = BAD
c_bad = copy.deepcopy(c); c_bad["data"]["products"][0]["image"] = BAD
check("data에 image 칸 (요약 · 비교 제품마다)", s_ok["data"].get("image") == imgs[OK] and "image" in s_null["data"]
      and [p.get("image") for p in c["data"]["products"]] == [imgs[OK], None])

html = open("ui/chat.html", encoding="utf-8").read()
tmp = tempfile.mkdtemp()
open(os.path.join(tmp, "chat.css"), "w").write(open("ui/chat.css", encoding="utf-8").read())
PROBE = """setTimeout(() => { const im = [...document.querySelectorAll('.oy .tb2 img, .oy .pp img')]; document.body.setAttribute('data-check', JSON.stringify({
  img: im.length, loaded: im.filter(i => i.complete && i.naturalWidth > 0).length, ref: im.map(i => i.referrerPolicy + '/' + i.loading),
  tube: document.querySelectorAll('.oy .oyh .pr > svg, .oy .tb2 > svg, .oy .pp > svg').length, credit: document.querySelectorAll('.oy .imgsrc').length,
  status: document.querySelectorAll('.status').length })); }, 6000);"""


def page(name, q, blk):
    inj = f"""<script>
setTimeout(() => {{ document.querySelectorAll('.seg button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.a === 'oliveyoung_agent')));
  userBubble({json.dumps(q, ensure_ascii=False)}); assistant = 'oliveyoung_agent'; const ctx = {{ stack: botStart(), card: null, blocks: 0, said: false, finished: false }};
  blockEvent(ctx, {json.dumps(blk, ensure_ascii=False)}); finalEvent(ctx, {{ kind: 'answer', text: '', suggest: [] }}); }}, 300);
{PROBE}
</script></body>"""
    f = os.path.join(tmp, f"{name}.html")
    open(f, "w", encoding="utf-8").write(html.replace("</body>", inj, 1))
    dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=10000", "--dump-dom", f"file://{f}"],
                         capture_output=True, text=True, timeout=120).stdout
    import re
    m = re.search(r'data-check="([^"]*)"', dom)
    return f, json.loads(m.group(1).replace("&quot;", '"')) if m else {}


Q_S, Q_C = "닥터지 그린 마일드 백탁 어때?", "닥터지 그린 마일드랑 라운드랩 자작나무 수분 비교해줘"
f1, r = page("sum_ok", Q_S, s_ok)
check("요약 · 주소 있음: 사진 불러짐 · no-referrer/lazy · 출처 1 · 튜브 0", r == {"img": 1, "loaded": 1, "ref": ["no-referrer/lazy"], "tube": 0, "credit": 1, "status": 0}, r)
_, r = page("sum_null", "라운드랩 자작나무 수분 보습 어때?", s_null)
check("요약 · null: 튜브 그림 · 출처 없음", r == {"img": 0, "loaded": 0, "ref": [], "tube": 1, "credit": 0, "status": 0}, r)
_, r = page("sum_bad", Q_S, s_bad)
check("요약 · 깨진 주소: 튜브 그림으로 대체 · 출처 빠짐", r == {"img": 0, "loaded": 0, "ref": [], "tube": 1, "credit": 0, "status": 0}, r)
f2, r = page("cmp", Q_C, c)
check("비교 · 한쪽 사진 · 한쪽 null: 사진 1 불러짐 · 튜브 1 · 출처 1", r == {"img": 1, "loaded": 1, "ref": ["no-referrer/lazy"], "tube": 1, "credit": 1, "status": 0}, r)
_, r = page("cmp_bad", Q_C, c_bad)
check("비교 · 깨진 주소: 튜브 2 · 출처 빠짐", r == {"img": 0, "loaded": 0, "ref": [], "tube": 2, "credit": 0, "status": 0}, r)
json.dump({"results": RESULTS}, open("eval/stage_logs/product_image_check.json", "w"), ensure_ascii=False, indent=1)
print(f"\n{sum(x['ok'] for x in RESULTS)}/{len(RESULTS)} 통과")
