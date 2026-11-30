"""
eval/capture_screens.py
채팅 화면 캡처 (11-30, 산출물용 — 돈 듦: 질문마다 실제 그래프 실행)
  서버(langgraph dev, http://localhost:2024/chat/)의 화면에 질문을 하나씩 넣고(새 대화마다) 답이 끝나면 전체 화면을 저장
    python eval/capture_screens.py   → eval/stage_logs/screens/*.png
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("eval/stage_logs/screens")
SHOTS = [
    ("01_요약_기준없음", "닥터지 어때?"),
    ("02_요약_백탁", "닥터지 백탁 어때?"),
    ("03_비교_기준없음", "닥터지랑 라운드랩 자작나무 수분 선크림 비교해줘"),
    ("04_비교_백탁", "닥터지랑 라운드랩 자작나무 수분 선크림 백탁 비교해줘"),
    ("05_7개밖_향", "닥터지 향 어때?"),
    ("06_AI기준_커버력", "체이싱래빗 커버력 어때?"),
    ("07_추천질문_안내", "지성인데 선크림 추천해줘"),
    # 11-30 확정 디자인 3번 확인 (물은 기준 있는 요약: 접힘 · 펼침, 기준 없음 · 비교는 결정 대기라 예전 모양)
    ("10_3번_요약_백탁", "닥터지 백탁 어때?"),
    ("11_3번_요약_기준없음", "닥터지 어때?"),
    ("12_3번_비교_백탁", "닥터지랑 라운드랩 자작나무 수분 선크림 백탁 비교해줘"),
]


def wait_done(page, timeout=120):
    """답이 끝날 때까지: 진행 중 표시(.run) · 입력 잠금이 풀리고 2초 동안 화면이 그대로"""
    t0 = time.time()
    last = ""
    stable = 0
    while time.time() - t0 < timeout:
        time.sleep(1)
        html = page.inner_html("#chat")
        running = page.locator(".status li.run").count()
        if html == last and running == 0 and len(html) > 200:
            stable += 1
            if stable >= 3:
                return True
        else:
            stable = 0
        last = html
    return False


def main():
    only = set(sys.argv[1:])
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        page = b.new_page(viewport={"width": 520, "height": 1000}, device_scale_factor=2)
        page.goto("http://localhost:2024/chat/")
        page.wait_for_selector("#field")
        if "00_첫화면" in only or not only:          # 첫 인사 · 예시 버튼 · 아래 안내 (질문 없음, 돈 0)
            time.sleep(1.5)
            page.screenshot(path=str(OUT / "00_첫화면.png"), full_page=True)
            print("00_첫화면 완료", flush=True)
        for name, q in SHOTS:
            if only and name not in only:
                continue
            page.click("#newchat")
            time.sleep(0.5)
            page.fill("#field", q)
            page.press("#field", "Enter")
            ok = wait_done(page)
            page.evaluate("document.querySelectorAll('details').forEach(d => d.open = false)")
            # 채팅 영역이 안쪽에서 스크롤되므로 내용 높이만큼 펼쳐서 답 전체가 한 장에 나오게
            page.add_style_tag(content="html,body{height:auto!important;overflow:visible!important}"
                                       ".chat,#chat{height:auto!important;max-height:none!important;overflow:visible!important}")
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            print(name, q, "완료" if ok else "시간 초과", flush=True)
            if page.locator(".oy [data-open]").count():      # 확정 디자인 카드면 '자세히 보기'를 눌러 펼친 모습도
                page.locator(".oy [data-open]").last.click()
                time.sleep(0.5)
                page.screenshot(path=str(OUT / f"{name}_펼침.png"), full_page=True)
                print(name + "_펼침 완료", flush=True)
        b.close()


if __name__ == "__main__":
    main()
