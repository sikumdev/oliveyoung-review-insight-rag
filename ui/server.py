"""
ui/server.py
채팅 화면을 langgraph dev 서버에 같이 올리는 앱 (langgraph.json의 http.app)

    langgraph dev  →  http://localhost:2024/chat   (화면)
                      http://localhost:2024/threads … (LangGraph API — 화면 · Studio가 같이 씀)

따로 서버를 만들지 않는다: 대화 구분(thread) · 상태 저장(checkpointer) · 스트림 · 되묻기 멈춤/이어가기는 langgraph dev 서버가 해 준다.
"""

from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import FileResponse, RedirectResponse
from starlette.routing import Route

UI = Path(__file__).resolve().parent
NO_CACHE = {"Cache-Control": "no-store"}


async def chat_page(request):
    return FileResponse(UI / "chat.html", media_type="text/html; charset=utf-8", headers=NO_CACHE)


async def chat_css(request):
    return FileResponse(UI / "chat.css", media_type="text/css; charset=utf-8", headers=NO_CACHE)


async def to_chat(request):
    return RedirectResponse("/chat/")


app = Starlette(routes=[
    Route("/chat", to_chat),
    Route("/chat/", chat_page),
    Route("/chat/chat.css", chat_css),
])
