"""
graph/josa.py
안내 문구 조사: 앞 낱말의 받침에 따라 은/는 · 이/가 · 을/를 · 와/과 · 으로/로
    짝은 "받침 있을 때/없을 때" 순서: 은/는 · 이/가 · 을/를 · 과/와 · 으로/로 (ㄹ 받침은 로)
    josa("흡수", "은/는") → "흡수는",  josa("닥터지 … 플러스", "과/와") → "…플러스와"
"""

_DIGIT_BATCHIM = {"0": True, "1": True, "2": False, "3": True, "4": False, "5": False,
                  "6": True, "7": True, "8": True, "9": False}


def _batchim(word: str) -> tuple[bool, bool]:
    """(받침 있음, 받침이 ㄹ)"""
    w = (word or "").rstrip(" '\")]")
    if not w:
        return False, False
    ch = w[-1]
    if "가" <= ch <= "힣":
        jong = (ord(ch) - 0xAC00) % 28
        return jong != 0, jong == 8
    if ch.isdigit():
        return _DIGIT_BATCHIM[ch], ch in "178"
    return False, False


def josa(word: str, pair: str, quote: bool = False) -> str:
    """word 뒤에 받침에 맞는 조사를 붙임. quote=True면 '낱말'처럼 작은따옴표로 감쌈"""
    a, b = pair.split("/")
    has, rieul = _batchim(word)
    if pair == "으로/로":
        p = "로" if (not has or rieul) else "으로"
    else:
        p = a if has else b
    return (f"'{word}'" if quote else word) + p
