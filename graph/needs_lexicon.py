"""
graph/needs_lexicon.py
원하는 기준(needs)의 정의 · 프롬프트 예시 · 표현 사전을 한 곳에서 관리

- 사전 ① NEEDS: 8개 기준마다 설명 · 프롬프트 예시 · 흔히 쓰는 표현(정규식)
    → prompts.NeedsBreakdown의 필드 설명과 INTAKE_SYSTEM의 동의어 예시도 여기서 만든다 (따로 관리하다 어긋나지 않게)
    → intake가 놓친 기준을 보충할 때 쓴다: 질문에 사전 표현이 실제로 있으면 그 표현을 근거 문구로 추가
- 사전 ② OTHER: 8개 밖의 흔한 범주와 표현
    → 질문에 있는데 other_needs에 빠졌으면 추가
    → 사전 ②에 걸리는 문구를 8개 기준의 근거로 쓴 경우(끼워 맞춤)는 그 기준을 버리고 other_needs로
    → judgeable: 리뷰로 판별할 수 있는 기준인지(흡수 · 피지 · 향 · 톤업) / 제품 정보라 판별 불가(가격 · 자차 종류 등)

정규식은 공백 · 문장부호를 지운 질문(compact)에 대고 찾는다 ("화장 안 밀리는" → "화장안밀리는").
찾은 위치는 원래 질문의 글자로 되돌려 근거 문구로 쓴다 (질문에 있는 글자 그대로).
여러 표현이 겹치면 긴 것이 이긴다 ("눈 안 따가운"은 눈시림없음, "따가운"만 있으면 자극없음).
"""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NeedDef:
    key: str            # user_needs 값 (= NeedsBreakdown 필드 이름)
    label: str          # 화면 표시 이름
    stat: str           # product_stats 컬럼 접두어 (fresh 등)
    description: str    # 기준 설명 (프롬프트 필드 설명)
    examples: str       # 프롬프트 동의어 예시 ("촉촉한/수분감/안 당기는")
    patterns: tuple     # 사전 ① 정규식 (compact 텍스트 기준)
    button: str = ""    # 기준 버튼 문구 ("백탁 없는 걸로") — 누르면 이 문장이 질문으로 감 (사전 ①에 걸리는 표현)


NEEDS: list[NeedDef] = [
    NeedDef(
        "산뜻함", "산뜻함", "fresh",
        "바른 뒤 가볍고 산뜻·보송하게 마무리되는 사용감. 유분·피지 조절 효과는 해당 아님",
        "산뜻한/가벼운/보송한",
        (r"산뜻", r"보송", r"가벼운", r"가볍게", r"가볍고", r"가뿐", r"(산뜻함)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="산뜻한 걸로",
    ),
    NeedDef(
        "끈적임없음", "끈적임 없음", "non_sticky",
        "바른 뒤 끈적이거나 달라붙지 않음",
        "안 끈적이는/끈적임 없는/쩍쩍 붙지 않는",
        (r"안끈적", r"끈적(임|거림)?(이|은|도)?없", r"끈적(이|거리)지(도)?않", r"끈적임(이)?적",
         r"(쩍쩍|달라)?붙지(도)?않", r"안달라붙", r"안쩍쩍", r"(끈적임|끈적거림)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="안 끈적이는 걸로",
    ),
    NeedDef(
        "보습", "보습", "moisture",
        "촉촉함·수분감, 건조하거나 당기지 않음",
        "촉촉한/수분감/안 당기는",
        (r"촉촉", r"수분감", r"보습", r"안당기", r"당기지(도)?않", r"건조하지(도)?않", r"속당김(이)?없", r"(보습력?|촉촉함|수분감)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="촉촉한 걸로",
    ),
    NeedDef(
        "자극없음", "순함", "mild",
        "피부 자극·따가움·트러블 없이 순함. 눈 시림은 눈시림없음, 향 유무는 해당 아님",
        "순한/자극 없는/따갑지 않은",
        (r"순한", r"순하고", r"순해", r"자극(이|은|도)?(없|적|덜)", r"저자극", r"자극안",
         r"따갑지(도)?않", r"안따가", r"트러블(이|도)?(없|안)", r"뒤집어지지(도)?않", r"(자극|순함)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="순한 걸로",
    ),
    NeedDef(
        "백탁없음", "백탁 없음", "no_whitecast",
        "바른 뒤 하얗게 뜨지 않음. 톤업(일부러 밝게 보정하는 것)은 해당 아님",
        "백탁 없는/하얗게 안 뜨는",
        (r"백탁(이|은|도)?(없|안|적|덜)", r"노백탁", r"하얗게(안|뜨지)", r"안하얗", r"허옇게(안|뜨지)",
         r"하얗게(도)?안뜨", r"(백탁)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="백탁 없는 걸로",
    ),
    NeedDef(
        "밀림없음", "밀림 없음", "no_pilling",
        "바른 뒤 때처럼 밀리거나 뭉치지 않고 위에 화장이 잘 먹음. 피지 조절은 해당 아님",
        "화잘먹/안 밀리는/뭉치지 않는/화장이 잘 먹는",
        (r"안밀리", r"밀리지(도)?않", r"밀림(이|은|도)?(없|적|덜)", r"화잘먹", r"화장(이|도)?잘먹",
         r"뭉치지(도)?않", r"안뭉치", r"때(처럼)?(안|밀리지)", r"(밀림|화장밀림)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="안 밀리는 걸로",
    ),
    NeedDef(
        "지속력", "지속력", "longevity",
        "시간이 지나도 지워지거나 무너지지 않고 유지됨",
        "오래 가는/안 무너지는/지워지지 않는",
        (r"오래(가|지속|유지|버티)", r"지속력", r"안무너", r"무너지지(도)?않", r"지워지지(도)?않",
         r"안지워", r"유지되", r"오후까지", r"(지속력|지속성)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="오래 가는 걸로",
    ),
    NeedDef(
        "눈시림없음", "눈시림 없음", "no_eye_irritation",
        "눈가에 발라도 눈이 시리거나 따갑지 않음",
        "눈시림 없는/눈 안 따가운",
        (r"눈시림(이|은|도)?(없|안|적|덜)", r"눈(이|에|가)?(도)?안(시리|시려|따가|따갑|매)",
         r"눈(이|에|가)?(시리|따갑|따가|맵|매)지(도)?않", r"눈(이|에)?(시림|따가움)(이)?없", r"(눈시림)(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"),
        button="눈 안 시린 걸로",
    ),
]

NEEDS_BY_KEY = {n.key: n for n in NEEDS}


@dataclass(frozen=True)
class OtherDef:
    key: str            # 범주 이름 (안내 · 즉석 판별에서 쓰는 이름)
    judgeable: bool     # True = 리뷰로 판별 가능 / False = 제품 정보라 판별 불가
    patterns: tuple
    search_words: tuple = field(default=())   # 10단계 즉석 판별에서 리뷰를 찾을 단어 (judgeable일 때)


OTHER: list[OtherDef] = [
    OtherDef("흡수", True, (r"흡수",), ("흡수", "스며", "겉돌")),
    OtherDef("피지·유분", True, (r"피지", r"유분(?!(이|가)?많)", r"번들", r"개기름", r"기름지지않", r"기름(이)?안"),
             ("피지", "유분", "번들", "개기름", "기름")),
    OtherDef("향", True, (r"무향", r"향(이|은|도)?(없|안나|좋|약|적|덜|이나|나는|강)", r"향료", r"냄새", r"향(?=비교|어때|은어때|이어때|은뭐|이뭐|은어떤|중에|쪽)"),
             ("향", "냄새", "무향")),
    OtherDef("톤업", True, (r"톤업", r"톤보정", r"화사", r"핑크빛", r"톤(을|이)?(밝|정리)", r"생기"),
             ("톤업", "톤 업", "화사", "톤보정", "밝아", "환해")),
    OtherDef("가격", False, (r"가격", r"가성비", r"저렴", r"싼(거|걸|것|제품)", r"싸고", r"\d+만?원", r"만원", r"비싸")),
    OtherDef("자외선 차단 성분", False, (r"(무기|유기|혼합)자차", r"물리적(차단)?", r"화학적(차단)?", r"논나노")),
    OtherDef("워터프루프", False, (r"워터프루프", r"방수", r"땀에(강|안지)", r"물에(강|안지)")),
    OtherDef("차단 지수", False, (r"spf", r"pa\+", r"50\+")),
]

OTHER_BY_KEY = {o.key: o for o in OTHER}


# ── 프롬프트용 문자열 ─────────────────────────────────────────────────────────

def prompt_synonyms() -> str:
    """INTAKE_SYSTEM의 동의어 예시 줄 (사전 ①과 같은 출처)"""
    return "\n".join(f"      {n.examples} → {n.key}" for n in NEEDS)


def prompt_field_description(key: str) -> str:
    n = NEEDS_BY_KEY[key]
    return f"{n.description} (예: {n.examples.replace('/', ', ')})"


# ── 질문에서 표현 찾기 ────────────────────────────────────────────────────────

def _compact_with_map(text: str) -> tuple[str, list[int]]:
    """공백·문장부호를 지운 소문자 문자열 + 각 글자의 원래 위치"""
    chars, idx = [], []
    for i, ch in enumerate(text):
        if ch.isalnum() or ch == "+":
            chars.append(ch.lower())
            idx.append(i)
    return "".join(chars), idx


@dataclass
class Hit:
    kind: str       # "need" | "other"
    key: str        # 기준 이름 또는 범주 이름
    start: int      # compact 위치
    end: int
    raw: str        # 원래 질문의 글자 그대로


def find_hits(text: str, blank: list[str] | None = None) -> list[Hit]:
    """
    질문에서 사전 ① · ② 표현을 찾는다. 겹치면 긴 것만 남김.
    blank: 찾기 전에 지울 문구 (예: 언급한 제품 이름 — "달바 핑크 톤업"의 '톤업'은 기준이 아님)
    """
    if not text:
        return []
    masked = text
    for b in blank or []:
        if b:
            masked = masked.replace(b, " " * len(b))
    comp, idx = _compact_with_map(masked)
    found: list[Hit] = []
    for n in NEEDS:
        for p in n.patterns:
            for m in re.finditer(p, comp):
                found.append(Hit("need", n.key, m.start(), m.end(), ""))
    for o in OTHER:
        for p in o.patterns:
            for m in re.finditer(p, comp):
                found.append(Hit("other", o.key, m.start(), m.end(), ""))
    # 긴 표현 먼저 자리 차지
    found.sort(key=lambda h: (-(h.end - h.start), h.start))
    taken = [False] * len(comp)
    kept = []
    for h in found:
        if h.end <= h.start or any(taken[h.start:h.end]):
            continue
        for i in range(h.start, h.end):
            taken[i] = True
        h.raw = text[idx[h.start]: idx[h.end - 1] + 1]
        kept.append(h)
    kept.sort(key=lambda h: h.start)
    return kept


def other_category(text: str) -> str:
    """기타 표현 → 사전 ② 범주 이름 (없으면 "")"""
    for h in find_hits(text):
        if h.kind == "other":
            return h.key
    # 기타 항목이 범주 이름 자체인 경우 ("향", "흡수력", "피지")
    c = "".join(ch for ch in (text or "") if ch.isalnum())
    for o in OTHER:
        for part in o.key.replace("·", " ").split():
            if part and (c == part or c.startswith(part) and len(c) <= len(part) + 2):
                return o.key
    return ""


def is_judgeable(other_text: str) -> bool | None:
    """기타 표현이 리뷰로 판별 가능한지 (사전 ②에 없으면 None = 모름)"""
    cat = other_category(other_text)
    return OTHER_BY_KEY[cat].judgeable if cat else None
