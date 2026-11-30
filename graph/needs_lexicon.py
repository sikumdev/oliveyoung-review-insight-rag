"""
graph/needs_lexicon.py
원하는 기준(needs)의 정의 · 프롬프트 예시 · 표현 사전을 한 곳에서 관리

- 사전 ① NEEDS: 기준 7개마다 설명 · 프롬프트 예시 · 흔히 쓰는 표현(정규식)
    → prompts.NeedsBreakdown의 필드 설명과 INTAKE_SYSTEM의 동의어 예시도 여기서 만든다 (따로 관리하다 어긋나지 않게)
    → intake가 놓친 기준을 보충할 때 쓴다: 질문에 사전 표현이 실제로 있으면 그 표현을 근거 문구로 추가
- 사전 ② OTHER: 7개 밖의 흔한 범주와 표현
    → 질문에 있는데 other_needs에 빠졌으면 추가
    → 사전 ②에 걸리는 문구를 7개 기준의 근거로 쓴 경우(끼워 맞춤)는 그 기준을 버리고 other_needs로
    → judgeable: 리뷰로 판별할 수 있는 기준인지(흡수 · 향 · 톤업 등. 12-01: 피지는 7개 번들거림 없음) / 제품 정보라 판별 불가(가격 · 자차 종류 등)

정규식은 공백 · 문장부호를 지운 질문(compact)에 대고 찾는다 ("화장 안 밀리는" → "화장안밀리는").
찾은 위치는 원래 질문의 글자로 되돌려 근거 문구로 쓴다 (질문에 있는 글자 그대로).
여러 표현이 겹치면 긴 것이 이긴다 ("눈 안 따가운"은 그 밖의 기준 눈시림, "따가운"만 있으면 자극없음).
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
    # 11-30 olive_docs 결정(문제 5): 나쁜 쪽 줄기 + 묻는 말투 (예/아니오 질문 "…떠?" "…밀려?" "…있어?")
    #   (설명 · 예시에 있는 낱말, 그 낱말의 활용 꼴 정규식). 낱말은 그 기준의 description · examples에서만 가져옴 (단위 시험이 확인)
    #   질문 끝에 올 때만 기준으로 봄 (find_hits의 _ends_question) — "피부가 번들거려서" 같은 설명 문장은 아님
    bad: tuple = ()
    # 11-30 화면 결정: 칭찬 줄 · 불만 줄 이름표 (자연스러운 말, 설명과 같은 뜻)
    label_pos: str = ""
    label_neg: str = ""
    # 11-30 시험 문제 3: 불만 쪽 표현 가족 — 리뷰 라벨에서 뽑음 (eval/mine_negative_words.py → stage_logs/negative_words.json)
    neg_examples: str = ""


# 기준 7개 (11-28 사용자 결정, _planning/sunscreen/10_기준-정의.md 2절) — 정의는 리뷰 쪽 판별 설명(data/relabel_v2.py DESC)과 같은 뜻
#   산뜻함 ← 산뜻함 + 끈적임 없음, 화장 궁합(키 밀림없음) ← 밀림 + 들뜸 · 끼임, 발림성 · 번들거림 없음은 새로
#   눈시림 없음 · 지속력은 물으면 판별하는 기준(사전 ②)으로 내려감
_Q = r"(?=은?어때|이?어때|는어때|비교|은어떤|이어떤|정도|은?뭐가|이?뭐가|중에|쪽이|은괜찮|이괜찮)"
NEEDS: list[NeedDef] = [
    NeedDef(
        "보습", "보습", "moisture",
        "촉촉함·수분감, 건조하거나 당기지 않음. 오래 · 계속 같은 지속 표현이 붙어도 바라는 것이 촉촉함·수분감이면 보습 (지속력 아님)",
        "촉촉한/수분감/안 당기는",
        (r"촉촉", r"수분감", r"보습", r"안당기", r"당기지(도)?않", r"건조하지(도)?않", r"속당김(이)?없", r"(보습력?|촉촉함|수분감)" + _Q),
        button="보습 비교해줘",
        label_pos="촉촉해요", label_neg="건조해요",
        neg_examples="건조해/건조함",
        bad=(("건조", r"건조"), ("당기", r"당기|당겨")),            # 설명 "건조하거나 당기지 않음"
    ),
    NeedDef(
        "발림성", "발림성", "spreadability",
        "펴 바를 때 부드럽게 잘 펴지는지. 흡수 · 끈적임 · 화장 밀림은 해당 아님",
        "잘 발리는/부드럽게 펴 발리는/뻑뻑하지 않은",
        (r"잘발리", r"잘발려", r"부드럽게(펴)?발", r"잘펴(발|지|져)", r"안뻑뻑", r"뻑뻑하지(도)?않", r"발림(성)?(이|은|도)?(좋|부드)",
         r"(발림성|발림)" + _Q),
        button="발림성 비교해줘",
        label_pos="부드럽게 잘 발려요", label_neg="뻑뻑해요",
        neg_examples="뻑뻑해",
        bad=(("뻑뻑", r"뻑뻑"), ("펴", r"안펴(지|져)|잘안펴")),       # 예시 "뻑뻑하지 않은", 설명 "잘 펴지는지"
    ),
    NeedDef(
        "자극없음", "순함", "mild",
        "피부 자극·따가움·트러블 없이 순함. 눈 시림은 해당 아님(물으면 판별하는 기준), 향 유무도 해당 아님",
        "순한/자극 없는/따갑지 않은/여드름 안 나는",
        (r"순한", r"순하고", r"순해", r"자극(이|은|도)?(없|적|덜)", r"저자극", r"자극안",
         r"따갑지(도)?않", r"안따가", r"트러블(이|도)?(없|안)", r"뒤집어지지(도)?않",
         r"여드름(이|도)?(안|없)", r"여드름(이)?나지(도)?않", r"(자극|순함)" + _Q),
        button="순함 비교해줘",
        label_pos="자극 없이 순해요", label_neg="자극이 있어요",
        neg_examples="따가워/따끔/뒤집어져/트러블",
        bad=(("자극", r"자극"), ("따갑", r"따갑|따가"), ("트러블", r"트러블"), ("여드름", r"여드름")),   # 설명 "자극·따가움·트러블", 예시 "여드름 안 나는"
    ),
    NeedDef(
        "산뜻함", "산뜻함", "fresh",
        "바른 뒤 가볍고 산뜻·보송하며 끈적이지 않는 마무리감. 유분·번들거림은 해당 아님(번들거림 없음)",
        "산뜻한/가벼운/보송한/안 끈적이는/답답하지 않은",
        (r"산뜻", r"보송", r"가벼운", r"가볍게", r"가볍고", r"가뿐", r"안답답", r"답답하지(도)?않", r"텁텁하지(도)?않",
         r"안끈적", r"끈적(임|거림)?(이|은|도)?없", r"끈적(이|거리)지(도)?않", r"끈적임(이)?적",
         r"(쩍쩍|달라)붙지(도)?않", r"안달라붙", r"안쩍쩍", r"(산뜻함|끈적임|끈적거림)" + _Q),
        button="산뜻함 비교해줘",
        label_pos="가볍고 산뜻해요", label_neg="끈적이고 무거워요",
        neg_examples="끈적/무거워",
        bad=(("끈적", r"끈적"), ("답답", r"답답")),                 # 설명 "끈적이지 않는", 예시 "답답하지 않은"
    ),
    NeedDef(
        "백탁없음", "백탁 없음", "no_whitecast",
        "바른 뒤 하얗게 뜨지 않음. 톤업(일부러 밝게 보정하는 것)은 해당 아님",
        "백탁 없는/하얗게 안 뜨는",
        (r"백탁(이|은|도)?(없|안|적|덜)", r"노백탁", r"하얗게(안|뜨지)", r"안하얗", r"허옇게(안|뜨지)",
         r"하얗게(도)?안뜨", r"(백탁)" + _Q),
        button="백탁 비교해줘",
        label_pos="백탁 없어요", label_neg="하얗게 떠요",
        neg_examples="하얘져/하얗게 떠/백탁 있어",
        bad=(("백탁", r"백탁"), ("하얗게", r"하얗게(뜨|떠)")),       # 예시 "백탁 없는", 설명 "하얗게 뜨지 않음"
    ),
    NeedDef(
        "밀림없음", "화장 궁합", "no_pilling",
        "바른 뒤 밀리거나 뭉치지 않고, 위에 올린 화장이 들뜨거나 끼지 않고 잘 먹음. 시간이 지나 무너지는 것(지속력) · 피지 조절은 해당 아님",
        "화잘먹/안 밀리는/뭉치지 않는/화장이 잘 먹는/안 들뜨는/끼임 없는",
        (r"안밀리", r"밀리지(도)?않", r"밀림(이|은|도)?(없|적|덜)", r"화잘먹", r"화장(이|도)?잘먹",
         r"뭉치지(도)?않", r"안뭉치", r"때(처럼)?(안|밀리지)",
         r"안들뜨", r"들뜨지(도)?않", r"들뜸(이|은|도)?(없|적|덜)", r"끼임(이|은|도)?(없|적|덜)", r"안끼", r"끼지(도)?않",
         r"(밀림|화장밀림|화장궁합|들뜸)" + _Q),
        button="화장 궁합 비교해줘",
        label_pos="화장이 잘 먹어요", label_neg="밀리거나 들떠요",
        neg_examples="밀려/뭉쳐/때처럼/끼임",
        bad=(("밀리", r"밀리|밀려"), ("뭉치", r"뭉치|뭉쳐"), ("들뜨", r"들뜨|들떠"), ("끼", r"끼어|끼여|껴")),   # 설명 "밀리거나 뭉치지 않고, 들뜨거나 끼지 않고"
    ),
    NeedDef(
        "번들거림없음", "번들거림 없음", "non_oily",
        "바른 뒤 유분·피지로 번들거리지 않음. 일부러 낸 광·윤기는 해당 아님",
        "번들거리지 않는/유분 없는/기름지지 않은",
        (r"안번들", r"번들거리지(도)?않", r"번들(거림)?(이|은|도)?(없|적|덜)", r"유분(기|감)?(이|은|도)?(없|적|덜|안)",
         r"기름지지(도)?않", r"안기름", r"개기름(이|도)?(없|안)", r"피지(를)?(잡|조절)",
         r"(번들거림|유분)" + _Q),
        button="번들거림 비교해줘",
        label_pos="번들거리지 않아요", label_neg="번들거려요",
        neg_examples="유분감/기름져/기름종이",
        bad=(("번들", r"번들"), ("유분", r"유분"), ("기름지", r"기름지|기름져")),   # 설명 "유분·피지로 번들거리지 않음", 예시 "기름지지 않은"
    ),
]

NEEDS_BY_KEY = {n.key: n for n in NEEDS}


@dataclass(frozen=True)
class OtherDef:
    key: str            # 범주 이름 (안내 · 즉석 판별에서 쓰는 이름)
    judgeable: bool     # True = 리뷰로 판별 가능 / False = 제품 정보라 판별 불가
    patterns: tuple
    search_words: tuple = field(default=())   # 10단계 즉석 판별에서 리뷰를 찾을 단어 (judgeable일 때)
    bad: tuple = ()     # 나쁜 쪽 줄기 + 묻는 말투 (NeedDef.bad와 같음, 11-30) — 정규식만


OTHER: list[OtherDef] = [
    OtherDef("흡수", True, (r"흡수",), ("흡수", "스며", "겉돌")),
    OtherDef("향", True, (r"무향", r"향(이|은|도)?(없|안나|좋|약|적|덜|이나|나는|강)", r"향료", r"냄새", r"향(?=비교|어때|은어때|이어때|은뭐|이뭐|은어떤|중에|쪽)"),
             ("향", "냄새", "무향")),
    OtherDef("톤업", True, (r"톤업", r"톤보정", r"화사", r"핑크빛", r"톤(을|이)?(밝|정리)", r"생기"),
             ("톤업", "톤 업", "화사", "톤보정", "밝아", "환해")),
    # 11-28 미리 집계에서 내려온 기준 (라벨은 review_aspects_extra에 옮겨 둠). "땀 · 물에 안 지워지는"은 지속력
    #   "촉촉함이 오래 유지되는 · 오후까지 촉촉한 · 쿨링감 오래 가는"은 지속력으로 읽지 않음 (find_hits에서 거름)
    OtherDef("지속력", True, (r"오래(가|지속|유지|버티)", r"지속력", r"지속성", r"안무너", r"무너지지(도)?않", r"지워지지(도)?않",
                             r"안지워", r"유지되", r"오후까지", r"(땀|물)에(도)?(강|안지|잘안지)",
                             r"화장지속", r"지속(이|은|도)?(잘|오래)?(되|돼|좋|괜찮|어때|어떻)"),   # 11-30 시험 T5("아누아 바르고 화장 지속 잘 돼?") 계기로 넣음 (문서 세션: 남겨 두되 계기를 기록). held-out에서 통하는지 따로 봄
             ("지속", "오래가", "오래지속", "오래유지", "오래버티", "무너", "지워", "유지되", "오후까지")),
    OtherDef("눈시림", True, (r"눈시림", r"눈(이|에|가)?(도)?안(시리|시린|시려|따가|따갑|매)",
                             r"눈(이|에|가)?(시리|따갑|따가|맵|매)지(도)?않", r"눈(이|에)?(시림|따가움)(이)?없"),
             ("눈시", "눈이시", "눈따", "눈이따", "눈물"),
             bad=(r"눈(이|에|가)?(도)?(시리|시려|따가|따갑|매워|맵)",)),   # 11-30: '눈 따가워?'가 순함의 '따가'로 잡히지 않게 (긴 것이 이김)
    OtherDef("가격", False, (r"가격", r"가성비", r"저렴", r"싼(거|걸|것|제품)", r"싸고", r"\d+만?원", r"만원", r"비싸")),
    OtherDef("자외선 차단 성분", False, (r"(무기|유기|혼합)자차", r"물리적(차단)?", r"화학적(차단)?", r"논나노")),
    OtherDef("워터프루프", False, (r"워터프루프", r"방수")),   # 제품 표시를 물은 말만 (땀 · 물에 안 지워짐은 지속력)
    OtherDef("차단 지수", False, (r"spf", r"pa\+", r"50\+")),
    # 11-30 3층(검색 요약)을 더하며: 써 보고 느끼는 것이 아닌 구매 · 제품 정보는 3층으로 보내지 않고 안내만 (LLM 없이)
    OtherDef("배송·구매", False, (r"배송", r"택배", r"이벤트", r"증정", r"사은품", r"할인", r"세일", r"쿠폰", r"품절", r"재고")),
    OtherDef("성분", False, (r"전성분", r"성분표", r"(무슨|어떤|어떠한)성분", r"성분(이|은|이랑)?(뭐|뭔|어떻|어때|궁금)", r"함유")),
]

OTHER_BY_KEY = {o.key: o for o in OTHER}


# ── 프롬프트용 문자열 ─────────────────────────────────────────────────────────

def prompt_synonyms(neg: bool = False) -> str:
    """INTAKE_SYSTEM의 동의어 예시 줄 (사전 ①과 같은 출처). neg=True면 불만 쪽 표현도 (질문 해석 프롬프트 v2, 11-30)"""
    return "\n".join(f"      {n.examples}" + (f" · 불만 쪽: {n.neg_examples}" if neg and n.neg_examples else "") + f" → {n.key}"
                     for n in NEEDS)


def prompt_field_description(key: str) -> str:
    n = NEEDS_BY_KEY[key]
    neg = f" · 불만 쪽 예: {n.neg_examples.replace('/', ', ')}" if n.neg_examples else ""     # 11-30: 불만 쪽을 물어도 이 기준
    return f"{n.description} (예: {n.examples.replace('/', ', ')}{neg})"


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


# 묻는 말투: 줄기 뒤가 활용 · 있다/생기다/심하다 · 묻는 끝말로만 이어지고 '?'나 글 끝에서 끝남 (예/아니오 질문)
_Q_TAIL = re.compile(r"(?:하|해|거리|거려|이|여|어|아|워|져|지|게|되|돼|있|없|생기|생겨|심하|심해|많|나|올라와|올라오|요|니|냐|는지|가|ㅠ|ㅜ)*")


def _ends_question(text: str, pos: int) -> bool:
    """text[pos:]가 묻는 끝말뿐이고 '?' 또는 글 끝(다음 문장 전)에서 끝나면 True"""
    rest = text[pos:]
    m = re.search(r"[?？.!\n]", rest)
    seg, stop = (rest[:m.start()], rest[m.start()]) if m else (rest, "")
    c = "".join(ch for ch in seg if ch.isalnum())
    if not _Q_TAIL.fullmatch(c):
        return False
    return stop in ("?", "？") or (not m)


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
    for n in NEEDS:      # 나쁜 쪽 줄기 + 묻는 말투 (11-30 문제 5)
        for _, p in n.bad:
            for m in re.finditer(p, comp):
                if _ends_question(masked, idx[m.end() - 1] + 1):
                    found.append(Hit("need", n.key, m.start(), m.end(), ""))
    for o in OTHER:
        for p in o.patterns:
            for m in re.finditer(p, comp):
                found.append(Hit("other", o.key, m.start(), m.end(), ""))
        for p in o.bad:
            for m in re.finditer(p, comp):
                if _ends_question(masked, idx[m.end() - 1] + 1):
                    found.append(Hit("other", o.key, m.start(), m.end(), ""))
    # 지속력 표현이 촉촉 · 보습 · 수분 · 쿨링 · 시원 · 산뜻 · 보송을 꾸미면 지속력으로 읽지 않음 (11-28 결정 D2)
    #   "촉촉함이 오래 유지되는", "오후까지 촉촉한", "쿨링감 오래 가는"
    mod = re.compile(r"촉촉|보습|수분|쿨링|시원|산뜻|보송")
    found = [h for h in found if not (h.kind == "other" and h.key == "지속력"
                                      and (mod.search(comp[max(0, h.start - 8):h.start]) or mod.search(comp[h.end:h.end + 6])))]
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
    for o in OTHER:     # 범주 이름과 똑같으면 먼저 ("성분"이 '자외선 차단 성분'의 낱말로 잡히지 않게 — 11-30)
        if c == o.key.replace("·", "").replace(" ", ""):
            return o.key
    for o in OTHER:
        for part in o.key.replace("·", " ").split():
            if part and (c == part or c.startswith(part) and len(c) <= len(part) + 2):
                return o.key
    return ""


def is_judgeable(other_text: str) -> bool | None:
    """기타 표현이 리뷰로 판별 가능한지 (사전 ②에 없으면 None = 모름)"""
    cat = other_category(other_text)
    return OTHER_BY_KEY[cat].judgeable if cat else None
