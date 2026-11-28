"""
data/relabel_v2.py
8개 기준 다시 분류 — A안 1단계 (2026-11-28). 새 테이블에만 저장하고 아무것도 바꾸지 않는다.

  - 기존 reviews 라벨 컬럼 · product_stats · 순위 · 답변은 그대로
  - 방식: 즉석 판별(rag/instant.py)과 같음
      1) 기준 검색 단어가 든 리뷰 전부 (30개 제품 · 전체 사용자)
         검색 단어 = 기본 단어(표현 사전 ①의 어간 + 그 기준을 나쁘게 말할 때의 어간) + LLM 보충 단어
         보충 단어 규칙은 10단계와 같음: 기본 단어를 품은 표현만 받음
      2) LLM이 리뷰마다 positive / negative / none (20개씩, 병렬)
         리뷰는 앞 N자 자르기 대신 전체 (길면 기준 단어 앞뒤 — graph/review_text.excerpt)
      3) 저장: review_aspects_v2(review_id, goods_no, aspect, sentiment, created_at)
              aspect_search_words의 'v2:{기준}' 행
  - 판별 설명에 라벨 점검(label_audit.md)에서 나온 "다른 뜻"을 none으로 적음

    python data/relabel_v2.py            # 8개 전부 (이미 판별한 리뷰는 건너뜀)
    python data/relabel_v2.py 지속력      # 하나만
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, ".")
from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402

from rag.retriever import get_conn  # noqa: E402
from rag.instant import BatchJudgment, MoreWords  # noqa: E402
from graph.needs import compact  # noqa: E402
from graph.review_text import excerpt  # noqa: E402

BATCH = 20
WORKERS = 8
TABLE = "review_aspects_v2"

# 기본 단어 — 표현 사전 ①(graph/needs_lexicon.py NEEDS.patterns)의 어간 + 나쁘게 말할 때의 어간 (공백 없이 대조)
BASE_WORDS = {
    "산뜻함":     ["산뜻", "보송", "가볍", "가벼", "가뿐", "무겁", "무거", "답답"],
    "끈적임없음": ["끈적", "끈끈", "달라붙", "쩍쩍", "붙지", "붙는", "붙어"],
    "보습":       ["촉촉", "수분감", "보습", "당기", "당김", "건조"],
    "자극없음":   ["순한", "순하", "순해", "자극", "따갑", "따가", "따끔", "트러블", "뒤집"],
    "백탁없음":   ["백탁", "하얗", "허옇", "허여", "하얘"],
    "밀림없음":   ["밀리", "밀림", "밀려", "화잘먹", "잘먹", "뭉치", "뭉쳐", "때처럼"],
    "지속력":     ["지속", "오래가", "오래지속", "오래유지", "오래버티", "무너", "지워", "유지되", "오후까지"],
    "눈시림없음": ["눈시", "눈이시", "눈시려", "눈따", "눈이따", "눈매", "눈이매", "눈물"],
}

# 기준 7개 (11-28 사용자 결정, _planning/sunscreen/10_기준-정의.md) — 새로 · 합친 기준의 검색 단어
#   발림성: 새로 (올리브영 공식 발림성 점수 대신 리뷰 판별). "발라"(바르다)는 너무 흔해서 넣지 않음
#   번들거림없음: 새로 (그 밖의 기준 "피지 · 유분"을 올림)
#   산뜻함: 산뜻함 + 끈적임 없음을 합침 → 두 기준 단어를 합쳐 다시 판별
CRITERIA7_WORDS = {
    "발림성":       ["발림", "발리", "발려", "펴발", "펴바르", "펴바름", "펴지", "펴져", "뻑뻑", "퍽퍽", "뻣뻣", "밀착되게발"],
    "번들거림없음": ["번들", "번질", "반들", "유분", "기름", "개기름", "피지", "유수분"],
    "산뜻함":       ["산뜻", "보송", "가볍", "가벼", "가뿐", "무겁", "무거", "답답", "텁텁",
                     "끈적", "끈끈", "달라붙", "쩍쩍"],
    # "붙지 · 붙는 · 붙어"는 뺌: 단어로만 걸린 16건 대부분이 "피부에 착 붙는다"(밀착 칭찬 · 화장 궁합 얘기)인데
    #   판별 LLM이 10건을 산뜻함 positive로 붙임 (11-28 표본 확인)
}

# 2차 보강 (11-28, 지속력 · 밀림 · 보습만): relabel_v2_report.md 4절 "놓친 것"에서 나온 표현을 검색 단어에 더함
#   지속력: 기존 점검 '맞음' 24건 중 9건이 단어가 없어 빠짐 (끄떡없다 · 번짐 없이 · 유지력 · 픽싱 · 유지돼 · 유지도 잘된다)
#   밀림: 단어 없는 리뷰 20건 중 3건이 밀림을 말함 (화장 밀릴 때 · 메이크업이랑 찰떡 · 안 끼고) + 점검 '맞음'의 화장 들뜸
#   보습: 단어 없는 리뷰 20건 중 2건 (모이스처 로션 느낌 · 수분 팡팡). "수분" 하나만은 제품 이름("수분 선크림")에 걸려 넣지 않음
ROUND2_WORDS = {
    # 2차 첫 실행 뒤 뺀 단어 (새로 잡힌 리뷰 표본을 읽어 보니 틀린 리뷰가 더 많이 들어옴):
    #   지속력 '유지돼 · 유지된 · 유지도 · 남아있'(대부분 촉촉함이 유지 · 남아 있다) · '버텨 · 버티'(더위를 잘 버팀)
    #   밀림 '찰떡'(나랑 찰떡 · 퍼프랑 찰떡)
    "지속력":   ["끄떡없", "끄떡", "번짐없", "번지지", "유지력", "픽싱"],
    "밀림없음": ["밀릴", "밀렸", "끼임", "안끼", "끼지", "들뜨", "들뜸", "화장이잘", "화장잘"],
    "보습":     ["모이스처", "수분팡팡", "수분가득", "수분이가득", "속건조", "수분충전"],
}

# 판별 설명 — positive / negative 뜻 + 점검에서 나온 "다른 뜻"은 none
DESC = {
    "산뜻함": (   # 11-28: 산뜻함 + 끈적임 없음을 합침
        "바른 뒤 가볍고 산뜻 · 보송하며 끈적이지 않는 마무리감. "
        "positive = 가볍다 · 산뜻하다 · 보송하다 · 답답하지 않다 · 끈적이지 않다 · 달라붙지 않다, "
        "negative = 무겁다 · 답답하다 · 텁텁하다 · 끈적인다 · 쩍쩍 붙는다. "
        "기준 뜻을 직접 말하지 않으면 none (예: 발림성이 좋다 · 촉촉하다 · 부드럽다만 있음). "
        "유분 · 피지 · 번들거림은 이 기준이 아님 → none (그건 번들거림 없음). "
        "'달라붙는다'를 피부에 잘 밀착된다는 칭찬으로 쓴 말도 none"),
    "끈적임없음": (
        "바른 뒤 끈적이거나 달라붙지 않는지. positive = 끈적이지 않다 · 달라붙지 않다, negative = 끈적인다 · 쩍쩍 붙는다. "
        "발림성이 좋다 · 촉촉하다 · 가볍다만 있고 끈적임 · 달라붙음 이야기가 없으면 none"),
    "보습": (
        "촉촉함 · 수분감, 건조하거나 당기지 않는지. positive = 촉촉하다 · 건조하지 않다 · 안 당긴다, "
        "negative = 건조하다 · 당긴다 · 각질이 일어난다. "
        "다른 제품(기초 · 수분크림)의 보습 얘기, 아직 안 써 보고 기대만 하는 말은 none"),
    "자극없음": (
        "피부 자극 · 따가움 · 트러블 없이 순한지. positive = 순하다 · 자극 없다 · 트러블 없다, "
        "negative = 따갑다 · 트러블이 났다 · 뒤집어졌다 · 화끈거린다. "
        "눈 시림 · 눈 따가움은 이 기준이 아님 → none (눈 얘기와 피부 얘기가 같이 있으면 피부 얘기만 봄)"),
    "백탁없음": (
        "바른 뒤 하얗게 뜨지 않는지. positive = 백탁 없다 · 하얗게 안 뜬다, negative = 백탁 있다 · 하얗게 뜬다 · 허옇다. "
        "톤업(일부러 밝게 보정) · 화사해짐은 이 기준이 아님 → none. 화장 들뜸 · 각질 들뜸도 none"),
    "밀림없음": (   # 화면 이름 "화장 궁합" (11-28: 밀림 없음 + 들뜸 · 끼임)
        "바른 뒤 밀리거나 뭉치지 않고, 위에 올린 화장이 들뜨거나 끼지 않고 잘 먹는지. "
        "positive = 안 밀린다 · 뭉치지 않는다 · 화장이 잘 먹는다 · 들뜨지 않는다 · 모공 · 각질에 끼지 않는다, "
        "negative = 밀린다 · 때처럼 나온다 · 뭉친다 · 들뜬다 · 낀다. "
        "시간이 지나 화장이 무너진다 · 지워진다는 지속력이지 이 기준이 아님 → none. 백탁을 '하얗게 뜬다'고 한 말도 none"),
    "발림성": (
        "펴 바를 때 부드럽게 잘 펴지는지. positive = 부드럽게 발린다 · 잘 펴진다 · 발림성이 좋다, "
        "negative = 뻑뻑하다 · 잘 안 펴진다 · 뭉쳐서 발린다. "
        "흡수 · 끈적임 · 화장 밀림만 말한 리뷰는 none. 제형 설명만 있는 리뷰('로션 타입이에요')도 none"),
    "번들거림없음": (
        "바른 뒤 유분 · 피지로 번들거리지 않는지. positive = 번들거리지 않는다 · 유분이 안 올라온다 · 피지를 잡아 준다 · 기름지지 않다, "
        "negative = 번들거린다 · 유분이 많다 · 기름지다 · 개기름이 돈다. "
        "다음은 none: 자기 피부 소개만 있는 말('지성이라 유분이 많은데'), 일부러 낸 광 · 윤기를 좋게 말한 것('물광이 예뻐요', '은은한 광'), "
        "다른 제품의 유분 얘기"),
    "지속력": (
        "바른 선크림 · 그 위 화장이 시간이 지나도 지워지거나 무너지지 않고 유지되는지 (땀 · 물에 안 지워짐 포함). "
        "positive = 오래 간다 · 안 무너진다 · 안 지워진다, negative = 금방 지워진다 · 무너진다. "
        "다음은 none: 용량을 오래 쓴다 · 금방 다 쓴다, 오래 써 왔다, 유통기한이 길다, "
        "그리고 촉촉함 · 보습 · 수분감 · 산뜻함 · 시원함 · 피부 편안함이 오래 간다 · 유지된다 (선크림 막이나 화장이 남아 있는 얘기가 아니면 none). "
        "제품 설명 · 광고 문구를 옮긴 말(예: '12시간 지속 테스트 완료')도 none. "
        "예: '오후까지 화장이 안 무너져요' → positive, '땀 흘려도 안 지워져요' → positive, '금방 지워져요' → negative, "
        "'촉촉함이 오래 유지돼요' → none, '저녁까지 촉촉해요' → none, '쿨링감이 오래 가요' → none, "
        "'보송함이 오래 유지돼요' → none, '피부톤이 자연스럽게 유지돼요'(백탁 없음 얘기) → none, '용량이 많아 오래 써요' → none"),
    "눈시림없음": (
        "눈가에 발라도 눈이 시리거나 따갑지 않은지. positive = 눈시림 없다 · 눈 안 따갑다, "
        "negative = 눈이 시리다 · 따갑다 · 눈물이 난다. "
        "눈이 아닌 피부 자극 · 따가움은 이 기준이 아님 → none"),
}


# 7개 기준 공통 판별 규칙 (11-28 3차): 부정 표본에서 "그 기준은 좋다는데 다른 게 불만 → negative"가
#   발림성 6/20 · 보습 6/20 · 화장 궁합 4/20 → 기준 문제가 아니라 판별 방식 문제 → 모든 기준 · 모든 리뷰에 같은 규칙
COMMON_RULE = (
    "공통 규칙: 그 기준에 대해 한 말만 보고 판별하세요. 리뷰의 전체 분위기 · 별점 · 재구매 여부, "
    "다른 기준에 대한 불만이나 칭찬은 보지 않습니다. "
    "그 기준은 좋다고 하고 다른 것을 불평하면 positive, 그 기준은 나쁘다고 하고 다른 것을 칭찬하면 negative. "
    "한 리뷰 안에서 그 기준에 대한 말이 엇갈리면(예: '바를 땐 촉촉한데 오후엔 건조해요') "
    "마지막에 내린 평가나 더 강하게 말한 쪽을 따르고, 판단이 안 서면 none. "
    "예: '발림성은 좋은데 유분이 올라와요' → 발림성 positive, 번들거림 없음 negative / "
    "'촉촉한데 백탁이 심해요' → 보습 positive, 백탁 없음 negative / "
    "'부드럽게 발리는데 톤업이 안 돼요' → 발림성 positive / "
    "'순하긴 한데 너무 건조해요' → 순함 positive, 보습 negative"
)
# 부정 검증용 규칙 (11-28, 4차 부정 표본에서 남은 오류: 다른 제품 · 원래 피부 소개 · 추측을 negative로 읽음)
# ※ 쓰지 않음 · 시험 안 함: 어떤 판별 경로에도 연결하지 않았고, 시험(eval/neg_rule_test.py)도 크레딧 소진으로 돌리지 못함.
#   라벨은 4차(11b932d)에서 굳힘. 크레딧을 충전한 뒤 시험부터 할 때 쓰려고 남겨 둠
NONE_RULE = (
    "none 규칙: 이 제품이 아닌 다른 제품 이야기, 이 제품을 쓰기 전 원래 피부 상태 소개, "
    "다른 사람 · 다른 피부타입에 대한 추측('건성은 건조할 듯', '지성은 번들거릴 듯')은 그 기준을 이 제품에 대해 "
    "평가한 말이 아니므로 none. "
    "예: '전에 쓰던 선크림은 백탁이 심했는데 이건 괜찮아요' → 백탁 없음 positive / "
    "'제가 원래 피부가 예민하고 건조한 편이에요' → 순함 none, 보습 none / "
    "'저는 괜찮았는데 건성분들은 좀 건조할 수도' → 보습 none"
)


class Counter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0
        self.tokens = 0

    def on_chat_model_start(self, *a, **k):
        self.calls += 1

    def on_llm_end(self, response, **k):
        for gens in response.generations:
            for g in gens:
                um = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.tokens += um.get("total_tokens", 0)


COUNT = Counter()


def ensure_table():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {TABLE} (
                    review_id  TEXT NOT NULL,
                    goods_no   VARCHAR(20) NOT NULL,
                    aspect     VARCHAR(40) NOT NULL,
                    sentiment  VARCHAR(10) NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW(),
                    PRIMARY KEY (review_id, aspect)
                )""")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS aspect_search_words (
                    aspect VARCHAR(40) PRIMARY KEY, words TEXT NOT NULL, created_at TIMESTAMP DEFAULT NOW())""")
        conn.commit()
    finally:
        conn.close()


def search_words(aspect: str) -> list[str]:
    """기본 단어 + LLM 보충 (기본 단어를 품은 표현만) — 처음 한 번 만들고 저장"""
    key = f"v2:{aspect}"
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT words FROM aspect_search_words WHERE aspect = %s", (key,))
            row = cur.fetchone()
        if row:
            return json.loads(row[0])
        words = list(BASE_WORDS[aspect])
        from graph.llm import get_llm
        for attempt in range(3):
            try:
                r: MoreWords = get_llm().with_structured_output(MoreWords).invoke([
                    {"role": "system", "content": "선크림 리뷰에서 아래 기준을 말할 때 쓰는 단어를 보충하세요. "
                                                  "검색용이라 2~4글자 어간으로. 너무 흔한 단어('좋', '선크림')는 빼세요."},
                    {"role": "human", "content": f"기준: {aspect} — {DESC[aspect]}\n이미 있는 단어: {words}"},
                ], config={"callbacks": [COUNT]})
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3)
        base = [compact(b) for b in words]
        for w in r.words:
            w = compact(w)
            if 2 <= len(w) <= 6 and w not in words and any(b in w for b in base):
                words.append(w)
        with conn.cursor() as cur:
            cur.execute("INSERT INTO aspect_search_words (aspect, words) VALUES (%s, %s) ON CONFLICT (aspect) DO NOTHING",
                        (key, json.dumps(words, ensure_ascii=False)))
        conn.commit()
        return words
    finally:
        conn.close()


def all_reviews() -> list[dict]:
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id::text, goods_no, content FROM reviews")
            return [{"id": a, "goods_no": b, "content": c or ""} for a, b, c in cur.fetchall()]
    finally:
        conn.close()


# 단어 안에 우연히 들어간 경우를 지우고 찾음 (11-28 문서 세션 대조에서 발견)
#   지속력 "무너" ← "너무너무"(공백 없이 이으면 "…무너…"), 밀림 "끼지" ← "느끼지"
IGNORE_RE = {
    "지속력": r"(너무)+너?",
    "밀림없음": r"느끼",
    # 기준 7개 (11-28): 단어 속 우연 일치
    "발림성": r"발리(?=섬)|발려(?=서$)",
    "번들거림없음": r"기름종이|피지오겔",   # 피지오겔: 브랜드 이름 (문서 세션 대조에서 발견)
}


def has_word(text: str, words: list[str], aspect: str = "") -> bool:
    import re
    c = compact(text)
    if aspect in IGNORE_RE:
        c = re.sub(IGNORE_RE[aspect], " ", c)
    return any(w in c for w in words)


def _judge_batch(aspect: str, words: list[str], batch: list[dict]) -> list[tuple[str, str, str]]:
    from graph.llm import get_judge_llm
    text = "\n".join(f"[{i}] {excerpt(r['content'], tuple(words))}" for i, r in enumerate(batch))
    for attempt in range(3):
        try:
            res: BatchJudgment = get_judge_llm().with_structured_output(BatchJudgment).invoke([
                {"role": "system", "content":
                    f"선크림 리뷰마다 기준 '{aspect}'에 대해 판별하세요: {DESC[aspect]}\n"
                    "그 기준에 대해 좋다는 말이면 positive, 나쁘다는 말이면 negative, "
                    "그 기준 얘기가 아니거나 판단할 수 없으면 none. 모든 리뷰 번호에 하나씩.\n" + COMMON_RULE},
                {"role": "human", "content": text},
            ], config={"callbacks": [COUNT]})
            got = {j.i: j.s for j in res.items}
            return [(r["id"], r["goods_no"], got.get(i, "none")) for i, r in enumerate(batch)]
        except Exception:
            time.sleep(2 * (attempt + 1))
    return []   # 실패한 묶음은 저장하지 않음 → 다시 돌리면 그 리뷰만 판별


def run(aspect: str, reviews: list[dict]) -> dict:
    t0 = time.time()
    c0, k0 = COUNT.calls, COUNT.tokens
    words = search_words(aspect)
    target = [r for r in reviews if has_word(r["content"], words, aspect)]
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT review_id FROM {TABLE} WHERE aspect = %s", (aspect,))
            done = {x for (x,) in cur.fetchall()}
    finally:
        conn.close()
    todo = [r for r in target if r["id"] not in done]
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(lambda b: _judge_batch(aspect, words, b), batches))
    rows = [x for res in results for x in res]
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {TABLE} (review_id, goods_no, aspect, sentiment) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (review_id, aspect) DO NOTHING",
                [(rid, g, aspect, s) for rid, g, s in rows])
        conn.commit()
    finally:
        conn.close()
    info = {"aspect": aspect, "words": words, "word_reviews": len(target), "judged_now": len(rows),
            "failed": len(todo) - len(rows), "seconds": round(time.time() - t0, 1),
            "llm_calls": COUNT.calls - c0, "tokens": COUNT.tokens - k0}
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


def redo_criteria7(aspect: str):
    """기준 7개: 새 기준은 단어만 넣고, 합친 산뜻함은 기존 산뜻함 · 끈적임없음 라벨을 백업한 뒤 지움"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE}_round1 (LIKE {TABLE} INCLUDING ALL)")
            if aspect == "산뜻함":
                for old in ("산뜻함", "끈적임없음"):
                    cur.execute(f"INSERT INTO {TABLE}_round1 SELECT * FROM {TABLE} WHERE aspect = %s ON CONFLICT DO NOTHING", (old,))
                    cur.execute("SELECT words FROM aspect_search_words WHERE aspect = %s", (f"v2:{old}",))
                    row = cur.fetchone()
                    if row:
                        cur.execute("INSERT INTO aspect_search_words (aspect, words) VALUES (%s, %s) ON CONFLICT (aspect) DO NOTHING",
                                    (f"v2r1:{old}", row[0]))
                cur.execute(f"DELETE FROM {TABLE} WHERE aspect = '산뜻함'")
            cur.execute("INSERT INTO aspect_search_words (aspect, words) VALUES (%s, %s) "
                        "ON CONFLICT (aspect) DO UPDATE SET words = EXCLUDED.words",
                        (f"v2:{aspect}", json.dumps(CRITERIA7_WORDS[aspect], ensure_ascii=False)))
        conn.commit()
    finally:
        conn.close()


def redo_round2(aspect: str):
    """2차 보강: 1차 라벨 · 검색 단어를 백업(review_aspects_v2_round1, 'v2r1:' 행)하고 그 기준만 지운 뒤 단어를 넓힘"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE}_round1 (LIKE {TABLE} INCLUDING ALL)")
            cur.execute(f"INSERT INTO {TABLE}_round1 SELECT * FROM {TABLE} WHERE aspect = %s ON CONFLICT DO NOTHING", (aspect,))
            cur.execute("SELECT words FROM aspect_search_words WHERE aspect = %s", (f"v2:{aspect}",))
            (old_words,) = cur.fetchone()
            cur.execute("INSERT INTO aspect_search_words (aspect, words) VALUES (%s, %s) ON CONFLICT (aspect) DO NOTHING",
                        (f"v2r1:{aspect}", old_words))
            words = json.loads(old_words)
            words += [w for w in ROUND2_WORDS[aspect] if w not in words]
            cur.execute("UPDATE aspect_search_words SET words = %s WHERE aspect = %s",
                        (json.dumps(words, ensure_ascii=False), f"v2:{aspect}"))
            cur.execute(f"DELETE FROM {TABLE} WHERE aspect = %s", (aspect,))
        conn.commit()
    finally:
        conn.close()


def redo_aspect(aspect: str):
    """판별 설명만 바꿔 한 기준을 다시 판별 (단어는 그대로): 이전 라벨을 {TABLE}_round1에 '{기준}#전' 이름으로 백업 후 지움"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"CREATE TABLE IF NOT EXISTS {TABLE}_round1 (LIKE {TABLE} INCLUDING ALL)")
            cur.execute(f"INSERT INTO {TABLE}_round1 (review_id, goods_no, aspect, sentiment, created_at) "
                        f"SELECT review_id, goods_no, %s, sentiment, created_at FROM {TABLE} WHERE aspect = %s ON CONFLICT DO NOTHING",
                        (f"{aspect}#전", aspect))
            cur.execute(f"DELETE FROM {TABLE} WHERE aspect = %s", (aspect,))
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    ensure_table()
    revs = all_reviews()
    if sys.argv[1:2] == ["--redo"]:
        for a in sys.argv[2:]:
            redo_aspect(a)
        sys.argv = sys.argv[:1] + sys.argv[2:]
    if sys.argv[1:2] == ["--criteria7"]:
        for a in CRITERIA7_WORDS:
            redo_criteria7(a)
        sys.argv = sys.argv[:1] + list(CRITERIA7_WORDS)
    if sys.argv[1:2] == ["--round2"]:
        for a in ROUND2_WORDS:
            redo_round2(a)
        sys.argv = sys.argv[:1] + list(ROUND2_WORDS)
    aspects = sys.argv[1:] or list(BASE_WORDS)
    log = [run(a, revs) for a in aspects]
    path = "eval/stage_logs/relabel_v2_run.json"
    try:
        old = json.load(open(path))
    except Exception:
        old = []
    json.dump(old + log, open(path, "w"), ensure_ascii=False, indent=1)
