from typing import Literal, NotRequired
from langgraph.graph import MessagesState
from langchain_core.documents import Document


class GraphState(MessagesState):
    # 항상 존재 (기본값 보장)
    needs_skin_type: bool = False

    # 없을 수도 있는 필드
    query_type: NotRequired[Literal["추천", "비교", "필터해석", "follow_up", "refine", "기타"] | None]
    skin_type: NotRequired[str]
    skin_tone: NotRequired[str]
    products_mentioned: NotRequired[list[str]] # intake_node에서 추출 -> 유저가 언급한 제품명 목록 
    retrieved_docs: NotRequired[list[Document]] # 검색된 리뷰들을 담는 리스트
    recommended_products: NotRequired[list[str]] # 이미 추천한 제품 코드(goods_no) — 대화 동안 누적, refine에서 제외
    product_summaries: NotRequired[list[str]] # 비교 서브그래프 제품별 LLM 요약 결과
    selected_products: NotRequired[list[str]]
    last_query_type: NotRequired[str]
    review_insights: NotRequired[dict] # review_insight_node에서 추출 -> retrieved_docs 전체를 LLM이 분석한 결과
    structured_compare_result: NotRequired[dict] # 비교 서브그래프 축별 winner/draw 결과
    compare_axes: NotRequired[list[str]] # 비교 서브 그래프 LLM이 질문에서 추출한 비교 기준 목록
    user_needs: NotRequired[list[str]]  # UserNeeds.primary → aspects 목록
    rewritten_question: NotRequired[str]  # intake가 대화 이력을 반영해 만든 검색용 질문 (대화 기록에는 넣지 않음)
    skin_asked: NotRequired[bool]  # 피부타입을 이미 한 번 물었음 → 다시 묻지 않음. skin_type이 비어 있으면 "모름"으로 기억 (대화 끝까지)
    skin_type_note: NotRequired[str]  # 되묻기 답을 해석했을 때 답변에 밝힐 문장 (예: "'건조하고 잘 당겨요'라고 하셔서 건성 기준으로 봤어요")
    need_quotes: NotRequired[list[str]]  # user_needs와 같은 순서의 근거 문구 (사용자 말 그대로)
    needs_carried: NotRequired[bool]  # 이번 질문에 기준이 없어 앞 기준을 이어 썼음 → 답변에서 밝힘
    other_needs: NotRequired[list[str]]
    asked_terms: NotRequired[list[str]]     # 11-30: 이번 말에서 AI가 뽑은 물은 표현 그대로 (실행 기록용)
    asked_choices: NotRequired[list[list[str]]]    # 12-01 v3: [표현, 고른 기준] (실행 기록용)
    intake_raw: NotRequired[str | None]     # 12-01: 질문 해석 파싱 전 원본 (실행 기록용)
    last_results: NotRequired[dict]  # 가장 최근 결과 종류별 1개 {"recommend": {goods_nos, names, needs}, "compare": {...}, "summarize": {...}}
    turn: NotRequired[int]  # 사용자 질문 번호 (last_results의 기억 범위 판단)
    asked: NotRequired[list[str]]  # 이미 한 되묻기 종류 ("skin_type" | "ambiguous" | "compare_products") — 대화에서 종류별 1번
    resolved_goods: NotRequired[list[str]]  # 이번 질문에서 확정된 제품 코드
    resolved_map: NotRequired[dict]  # 이름 → 제품 코드 (되묻기 답으로 고른 것)
    ambiguous: NotRequired[list[dict]]  # 여러 제품에 걸린 이름과 후보
    not_found: NotRequired[list[dict]]  # 30개에 없는 이름과 비슷한 후보
    stale_reference: NotRequired[bool]  # 기억 범위 밖 결과를 가리킴
    resolve_notices: NotRequired[list[str]]  # 제품 확정 과정에서 밝힐 안내
    tool_result: NotRequired[dict]  # 이번 턴 도구 결과 {status, data, markdown, notices}  # 기준 7개(user_needs) 밖의 기준 원문 (예: ["향 없는"]) → 답변에서 집계 데이터 없음을 밝힘




 # 검색된 리뷰들을 담는 리스트
'''
    ChromaDB에서 검색 결과를 반환할 때 이 형태로 돌려줌

    Document(
        page_content="올영에서 바로 구할수 있어서 좋아요...",  # 리뷰 본문
        metadata={
            "goods_name": "비오레 UV ...",
            "score": 4,
            "skin_type": "A03",
            ...
        }
    )

 '''


'''
products_mentioned   : 예) "달바 vs 라운드랩 비교해줘" -> ["달바", " 라운드랩"]
recommended_products : 예) {"recommended": ["달바", "구달"]} → ["달바", "구달"]
                          follow_up/refine에서 "이전에 추천한 제품"으로 활용
product_summaries    : 예) ["달바: 발림성 좋고 산뜻함, 지성 추천","라운드랩: 보습 강함, 건성 추천"]
review_insights      : 예) { "달바":
                                    {
                                    "positive_keywords": ["산뜻함", "가벼움"],
                                    "negative_keywords": ["끈적임", "건조함"],
                                    "failure_points": ["민감성 트러블"],
                                    "overall_sentiment": "긍정"} ,
                            "구달": {"positive_keywords": [...], ...},
                                                                         }

                            
structured_compare_result : 예) {
                                "발림성": {"winner": "달바", "draw": False},
                                "보습력": {"winner": "라운드랩", "draw": False},
                                "자극도": {"winner": None, "draw": True}
                                }


compare_axes          :  예 )  "달바 vs 라운드랩 지성 기준 비교" → ["발림성", "끈적임", "자극도"]


'''