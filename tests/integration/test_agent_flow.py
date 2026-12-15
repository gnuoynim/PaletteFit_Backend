"""에이전트 End-to-End 흐름 (시나리오 A~E).

POST /api/agent → 의도 판단 → 옷 분석(OpenCV 색 추출 + Delta-E 점수) → Reflection → 후속 도구 → SSE.
Gemini 호출만 Fake로 대체하고 나머지(라우터·캐시·색 계산·규칙·세션 저장소)는 실제 코드가 실행된다.
옷 사진은 Pillow로 만든 단색 이미지이며, 점수는 실제 파이프라인이 계산한다
(여름 쿨톤 기준 실측: 하늘색 100 / 베이지 54 / 머스터드 3).
"""
import pytest

from schemas import ClothingResponse
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import (
    CLASSIFY, DECIDE, FACE, FEEDBACK, REFLECT, VERIFY, FunctionCall,
)
from google.genai import errors as genai_errors

pytestmark = pytest.mark.e2e

CLOTHING_HEAD = [("thinking", "perceive"), ("thinking", "decide"), ("thinking", "act"), ("clothing_result", None)]


def shape(events):
    """이벤트 순서를 (type, thinking step) 튜플로."""
    return [(e["type"], e.get("step")) for e in events]


def to_closet_summary(result: dict, status: str) -> dict:
    """프론트 toSummary()와 같은 규칙 — 사용자가 결과 카드에서 결정을 누른 상황을 재현."""
    return {k: result[k] for k in ("label", "color", "category", "fit", "score", "colorHex")} | {"status": status}


class TestScenarioA_GoodFitDuplicate:
    """의류 사진 → 의도 분류 → 궁합 분석 → 75점 이상 → 가진 옷과 유사 → 중복 구매 안내."""

    def test_flow(self, agent, fake_gemini, with_tone):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "imageIntent": "clothing",
                       "closetMemory": d.demo_like_closet()})

        assert shape(ev) == CLOTHING_HEAD + [
            ("thinking", "reflect"), ("thinking", "decide"), ("closet_match", None),
            ("text", None), ("actions", None), ("DONE", None)]

        result = d.of_type(ev, "clothing_result")[0]["data"]
        ClothingResponse(**result)  # 공개 스키마 준수
        assert (result["score"], result["fit"], result["color"]) == (96, "잘 어울림", "스카이블루")

        match = d.of_type(ev, "closet_match")[0]["data"]
        assert [m["label"] for m in match["matches"]] == ["스카이블루 옥스퍼드 셔츠"]
        assert "옷장에 비슷한 스카이블루 옷이 1벌" in d.texts(ev)
        assert d.button_actions(ev) == ["clothing", "open_closet", "save_to_closet"]

        assert not d.of_type(ev, "alt_colors")  # 실행되면 안 되는 도구
        reflect = [e for e in ev if e.get("step") == "reflect"][0]
        assert "규칙으로 판단" in reflect["label"]
        # LLM 호출: 의도 1 + 옷 분석 3(카테고리·색 검증·설명) + Reflection 0
        assert fake_gemini.kinds() == [DECIDE, CLASSIFY, VERIFY, FEEDBACK]


class TestScenarioB_Conditional:
    """의류 사진 → 궁합 분석 → 50~74점 → 사용자 맥락(옷장) 확인 → LLM Reflection → 후속 선택지."""

    def test_flow_llm_decides_no_chain(self, agent, fake_gemini, with_tone):
        with_tone()
        closet = [d.OWNED_SKY_SHIRT, d.OWNED_LAVENDER]
        _, ev = agent({"image": d.solid_image_b64(d.BEIGE), "closetMemory": closet})

        assert shape(ev) == CLOTHING_HEAD + [
            ("thinking", "reflect"), ("thinking", "decide"), ("text", None), ("actions", None), ("DONE", None)]
        result = d.of_type(ev, "clothing_result")[0]["data"]
        assert (result["score"], result["fit"]) == (53, "애매함")

        assert fake_gemini.count(REFLECT) == 1
        assert "가진 옷" in fake_gemini.last(REFLECT).text and "라벤더 니트" in fake_gemini.last(REFLECT).text
        assert "AI 판단" in [e for e in ev if e.get("step") == "reflect"][0]["label"]
        assert d.button_actions(ev) == ["clothing", "better_color", "save_to_closet"]  # 대안 색은 사용자 선택지로
        assert not ({"alt_colors", "closet_match"} & set(d.types_of(ev)))
        assert fake_gemini.count() == 5

    def test_flow_llm_chains_alternative_colors(self, agent, fake_gemini, with_tone):
        with_tone()
        fake_gemini.set(REFLECT, {"chain": True, "tool": "find_better_color", "reasoning": "베이지가 애매해 대안 제시"})
        _, ev = agent({"image": d.solid_image_b64(d.BEIGE)})
        assert shape(ev) == CLOTHING_HEAD + [
            ("thinking", "reflect"), ("thinking", "decide"), ("alt_colors", None),
            ("text", None), ("actions", None), ("DONE", None)]
        assert fake_gemini.count(REFLECT) == 1
        assert d.button_actions(ev) == ["clothing", "save_to_closet"]
        assert ev[-1]["type"] == "DONE"


class TestScenarioC_NotRecommended:
    """의류 사진 → 궁합 분석 → 50점 미만 → 규칙 기반 대안 색 → LLM Reflection 생략."""

    def test_flow(self, agent, fake_gemini, with_tone):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.MUSTARD), "imageIntent": "clothing"})
        assert shape(ev) == CLOTHING_HEAD + [
            ("thinking", "reflect"), ("thinking", "decide"), ("alt_colors", None),
            ("text", None), ("actions", None), ("DONE", None)]

        result = d.of_type(ev, "clothing_result")[0]["data"]
        assert (result["score"], result["fit"]) == (9, "비추천")
        assert "피해야 할 색상과 유사" in result["reasonTags"]

        alts = d.of_type(ev, "alt_colors")[0]["data"]
        assert alts["colorHex"] == result["colorHex"] and 1 <= len(alts["alternatives"]) <= 3
        best_hexes = {c["hex"] for c in d.summer_tone()["bestColors"]}
        assert {a["hex"] for a in alts["alternatives"]} <= best_hexes

        assert fake_gemini.count(REFLECT) == 0
        assert fake_gemini.kinds() == [DECIDE, CLASSIFY, VERIFY, FEEDBACK]  # 총 4회
        assert not d.of_type(ev, "closet_match")
        assert d.button_actions(ev) == ["clothing", "save_to_closet"]


class TestScenarioE_ApiFailure:
    """의도 판단 실패 → Fallback → 가능한 분석 수행 또는 적절한 안내."""

    QUOTA = genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                     "message": "Quota exceeded. Please retry in 20s."}})

    def test_decide_quota_error_falls_back_to_chosen_menu(self, agent, fake_gemini, with_tone):
        with_tone()
        fake_gemini.set(DECIDE, self.QUOTA)
        _, ev = agent({"image": d.solid_image_b64(d.MUSTARD), "imageIntent": "clothing"})

        decide = [e for e in ev if e.get("step") == "decide"][0]
        assert decide["confidence"] == "낮음"
        assert "AI 사용량이 몰려" in decide["detail"]
        assert d.of_type(ev, "clothing_result")[0]["data"]["score"] == 9
        assert d.of_type(ev, "alt_colors")
        assert fake_gemini.count(DECIDE) == 1  # 재시도하지 않음
        assert ev[-1]["type"] == "DONE"

    def test_decide_failure_without_tone_and_tone_also_rate_limited(self, agent, fake_gemini, session_store):
        fake_gemini.set(DECIDE, self.QUOTA)
        fake_gemini.set(FACE, self.QUOTA)
        _, ev = agent({"image": d.face_like_image_b64()})
        assert "1분쯤 뒤에 다시 시도" in d.texts(ev)
        assert d.button_actions(ev) == ["upload_tone", "select_tone"]
        assert not d.of_type(ev, "tone_result")
        assert not any(session_store.rglob("tone.json"))  # 실패한 분석은 저장하지 않음
        assert (fake_gemini.count(DECIDE), fake_gemini.count(FACE)) == (1, 1)
        assert ev[-1]["type"] == "DONE"
