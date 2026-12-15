"""P0 — 의도 분류(agent_decide)와 도구 선택·실행 분기 (routers/agent.py).

⚠️ 이 테스트는 Gemini 응답을 각본(Fake)으로 고정한다. 검증 대상은
"모델이 X라고 답했을 때 에이전트가 올바른 도구만 실행하는가"라는 분기·실행 로직이며,
실제 Gemini의 이미지 인식/의도 분류 정확도는 측정하지 않는다.
"""
import pytest

from routers import agent as agent_router
from services import ai_service

from tests.fixtures import data as d
from tests.fixtures.fake_gemini import (
    CLASSIFY, DECIDE, FACE, REFLECT, FunctionCall, RawResponse,
)


# ─────────────────────────────────────────────
# agent_decide: Gemini function call → 의도 dict
# ─────────────────────────────────────────────

class TestAgentDecideParsing:
    IMG = d.solid_image_b64(d.SKY)

    def _decide(self, **kw):
        args = dict(message="", image_b64=self.IMG, has_tone=True, user_tone=d.summer_tone(), history=[])
        args.update(kw)
        return ai_service.agent_decide(**args)

    @pytest.mark.parametrize("tool", ["analyze_tone", "analyze_clothing", "find_better_color"])
    def test_function_call_becomes_intent(self, fake_gemini, tool):
        fake_gemini.set(DECIDE, FunctionCall(tool, {"reasoning": "근거", "confidence": "높음"}))
        out = self._decide()
        assert out == {"intent": tool, "reasoning": "근거", "confidence": "높음", "ask": ""}
        assert fake_gemini.count(DECIDE) == 1

    def test_clarification_carries_ask_message(self, fake_gemini):
        fake_gemini.set(DECIDE, FunctionCall("request_clarification",
                                             {"reasoning": "너무 어두움", "confidence": "높음", "ask": "밝은 곳에서 다시"}))
        out = self._decide()
        assert out["intent"] == "request_clarification"
        assert out["ask"] == "밝은 곳에서 다시"

    def test_missing_reasoning_and_confidence_get_defaults(self, fake_gemini):
        fake_gemini.set(DECIDE, FunctionCall("analyze_clothing", None))
        out = self._decide()
        assert out["intent"] == "analyze_clothing"
        assert out["reasoning"] == ""
        assert out["confidence"] == "보통"

    def test_no_function_call_falls_back_to_chat_with_model_text(self, fake_gemini):
        fake_gemini.set(DECIDE, RawResponse(text="무엇을 도와드릴까요?", candidates=[]))
        out = self._decide()
        assert out["intent"] == "chat"
        assert out["confidence"] == "낮음"
        assert out["text"] == "무엇을 도와드릴까요?"

    def test_unparseable_empty_response_falls_back_to_chat(self, fake_gemini):
        """candidates도 text도 없는 응답(파싱 불가) → 예외 없이 chat 의도."""
        fake_gemini.set(DECIDE, RawResponse(text=None, candidates=None))
        out = self._decide()
        assert out["intent"] == "chat"
        assert out["text"] == ""

    def test_unknown_tool_name_is_passed_through_unvalidated(self, fake_gemini):
        """현재 동작 기록: agent_decide는 도구 이름을 검증하지 않는다 → 라우터의 else 분기가 방어선."""
        fake_gemini.set(DECIDE, FunctionCall("delete_closet", {"reasoning": "?", "confidence": "높음"}))
        assert self._decide()["intent"] == "delete_closet"

    def test_find_better_color_tool_only_offered_when_tone_exists(self, fake_gemini):
        def names():
            cfg = fake_gemini.last(DECIDE).config
            return [f.name for f in cfg.tools[0].function_declarations]

        self._decide(has_tone=False, user_tone=None)
        assert names() == ["analyze_tone", "analyze_clothing", "request_clarification"]
        self._decide(has_tone=True)
        assert names() == ["analyze_tone", "analyze_clothing", "find_better_color", "request_clarification"]

    def test_every_tool_requires_reasoning_and_confidence(self, fake_gemini):
        self._decide()
        for f in fake_gemini.last(DECIDE).config.tools[0].function_declarations:
            assert {"reasoning", "confidence"} <= set(f.parameters.required)

    @pytest.mark.parametrize("intent,hint", [("tone", "얼굴 톤 분석"), ("clothing", "옷 궁합 분석")])
    def test_menu_choice_is_sent_as_hint_not_override(self, fake_gemini, intent, hint):
        self._decide(image_intent=intent)
        text = fake_gemini.last(DECIDE).text
        assert f"사용자가 업로드 메뉴에서 고른 의도: {hint}" in text
        assert "사진 피사체가 명백히 다르면 사진 기준으로 판단" in text

    def test_history_is_truncated_to_last_12(self, fake_gemini):
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
        self._decide(history=history)
        contents = fake_gemini.last(DECIDE).contents
        assert len(contents) == 12 + 1  # 이력 12 + 현재 요청 1
        assert contents[0].parts[0].text == "m8"
        assert contents[1].role == "model"

    def test_gemini_exception_propagates_to_router(self, fake_gemini):
        fake_gemini.set(DECIDE, TimeoutError("deadline exceeded"))
        with pytest.raises(TimeoutError):
            self._decide()


# ─────────────────────────────────────────────
# 라우터: 의도 → 실제 실행되는 도구
# ─────────────────────────────────────────────

@pytest.fixture
def tool_spies(spy):
    return {
        "tone": spy(agent_router, "analyze_tone_cached"),
        "clothing": spy(agent_router, "analyze_clothing_cached"),
        "alt": spy(agent_router, "find_alternative_colors_for_item"),
        "reflect": spy(agent_router, "agent_reflect"),
    }


def _executed(spies) -> set[str]:
    return {k for k, s in spies.items() if s.call_count}


class TestIntentDispatch:
    def test_face_photo_runs_only_analyze_tone(self, agent, fake_gemini, tool_spies):
        fake_gemini.set(DECIDE, FunctionCall("analyze_tone", {"reasoning": "셀카", "confidence": "높음"}))
        _, ev = agent({"image": d.face_like_image_b64(), "message": ""})
        assert _executed(tool_spies) == {"tone"}
        assert d.of_type(ev, "tone_result")
        assert not d.of_type(ev, "clothing_result")
        assert fake_gemini.count(CLASSIFY) == 0

    def test_clothing_photo_runs_analyze_clothing(self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert "clothing" in _executed(tool_spies)
        assert "tone" not in _executed(tool_spies)
        assert fake_gemini.count(FACE) == 0
        assert len(d.of_type(ev, "clothing_result")) == 1

    def test_alternative_color_request_runs_clothing_then_alt_colors_without_reflection(
            self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        fake_gemini.set(DECIDE, FunctionCall("find_better_color", {"reasoning": "다른 색 요청", "confidence": "높음"}))
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "message": "이 옷 다른 색은?"})
        assert _executed(tool_spies) == {"clothing", "alt"}
        assert d.of_type(ev, "alt_colors")
        assert fake_gemini.count(REFLECT) == 0  # 사용자가 명시 → Reflection 불필요

    def test_unclear_photo_asks_for_clarification_and_runs_no_tool(self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        fake_gemini.set(DECIDE, FunctionCall("request_clarification",
                                             {"reasoning": "흐림", "confidence": "높음", "ask": "더 밝은 사진을 올려주세요"}))
        _, ev = agent({"image": d.solid_image_b64("#101010")})
        assert _executed(tool_spies) == set()
        assert "더 밝은 사진을 올려주세요" in d.texts(ev)
        assert d.button_actions(ev) == ["upload_tone", "clothing"]
        assert ev[-1]["type"] == "DONE"

    def test_clarification_without_ask_uses_default_message_and_hides_clothing_button_without_tone(
            self, agent, fake_gemini, tool_spies):
        fake_gemini.set(DECIDE, FunctionCall("request_clarification", {"reasoning": "?", "confidence": "낮음"}))
        _, ev = agent({"image": d.solid_image_b64("#101010")})
        assert "사진을 다시 올려주세요" in d.texts(ev)
        assert d.button_actions(ev) == ["upload_tone"]

    def test_menu_and_model_disagree_model_wins_and_reason_is_shown(self, agent, fake_gemini, with_tone, tool_spies):
        """메뉴는 '옷'인데 모델은 얼굴로 판단 → README대로 사진 기준(톤 분석) 실행 + 근거 노출."""
        with_tone()
        fake_gemini.set(DECIDE, FunctionCall("analyze_tone",
                                             {"reasoning": "옷 메뉴였지만 사진은 얼굴 셀카예요", "confidence": "보통"}))
        _, ev = agent({"image": d.face_like_image_b64(), "imageIntent": "clothing"})
        assert _executed(tool_spies) == {"tone"}
        decide_card = [e for e in ev if e["type"] == "thinking" and e["step"] == "decide"][0]
        assert "옷 메뉴였지만" in decide_card["detail"]
        assert decide_card["confidence"] == "보통"
        assert "옷 궁합 분석" in fake_gemini.last(DECIDE).text  # 힌트는 전달됨

    def test_unknown_tool_name_executes_nothing(self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        fake_gemini.set(DECIDE, FunctionCall("buy_it_now", {"reasoning": "구매", "confidence": "높음"}))
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert _executed(tool_spies) == set()
        assert fake_gemini.count() == 1  # decide 1회 외 추가 호출 없음
        assert ev[-1]["type"] == "DONE"

    def test_missing_reasoning_is_rendered_as_placeholder(self, agent, fake_gemini, with_tone):
        with_tone()
        fake_gemini.set(DECIDE, FunctionCall("analyze_clothing", {}))
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        card = [e for e in ev if e["type"] == "thinking" and e["step"] == "decide"][0]
        assert card["detail"].startswith("(이유 없음)")
        assert card["confidence"] == "보통"

    def test_unparseable_decide_response_falls_back_to_chat_reply(self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        fake_gemini.set(DECIDE, RawResponse(text=None, candidates=None))
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert _executed(tool_spies) == set()
        assert "명확한 의도를 읽지 못했습니다" in d.texts(ev)
        assert d.button_actions(ev) == ["upload_tone", "clothing"]

    def test_clothing_without_tone_guides_to_tone_first_and_skips_analysis(self, agent, fake_gemini, tool_spies):
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "imageIntent": "clothing"})
        assert _executed(tool_spies) == set()
        assert fake_gemini.count(CLASSIFY) == 0
        assert "먼저 퍼스널 톤이 필요해요" in d.texts(ev)
        assert d.button_actions(ev) == ["upload_tone", "select_tone"]

    def test_find_better_color_without_tone_is_also_blocked(self, agent, fake_gemini, tool_spies):
        """톤이 없으면 find_better_color 도구를 노출하지 않지만, 모델이 그래도 고르면 서버가 막는다."""
        fake_gemini.set(DECIDE, FunctionCall("find_better_color", {"reasoning": "x", "confidence": "높음"}))
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert _executed(tool_spies) == set()
        assert "먼저 퍼스널 톤이 필요해요" in d.texts(ev)


class TestExplicitButtonSkipsLLM:
    LAST = {"label": "머스터드 코트", "color": "머스터드", "category": "아우터", "fit": "비추천",
            "score": 3, "colorHex": d.MUSTARD, "status": "owned"}

    def test_better_color_button_runs_tool_with_zero_llm_calls(self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        _, ev = agent({"action": "better_color", "lastClothing": self.LAST, "message": "더 잘 받는 색"})
        assert fake_gemini.count() == 0
        assert _executed(tool_spies) == {"alt"}
        alt = d.of_type(ev, "alt_colors")[0]["data"]
        assert alt["colorHex"] == d.MUSTARD
        assert 1 <= len(alt["alternatives"]) <= 3
        assert d.types_of(ev) == ["thinking", "alt_colors", "text", "actions", "DONE"]

    def test_better_color_button_ignores_attached_image(self, agent, fake_gemini, with_tone, tool_spies):
        with_tone()
        agent({"action": "better_color", "lastClothing": self.LAST, "image": d.solid_image_b64(d.SKY)})
        assert fake_gemini.count() == 0
        assert _executed(tool_spies) == {"alt"}

    @pytest.mark.parametrize("has_tone,last", [(False, LAST), (True, None), (True, {**LAST, "colorHex": ""})])
    def test_better_color_button_without_prerequisites_guides_user(
            self, agent, fake_gemini, with_tone, tool_spies, has_tone, last):
        if has_tone:
            with_tone()
        payload = {"action": "better_color"}
        if last is not None:
            payload["lastClothing"] = last
        _, ev = agent(payload)
        assert fake_gemini.count() == 0
        assert _executed(tool_spies) == set()
        assert "먼저 옷 사진을 분석해야" in d.texts(ev)


def test_same_photo_reuses_decision_without_llm_call(agent, fake_gemini, with_tone):
    with_tone()
    img = d.solid_image_b64(d.SKY)
    agent({"image": img, "imageIntent": "clothing"})
    fake_gemini.reset_calls()
    _, ev = agent({"image": img, "imageIntent": "clothing"})
    assert fake_gemini.count(DECIDE) == 0
    card = [e for e in ev if e["type"] == "thinking" and e["step"] == "decide"][0]
    assert "AI 호출 0회" in card["detail"]
