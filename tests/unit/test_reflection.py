"""P0 — Reflection(_rule_reflect / agent_reflect)과 자동 도구 체이닝.

핵심 설계: "판단이 분명한 점수 구간은 규칙, 애매한 구간(50~74)만 LLM".
점수 경계(0/49/50/60/74/75/100)마다 어떤 경로로 판단했는지, 그리고 LLM Reflection 호출
횟수가 실제로 0인지 Fake의 call_count로 검증한다.
"""
import pytest

from routers import agent as agent_router
from routers.agent import _rule_reflect
from services import ai_service
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import REFLECT, RawResponse


def result(score: int, color="스카이블루", hex_="#B9D3EA", category="상의", label="셔츠") -> dict:
    fit = "잘 어울림" if score >= 75 else ("애매함" if score >= 50 else "비추천")
    return {"category": category, "label": label, "color": color, "colorHex": hex_, "secondaryColor": "",
            "secondaryHex": "", "fit": fit, "score": score, "reasonTags": [], "headline": "h", "reason": "",
            "tip": "", "nextAction": "", "altColors": ["#B0C4DE", "#E6E6FA", "#EBBCC8"]}


# ─────────────────────────────────────────────
# _rule_reflect — 순수 규칙
# ─────────────────────────────────────────────

class TestRuleReflectBoundaries:
    @pytest.mark.parametrize("score,expected", [
        (0, "find_better_color"),     # 비추천 경로
        (49, "find_better_color"),    # 규칙 기반 대안 색
        (50, None),                   # → AI 판단
        (60, None),
        (74, None),
        (75, "none"),                 # 규칙 (옷장에 비슷한 옷 없음)
        (100, "none"),
    ])
    def test_boundaries_without_closet_or_memory(self, score, expected):
        out = _rule_reflect(result(score), closet_items=[])
        assert (out[0] if out else None) == expected

    @pytest.mark.parametrize("score", [75, 100])
    def test_high_score_with_similar_owned_item_suggests_closet_match(self, score):
        out = _rule_reflect(result(score), [d.OWNED_SKY_SHIRT])
        assert out[0] == "suggest_closet_match"
        assert "중복" in out[1]

    @pytest.mark.parametrize("score", [75, 100])
    def test_high_score_with_only_wish_or_passed_similar_items_does_not_chain(self, score):
        out = _rule_reflect(result(score), [d.WISH_SKY_TEE, d.PASSED_SKY_KNIT])
        assert out[0] == "none"

    def test_missing_score_is_treated_as_ambiguous(self):
        r = result(60)
        del r["score"]
        assert _rule_reflect(r, []) is None


# ─────────────────────────────────────────────
# 라우터 통합: 점수 경계 → 실행된 체이닝 + LLM Reflection 호출 수
# (옷 분석 결과는 고정값으로 주입해 점수만 바꾼다)
# ─────────────────────────────────────────────

@pytest.fixture
def fixed_clothing(monkeypatch):
    holder = {}

    def _fake_cached(image, tone):
        return dict(holder["result"]), False

    monkeypatch.setattr(agent_router, "analyze_clothing_cached", _fake_cached)

    def _set(r: dict):
        holder["result"] = r
    return _set


BOUNDARY_TABLE = [
    # score, closet, 기대 체이닝 이벤트, 기대 LLM reflect 호출 수, 판단 경로
    (0, [], "alt_colors", 0, "규칙"),
    (49, [], "alt_colors", 0, "규칙"),
    (50, [], None, 1, "AI"),
    (60, [], None, 1, "AI"),
    (74, [], None, 1, "AI"),
    (75, [], None, 0, "규칙"),
    (75, [d.OWNED_SKY_SHIRT], "closet_match", 0, "규칙"),
    (100, [d.OWNED_SKY_SHIRT], "closet_match", 0, "규칙"),
    (100, [], None, 0, "규칙"),
]


@pytest.mark.parametrize("score,closet,chain_event,reflect_calls,path", BOUNDARY_TABLE)
def test_router_boundary_paths_and_llm_reflect_count(
        agent, fake_gemini, with_tone, fixed_clothing, score, closet, chain_event, reflect_calls, path):
    with_tone()
    fixed_clothing(result(score))
    _, ev = agent({"image": d.solid_image_b64(d.SKY), "closetMemory": closet})

    assert fake_gemini.count(REFLECT) == reflect_calls
    reflect_card = [e for e in ev if e["type"] == "thinking" and e["step"] == "reflect"][0]
    assert (("규칙으로 판단" if path == "규칙" else "AI 판단") in reflect_card["label"])

    chained = {"alt_colors", "closet_match"} & set(d.types_of(ev))
    assert chained == ({chain_event} if chain_event else set())
    assert ev[-1]["type"] == "DONE"


def test_llm_reflection_savings_over_boundary_table(agent, fake_gemini, with_tone, fixed_clothing):
    """7개 대표 점수(0/49/50/60/74/75/100) 중 LLM Reflection은 애매 구간 3회만 호출된다."""
    with_tone()
    for score in (0, 49, 50, 60, 74, 75, 100):
        fixed_clothing(result(score))
        agent({"image": d.solid_image_b64(d.SKY)})
    assert fake_gemini.count(REFLECT) == 3  # 매번 LLM을 부르는 설계라면 7회


class TestAmbiguousBandUsesLLM:
    def test_llm_can_chain_better_color(self, agent, fake_gemini, with_tone, fixed_clothing):
        with_tone()
        fixed_clothing(result(60))
        fake_gemini.set(REFLECT, {"chain": True, "tool": "find_better_color", "reasoning": "대안이 도움됨"})
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert d.of_type(ev, "alt_colors")
        assert any(e.get("detail") == "대안이 도움됨" for e in ev if e["type"] == "thinking")

    def test_llm_reflection_receives_current_closet_summary(self, agent, fake_gemini, with_tone, fixed_clothing):
        with_tone()
        fixed_clothing(result(60))
        agent({"image": d.solid_image_b64(d.SKY), "closetMemory": [d.OWNED_LAVENDER, d.PASSED_MUSTARD_KNIT]})
        prompt = fake_gemini.last(REFLECT).text
        assert "라벤더 니트" in prompt and "머스터드" not in prompt  # 예전 패스 기록은 요약에서 빠진다

    def test_llm_suggest_closet_match_without_real_match_falls_back_to_text(
            self, agent, fake_gemini, with_tone, fixed_clothing):
        """LLM이 중복 안내를 골랐지만 실제 가진 옷 중 비슷한 게 없으면 카드 없이 안내 문구만."""
        with_tone()
        fixed_clothing(result(60))
        fake_gemini.set(REFLECT, {"chain": True, "tool": "suggest_closet_match", "reasoning": "중복 확인"})
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert not d.of_type(ev, "closet_match")
        assert "옷장에 비슷한 옷도 없어서" in d.texts(ev)

class TestAgentReflectParsing:
    """agent_reflect의 LLM 응답 정규화."""

    def _reflect(self):
        return ai_service.agent_reflect(result(60), d.summer_tone(), "")

    @pytest.mark.parametrize("resp,expected_tool,expected_chain", [
        ({"chain": True, "tool": "find_better_color", "reasoning": "r"}, "find_better_color", True),
        ({"chain": True, "tool": "suggest_closet_match", "reasoning": "r"}, "suggest_closet_match", True),
        ({"chain": True, "tool": "buy_now", "reasoning": "r"}, "none", False),      # 잘못된 도구명
        ({"chain": False, "tool": "find_better_color", "reasoning": "r"}, "none", False),  # chain=false 우선
        ({"chain": True, "tool": "none"}, "none", False),
        ({}, "none", False),
    ])
    def test_normalizes_tool_and_chain(self, fake_gemini, resp, expected_tool, expected_chain):
        fake_gemini.set(REFLECT, resp)
        out = self._reflect()
        assert (out["tool"], out["chain"]) == (expected_tool, expected_chain)
        assert out["reasoning"]  # 비어 있으면 기본 문구

    def test_invalid_json_means_no_chain(self, fake_gemini):
        fake_gemini.set(REFLECT, RawResponse(text="not json {", candidates=[]))
        assert self._reflect()["tool"] == "none"

    def test_exception_is_swallowed_and_reported_in_reasoning(self, fake_gemini):
        fake_gemini.set(REFLECT, RuntimeError("503 UNAVAILABLE backend overloaded"))
        out = self._reflect()
        assert out == {"chain": False, "tool": "none", "reasoning": "reflect 실패: 503 UNAVAILABLE backend overloaded"}


class TestChainingSafety:
    def test_chained_tool_runs_at_most_once_per_request(self, agent, fake_gemini, with_tone, fixed_clothing, spy):
        with_tone()
        fixed_clothing(result(10))
        alt = spy(agent_router, "find_alternative_colors_for_item")
        close = spy(agent_router, "find_closet_match_for_item")
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "closetMemory": [d.OWNED_SKY_SHIRT]})
        assert alt.call_count == 1
        assert close.call_count == 0  # 50점 미만은 중복 검사 자체를 하지 않음
        assert len(d.of_type(ev, "alt_colors")) == 1
        assert len(d.of_type(ev, "clothing_result")) == 1

    def test_forced_better_color_skips_reflection_entirely(self, agent, fake_gemini, with_tone, fixed_clothing, spy):
        from tests.fixtures.fake_gemini import DECIDE, FunctionCall
        with_tone()
        fixed_clothing(result(90))
        fake_gemini.set(DECIDE, FunctionCall("find_better_color", {"reasoning": "r", "confidence": "높음"}))
        rr = spy(agent_router, "_rule_reflect")
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert rr.call_count == 0 and fake_gemini.count(REFLECT) == 0
        assert "reflect" not in d.thinking_steps(ev)

    def test_empty_alternatives_still_finishes_cleanly(self, agent, with_tone, fixed_clothing, monkeypatch):
        with_tone()
        fixed_clothing(result(10))
        monkeypatch.setattr(agent_router, "find_alternative_colors_for_item", lambda *_: [])
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert not d.of_type(ev, "alt_colors")
        assert "다른 색을 시도해보세요" in d.texts(ev)
        assert ev[-1]["type"] == "DONE"

    def test_router_level_reflect_failure_keeps_result(self, agent, fake_gemini, with_tone, fixed_clothing, monkeypatch):
        with_tone()
        fixed_clothing(result(60))

        def boom(*_a, **_k):
            raise RuntimeError("reflect down")
        monkeypatch.setattr(agent_router, "agent_reflect", boom)
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert d.of_type(ev, "clothing_result")[0]["data"]["score"] == 60
        assert any("후속 판단을 건너뛰고" in e.get("detail", "") for e in ev if e["type"] == "thinking")
        assert "better_color" in d.button_actions(ev)  # 사용자가 직접 대안 색을 볼 수 있음
        assert ev[-1]["type"] == "DONE"

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: 체이닝된 도구(find_alternative_colors_for_item 등)가 예외를 던지면 try/except가 없어 "
        "SSE 스트림이 [DONE]·오류 안내 없이 끊긴다. 이미 보낸 clothing_result는 클라이언트에 남지만 "
        "종료 처리가 되지 않는다."))
    def test_chained_tool_failure_keeps_result_and_closes_stream(
            self, with_tone, fixed_clothing, monkeypatch, headers_a):
        with_tone()
        fixed_clothing(result(10))

        def boom(*_a, **_k):
            raise RuntimeError("alt tool crashed")
        monkeypatch.setattr(agent_router, "find_alternative_colors_for_item", boom)
        # TestClient는 스트림을 끝까지 버퍼링하므로, 실제 클라이언트가 받는 '부분 전송'을 보려고
        # StreamingResponse.body_iterator를 직접 소비한다.
        body, error = collect_stream({"image": d.solid_image_b64(d.SKY)}, headers_a["X-Session-Id"])
        ev = d.parse_sse(body)
        assert d.of_type(ev, "clothing_result"), "분석 결과는 이미 전송돼 있어야 한다"
        assert error is None and ev[-1]["type"] == "DONE"


def collect_stream(payload: dict, session_id: str) -> tuple[str, BaseException | None]:
    """/api/agent 핸들러를 직접 호출해 SSE 청크를 받은 데까지 모은다. (본문, 스트림 도중 예외)"""
    import asyncio

    from starlette.requests import Request

    async def _run():
        scope = {"type": "http", "method": "POST", "path": "/api/agent", "headers": [],
                 "client": ("testclient", 1), "query_string": b"", "app": None}
        resp = await agent_router.agent_chat(
            request=Request(scope), req=agent_router.AgentRequest(**payload), session_id=session_id)
        chunks, err = [], None
        try:
            async for ch in resp.body_iterator:
                chunks.append(ch if isinstance(ch, str) else ch.decode())
        except Exception as e:  # noqa: BLE001
            err = e
        return "".join(chunks), err
    return asyncio.run(_run())
