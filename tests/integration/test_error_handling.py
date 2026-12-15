"""P1 — 오류 처리와 Fallback.

검증 기준
- 가능한 경우 사용자 명시 의도(메뉴)·규칙으로 Fallback
- 오류 유형(사용량 한도 / 그 밖의 오류)에 맞는 안내
- 이미 만든 분석 결과가 후속 단계 오류로 사라지지 않음
- 재시도 루프 없음 (각 Gemini 단계 최대 1회)
- 실패를 성공처럼 보이게 하지 않음
"""
import pytest
from google.genai import errors as genai_errors

from routers import agent as agent_router
from routers import tone as tone_router
from tests.conftest import SESSION_A
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import (
    CHAT, CLASSIFY, DECIDE, FACE, FEEDBACK, REFLECT, TONE_STEP1, TONE_STEP2, VERIFY, FunctionCall, RawResponse,
    step2_winner,
)

pytestmark = pytest.mark.e2e


def quota(msg="Quota exceeded. Please retry in 20s."):
    return genai_errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": msg}})


SERVER_500 = genai_errors.ServerError(500, {"error": {"code": 500, "status": "INTERNAL", "message": "Internal error"}})


class TestDecideFailureFallback:
    @pytest.mark.parametrize("exc,reason", [
        (quota(), "AI 사용량이 몰려"),
        (TimeoutError("deadline exceeded"), "AI 판단이 지연돼"),
        (SERVER_500, "AI 판단이 지연돼"),
        (ValueError("function calling: malformed args"), "AI 판단이 지연돼"),
    ])
    def test_with_tone_and_clothing_menu_runs_clothing_analysis(self, agent, fake_gemini, with_tone, exc, reason):
        with_tone()
        fake_gemini.set(DECIDE, exc)
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "imageIntent": "clothing"})
        decide = [e for e in ev if e.get("step") == "decide"][0]
        assert reason in decide["detail"] and decide["confidence"] == "낮음"
        assert decide["label"] == "판단 완료 → 옷 궁합 분석"
        assert d.of_type(ev, "clothing_result")
        assert fake_gemini.count(DECIDE) == 1
        assert ev[-1]["type"] == "DONE"

    def test_without_tone_falls_back_to_tone_analysis(self, agent, fake_gemini):
        """현재 동작 기록: 톤이 없으면 메뉴와 무관하게 톤 분석으로 대체한다(옷 메뉴여도)."""
        fake_gemini.set(DECIDE, TimeoutError())
        _, ev = agent({"image": d.face_like_image_b64(), "imageIntent": "clothing"})
        assert fake_gemini.count(FACE) == 1
        assert d.of_type(ev, "tone_result")

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: 의도 판단 실패 시 Fallback이 imageIntent='tone'을 무시한다. 톤이 이미 있는 사용자가 "
        "'톤 다시 분석' 메뉴로 셀카를 올렸는데 판단 단계가 실패하면 셀카로 옷 궁합 분석을 돌린다. "
        "(routers/agent.py의 fallback 식이 has_tone이면 항상 analyze_clothing). "
        "안내 문구는 '사용자가 고른 메뉴 기준으로 진행합니다'라서 사용자에게 사실과 다른 설명이 된다."))
    def test_with_tone_and_tone_menu_runs_tone_analysis(self, agent, fake_gemini, with_tone):
        with_tone()
        fake_gemini.set(DECIDE, quota())
        _, ev = agent({"image": d.face_like_image_b64(), "imageIntent": "tone"})
        assert d.of_type(ev, "tone_result")
        assert fake_gemini.count(CLASSIFY) == 0

    def test_undecodable_image_reports_error_without_success_card(self, agent, fake_gemini, with_tone):
        with_tone()
        _, ev = agent({"image": d.CORRUPT_IMAGE_B64, "imageIntent": "clothing"})
        assert fake_gemini.count() == 0  # 디코딩 단계에서 막혀 AI 호출 없음
        assert not d.of_type(ev, "clothing_result")
        assert "옷 분석 중 오류가 났어요" in d.texts(ev)
        assert d.button_actions(ev) == ["clothing"]
        assert ev[-1]["type"] == "DONE"


class TestToneFailures:
    @pytest.fixture(autouse=True)
    def _tone_intent(self, fake_gemini):
        fake_gemini.set(DECIDE, FunctionCall("analyze_tone", {"reasoning": "셀카", "confidence": "높음"}))

    def test_quota_error_shows_wait_time_and_saves_nothing(self, agent, fake_gemini):
        fake_gemini.set(TONE_STEP1, quota("Please retry in 3m10s."))
        _, ev = agent({"image": d.face_like_image_b64()})
        assert "약 4분 뒤에 다시 시도" in d.texts(ev)
        assert tone_router.get_user_tone(SESSION_A) is None
        assert fake_gemini.count(TONE_STEP1) == 1 and fake_gemini.count(TONE_STEP2) == 0

    def test_daily_quota_message(self, agent, fake_gemini):
        fake_gemini.set(FACE, quota("GenerateRequestsPerDayPerProjectPerModel exceeded. Please retry in 5h3m2s."))
        _, ev = agent({"image": d.face_like_image_b64()})
        assert "오늘 쓸 수 있는 무료 AI 사용량을 모두 썼어요. 약 304분 뒤" in d.texts(ev)

    def test_server_error_shows_generic_message(self, agent, fake_gemini):
        fake_gemini.set(TONE_STEP2, SERVER_500)
        _, ev = agent({"image": d.face_like_image_b64()})
        assert "톤 분석 중 오류가 났어요" in d.texts(ev)
        assert d.button_actions(ev) == ["upload_tone", "select_tone"]

    def test_no_face_result_is_shown_and_not_saved(self, agent, fake_gemini):
        fake_gemini.set(FACE, {"error": True, "message": "얼굴 사진을 업로드해주세요."})
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        assert "얼굴 사진을 업로드해주세요." in d.texts(ev)
        assert not d.of_type(ev, "tone_result")
        assert tone_router.get_user_tone(SESSION_A) is None

    def test_invalid_json_from_step1(self, agent, fake_gemini):
        fake_gemini.set(TONE_STEP1, RawResponse(text="{not json"))
        _, ev = agent({"image": d.face_like_image_b64()})
        assert "1단계 분석에 실패했습니다" in d.texts(ev)
        assert tone_router.get_user_tone(SESSION_A) is None

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: 시즌이 '불확실'(season=None)인 결과가 오면 안내 문구가 'None으로 분석됐어요'로 출력된다 "
        "(routers/agent.py _run_tone)."))
    def test_uncertain_season_message_is_human_readable(self, agent, fake_gemini):
        fake_gemini.set(TONE_STEP2, step2_winner(8, 8))
        _, ev = agent({"image": d.face_like_image_b64()})
        assert "None" not in d.texts(ev)


class TestUncertainToneThenClothing:
    """불확실 결과(season=None)도 세션에 '톤 있음'으로 저장된다. 이후 옷 분석 경로를 확인."""

    UNCERTAIN = {"season": None, "undertone": "불확실", "brightness": "불확실", "saturation": "불확실",
                 "confidence": "낮음", "bestColors": [], "worstColors": []}

    def test_agent_clothing_with_uncertain_tone(self, agent, fake_gemini, with_tone):
        with_tone(SESSION_A, dict(self.UNCERTAIN))
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "imageIntent": "clothing"})
        assert "옷이 또렷하게 보이는 사진으로" not in d.texts(ev)

    def test_closet_endpoint_with_uncertain_tone(self, client, headers_a, with_tone):
        with_tone(SESSION_A, dict(self.UNCERTAIN))
        res = client.post("/api/closet/analyze", json={"image": d.solid_image_b64(d.SKY)}, headers=headers_a)
        assert res.status_code != 500


class TestClothingFailures:
    def test_all_gemini_subcalls_failing_yields_degraded_result(self, agent, fake_gemini, with_tone):
        """현재 동작 기록: 옷 분석 내부의 Gemini 실패는 모두 삼켜져 '기타 아이템 + 설명 실패' 카드가 나간다.
        사용량 한도(429)여도 '잠시 후 다시' 안내는 나오지 않는다. (보고서: 설계 문제)"""
        with_tone()
        for k in (CLASSIFY, VERIFY, FEEDBACK):
            fake_gemini.set(k, quota())
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "imageIntent": "clothing"})
        r = d.of_type(ev, "clothing_result")[0]["data"]
        assert (r["category"], r["label"]) == ("기타", "기타 아이템")
        assert r["headline"] == "분석은 완료했지만 설명 생성에 실패했어요."
        # 색·점수는 OpenCV + 규칙이라 AI 없이도 계산되지만, 카테고리를 몰라 '기타'(가중치 0.5)로 낮아짐: 100 → 82
        assert r["score"] == 82
        assert "1분쯤 뒤" not in d.texts(ev)
        assert all(fake_gemini.count(k) == 1 for k in (CLASSIFY, VERIFY, FEEDBACK))  # 재시도 없음

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: 색 추출이 실패하면(예: 1x1 이미지) error 없이 '알 수 없음/50점' 대체 결과가 정상 카드로 나가고, "
        "50점이라 LLM Reflection까지 호출된다 — 실패를 성공처럼 보여주고 AI 호출도 낭비."))
    def test_extraction_failure_is_not_presented_as_result(self, agent, fake_gemini, with_tone):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.SKY, size=(1, 1)), "imageIntent": "clothing"})
        assert not any(e["data"].get("color") == "알 수 없음" for e in d.of_type(ev, "clothing_result"))
        assert fake_gemini.count(REFLECT) == 0


class TestReflectionFailure:
    def test_gemini_failure_in_reflection_keeps_result(self, agent, fake_gemini, with_tone):
        """agent_reflect가 예외를 삼키고 '체이닝 없음'으로 처리 — 분석 결과는 유지된다.
        현재 동작 기록: 원본 오류 문자열 일부가 thinking 카드에 그대로 노출된다 (보고서 참조)."""
        with_tone()
        fake_gemini.set(REFLECT, SERVER_500)
        _, ev = agent({"image": d.solid_image_b64(d.BEIGE)})
        assert d.of_type(ev, "clothing_result")[0]["data"]["score"] == 53
        last_decide = [e for e in ev if e.get("step") == "decide"][-1]
        assert last_decide["detail"].startswith("reflect 실패: 500 INTERNAL")
        assert d.button_actions(ev) == ["clothing", "better_color", "save_to_closet"]
        assert fake_gemini.count(REFLECT) == 1 and ev[-1]["type"] == "DONE"


class TestChatFailures:
    @pytest.fixture(autouse=True)
    def _tone(self, with_tone):
        with_tone()

    def test_quota_before_first_chunk(self, agent, fake_gemini):
        fake_gemini.set(CHAT, quota("Please retry in 2m0s."))
        _, ev = agent({"message": "내 톤?"})
        assert d.types_of(ev) == ["thinking", "text", "DONE"]
        assert "약 2분 뒤" in d.texts(ev)

    def test_failure_mid_stream_keeps_partial_answer(self, agent, fake_gemini):
        fake_gemini.set(CHAT, ["여름 쿨톤이", SERVER_500])
        _, ev = agent({"message": "내 톤?"})
        assert d.types_of(ev) == ["thinking", "text_chunk", "text_chunk", "DONE"]
        assert ev[1]["content"] == "여름 쿨톤이" and "답변이 중간에 끊겼어요" in ev[2]["content"]

    def test_other_error_before_first_chunk(self, agent, fake_gemini):
        fake_gemini.set(CHAT, TimeoutError())
        _, ev = agent({"message": "내 톤?"})
        assert "답변을 만드는 중 오류가 발생했어요" in d.texts(ev)


class TestBusyMessage:
    @pytest.mark.parametrize("text,expected", [
        ("429 RESOURCE_EXHAUSTED retry in 20s", agent_router._BUSY_MSG),
        ("429 RESOURCE_EXHAUSTED retry in 2m5s", "약 3분 뒤"),
        ("429 RESOURCE_EXHAUSTED retry in 1h0m0s", "약 60분 뒤"),
        ("429 RESOURCE_EXHAUSTED retry in 1h0m0.5s", "약 61분 뒤"),
        ("429 PerDay quota exceeded", "오늘 쓸 수 있는 무료 AI 사용량을 모두 썼어요. 잠시 뒤에"),
        ("429 without hint", agent_router._BUSY_MSG),
    ])
    def test_wait_time_parsing(self, text, expected):
        assert expected in agent_router._busy_msg(Exception(text))

    @pytest.mark.parametrize("text,is_quota", [
        ("429 Too Many Requests", True), ("RESOURCE_EXHAUSTED", True), ("500 INTERNAL", False), ("timeout", False)])
    def test_quota_detection(self, text, is_quota):
        assert agent_router._is_quota_error(Exception(text)) is is_quota

    @pytest.mark.xfail(strict=True, reason=(
        "BUG(조건부): 대기 시간이 초 단위로만 오면(예: 'retry in 3600s') 초 값을 버리고 '1분'으로 계산한다. "
        "하루 한도처럼 대기가 긴 경우 '약 1분 뒤'로 잘못 안내된다. Gemini 메시지 형식에 따라 발생."))
    def test_seconds_only_long_wait(self):
        assert "약 60분 뒤" in agent_router._busy_msg(Exception("429 PerDay ... Please retry in 3600s."))


class TestSessionDataProblems:
    def test_corrupted_tone_file_is_treated_as_no_tone(self, agent, fake_gemini, session_store):
        p = session_store / SESSION_A
        p.mkdir()
        (p / "tone.json").write_text("{broken json", encoding="utf-8")
        _, ev = agent({"message": "내 옷 어때?"})
        assert d.button_actions(ev) == ["upload_tone", "select_tone", "demo_seed"]
        assert fake_gemini.count() == 0

    def test_tone_deleted_between_requests(self, agent, client, headers_a, with_tone, fake_gemini):
        with_tone()
        assert client.delete("/api/demo/seed", headers=headers_a).json() == {"ok": True}
        _, ev = agent({"image": d.solid_image_b64(d.SKY), "imageIntent": "clothing"})
        assert "먼저 퍼스널 톤이 필요해요" in d.texts(ev)
        assert fake_gemini.count(CLASSIFY) == 0


def test_server_rate_limit_returns_429(client, headers_a, fake_gemini):
    """slowapi IP 제한(/api/agent 15회/분) — 16번째 요청은 429. 텍스트 전용(톤 없음) 경로라 AI 호출 없음."""
    from limiter import limiter
    limiter.enabled = True
    limiter.reset()
    codes = [client.post("/api/agent", json={"message": "hi"}, headers=headers_a).status_code for _ in range(16)]
    assert codes[:15] == [200] * 15 and codes[15] == 429
    assert fake_gemini.count() == 0
