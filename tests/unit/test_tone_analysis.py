"""P1 — 2단계 드레이핑(analyze_tone)과 불확실성 처리.

Gemini의 판정은 Fake 각본이다. 검증 대상은 '판정이 이렇게 오면 코드가 어떤 분기·스키마로 처리하는가'이며
실제 퍼스널 컬러 진단의 정확도가 아니다.
"""
import pytest

from schemas import ToneResponse
from services import ai_service as ai
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import FACE, TONE_STEP1, TONE_STEP2, RawResponse, default_step1, step2_winner

IMG = d.face_like_image_b64()


def step1(**kw):
    def _fn(req):
        body = default_step1(req)
        body.update(kw)
        return body
    return _fn


class TestFaceGuard:
    def test_no_face_returns_error_and_stops(self, fake_gemini):
        fake_gemini.set(FACE, {"error": True, "message": "얼굴 사진을 업로드해주세요."})
        out = ai.analyze_tone(IMG)
        assert out == {"error": True, "message": "얼굴 사진을 업로드해주세요."}
        assert fake_gemini.kinds() == [FACE]

    def test_unparseable_face_check_does_not_block_analysis(self, fake_gemini):
        """현재 동작 기록: 얼굴 검사 응답이 JSON이 아니면 '얼굴 있음'으로 간주하고 진행한다."""
        fake_gemini.set(FACE, RawResponse(text="음... 잘 모르겠어요"))
        out = ai.analyze_tone(IMG)
        assert out["season"] == "여름 쿨톤"
        assert fake_gemini.count(TONE_STEP1) == 1


class TestUndertoneBranch:
    @pytest.mark.parametrize("undertone,candidates,excluded", [
        ("웜톤", ("봄 웜톤", "가을 웜톤"), ("여름 쿨톤", "겨울 쿨톤")),
        ("쿨톤", ("여름 쿨톤", "겨울 쿨톤"), ("봄 웜톤", "가을 웜톤")),
    ])
    def test_step1_result_selects_step2_drapes(self, fake_gemini, undertone, candidates, excluded):
        fake_gemini.set(TONE_STEP1, step1(undertone=undertone))
        out = ai.analyze_tone(IMG)
        s2 = fake_gemini.last(TONE_STEP2)
        assert f"입력: 원본 얼굴 + {candidates[0]} 드레이프 4장 + {candidates[1]} 드레이프 4장" in s2.text
        assert s2.n_images == 1 + 8
        assert out["season"] == candidates[0]
        assert set(out["excludedSeasons"]) == set(excluded)
        assert set(out["drapeImages"]) == {"봄 웜톤", "여름 쿨톤", "가을 웜톤", "겨울 쿨톤"}

    def test_step1_sends_original_plus_six_drapes(self, fake_gemini):
        ai.analyze_tone(IMG)
        s1 = fake_gemini.last(TONE_STEP1)
        assert s1.n_images == 1 + 6
        assert s1.text.count("[웜 계열 드레이프") == 3 and s1.text.count("[쿨 계열 드레이프") == 3

    @pytest.mark.parametrize("undertone", ["불확실", "판별불가", None, "중성"])
    def test_uncertain_undertone_stops_before_step2(self, fake_gemini, undertone):
        fake_gemini.set(TONE_STEP1, step1(undertone=undertone, confidence="낮음", warmScore=6, coolScore=6))
        out = ai.analyze_tone(IMG)
        assert fake_gemini.count(TONE_STEP2) == 0
        assert out["error"] is False and out["season"] is None
        assert out["undertone"] == undertone
        assert (out["brightness"], out["saturation"]) == ("불확실", "불확실")
        assert out["bestColors"] == [] and out["worstColors"] == []
        assert out["undertoneTest"] == {"warmScore": 6, "coolScore": 6, "reason": "쿨 드레이프에서 피부가 맑아 보임"}


class TestSeasonUncertainty:
    @pytest.mark.parametrize("a,b,uncertain", [(8, 8, True), (8, 7, True), (7, 8, True), (8, 6, False), (9, 5, False)])
    def test_score_gap_of_one_or_less_is_uncertain(self, fake_gemini, a, b, uncertain):
        fake_gemini.set(TONE_STEP2, step2_winner(a, b))
        out = ai.analyze_tone(IMG)
        if uncertain:
            assert out["season"] is None
            assert (out["brightness"], out["saturation"], out["confidence"]) == ("불확실", "불확실", "낮음")
        else:
            assert out["season"] in ("여름 쿨톤", "겨울 쿨톤")
            assert out["confidence"] == "높음"

    def test_uncertain_season_keeps_ai_palette_but_no_fallback(self, fake_gemini):
        """불확실이면 AI가 준 팔레트는 정규화해 그대로 두고, 시즌 폴백 팔레트는 쓰지 않는다."""
        fake_gemini.set(TONE_STEP2, step2_winner(8, 8, palette={"best": [], "worst": []}))
        out = ai.analyze_tone(IMG)
        assert out["season"] is None and out["bestColors"] == [] and out["worstColors"] == []

    def test_missing_scores_are_treated_as_uncertain(self, fake_gemini):
        fake_gemini.set(TONE_STEP2, step2_winner(scores={}))
        out = ai.analyze_tone(IMG)
        assert out["season"] is None and out["confidence"] == "낮음"

    def test_quality_scores_are_passed_through_without_code_level_downgrade(self, fake_gemini):
        """README는 '6축 품질 평가 → 신뢰도 강등'이라고 쓰지만, 코드는 품질 점수로 신뢰도를 낮추지 않는다.
        강등 여부는 전적으로 프롬프트(LLM)에 맡겨져 있다. (현재 동작 기록 — 보고서의 README 차이 항목)"""
        poor = {k: {"score": 1, "reason": "매우 나쁨"} for k in
                ("lighting", "obscuration", "makeup", "resolution", "skinSample", "background")}
        fake_gemini.set(TONE_STEP1, step1(qualityScores=poor))
        out = ai.analyze_tone(IMG)
        assert out["qualityScores"] == poor
        assert out["confidence"] == "높음"

    def test_step2_season_outside_candidates_is_not_validated(self, fake_gemini):
        """현재 동작 기록: 1단계가 쿨톤인데 2단계가 '봄 웜톤'이라고 답해도 그대로 채택된다."""
        fake_gemini.set(TONE_STEP2, step2_winner(8, 5, season="봄 웜톤"))
        out = ai.analyze_tone(IMG)
        assert out["undertone"] == "쿨톤" and out["season"] == "봄 웜톤"


class TestPalette:
    def test_personalized_palette_is_normalized_and_capped(self, fake_gemini):
        best = [{"hex": f"#b0c4d{i}", "name": f" 색{i} ", "reason": "r"} for i in range(10)]
        worst = [{"hex": "#ff4500", "name": "오렌지"}] * 6
        fake_gemini.set(TONE_STEP2, step2_winner(palette={"best": best, "worst": worst}))
        out = ai.analyze_tone(IMG)
        assert len(out["bestColors"]) == 8 and len(out["worstColors"]) == 4
        assert out["bestColors"][0] == {"hex": "#B0C4D0", "name": "색0", "reason": "r"}

    @pytest.mark.parametrize("palette", [
        {"best": "not a list", "worst": None},
        {"best": [{"hex": "blue"}, {"hex": "#12"}, "x"], "worst": [{}]},
        None,
    ])
    def test_malformed_palette_falls_back_to_season_palette(self, fake_gemini, palette):
        fake_gemini.set(TONE_STEP2, step2_winner(personalizedPalette=palette))
        out = ai.analyze_tone(IMG)
        assert out["bestColors"] == [{**c, "reason": ""} for c in ai._FALLBACK_PALETTE["여름 쿨톤"]["best"]]
        assert out["worstColors"] == [{**c, "reason": ""} for c in ai._FALLBACK_PALETTE["여름 쿨톤"]["worst"]]

    def test_only_missing_half_falls_back(self, fake_gemini):
        good_best = [{"hex": "#B0C4DE", "name": "소프트블루", "reason": "r"}]
        fake_gemini.set(TONE_STEP2, step2_winner(palette={"best": good_best, "worst": []}))
        out = ai.analyze_tone(IMG)
        assert out["bestColors"] == good_best
        assert out["worstColors"][0]["name"] == "오렌지레드"


class TestParseFailures:
    def test_step1_unparseable(self, fake_gemini):
        fake_gemini.set(TONE_STEP1, RawResponse(text="```json\n{broken"))
        assert ai.analyze_tone(IMG) == {"error": True, "message": "1단계 분석에 실패했습니다. 다시 시도해주세요."}
        assert fake_gemini.count(TONE_STEP2) == 0

    def test_step2_unparseable(self, fake_gemini):
        fake_gemini.set(TONE_STEP2, RawResponse(text=""))
        assert ai.analyze_tone(IMG) == {"error": True, "message": "2단계 분석에 실패했습니다. 다시 시도해주세요."}

    def test_markdown_fenced_json_is_parsed(self):
        assert ai._parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
        assert ai._parse_json_response("no json") is None

    def test_gemini_exception_propagates_to_caller(self, fake_gemini):
        fake_gemini.set(TONE_STEP1, TimeoutError("deadline"))
        with pytest.raises(TimeoutError):
            ai.analyze_tone(IMG)


def test_successful_result_matches_tone_response_schema(fake_gemini):
    out = ai.analyze_tone(IMG)
    ToneResponse(**out)
    assert out["undertoneTest"] == {"warmScore": 4, "coolScore": 8, "reason": "쿨 드레이프에서 피부가 맑아 보임"}
    assert fake_gemini.kinds() == [FACE, TONE_STEP1, TONE_STEP2]
