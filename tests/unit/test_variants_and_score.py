"""색상 옵션(여러 색) 분석 · 내 톤 vs 옷 색 비교 데이터 · 궁합 점수 v2(온도감·밝기·선명도)."""
import base64
import io

import pytest
from PIL import Image

from routers import agent as agent_router
from schemas import ClothingResponse
from services import ai_service as ai
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import CLASSIFY, VERIFY

IVORY, CREAM, SKY, NAVY = "#F3EFE6", "#F1DDB8", "#BFD6EE", "#1D2433"


def _four_shirts_b64() -> str:
    """2x2 격자에 네 가지 색 셔츠(사각형)가 놓인 상품 상세컷 흉내."""
    img = Image.new("RGB", (400, 400), (246, 244, 240))
    for (x, y), hx in zip([(0, 0), (200, 0), (0, 200), (200, 200)], [IVORY, CREAM, SKY, NAVY]):
        rgb = tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))
        img.paste(Image.new("RGB", (160, 160), rgb), (x + 20, y + 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


VARIANTS_REPLY = {
    "category": "상의", "label": "셔츠",
    "variants": [
        {"name": "아이보리", "hex": IVORY, "box": [50, 50, 450, 450]},
        {"name": "크림", "hex": CREAM, "box": [50, 550, 450, 950]},
        {"name": "스카이블루", "hex": SKY, "box": [550, 50, 950, 450]},
        {"name": "네이비", "hex": NAVY, "box": [550, 550, 950, 950]},
    ],
}


class TestVariants:
    def test_each_color_scored_and_best_is_main_result(self, fake_gemini):
        fake_gemini.set(CLASSIFY, VARIANTS_REPLY)
        r = ai.analyze_clothing(_four_shirts_b64(), d.summer_tone())
        names = [v["name"] for v in r["variants"]]
        assert sorted(names) == sorted(["아이보리", "크림", "스카이블루", "네이비"])
        scores = [v["score"] for v in r["variants"]]
        assert scores == sorted(scores, reverse=True)
        # 여름 쿨톤 → 스카이블루가 최고, 대표 결과도 스카이블루
        assert r["variants"][0]["name"] == "스카이블루"
        assert r["color"] == "스카이블루" and r["score"] == scores[0]
        assert r["variants"][0]["recommended"] is True
        assert "스카이블루" in r["variantSummary"]
        # 색 검증 AI 호출은 생략 (분류 단계가 이미 색을 읽음)
        assert fake_gemini.count(VERIFY) == 0
        ClothingResponse(**r)

    def test_box_crop_beats_wrong_ai_hex(self, fake_gemini):
        """AI가 헥스를 틀리게 줘도 박스에서 실제 픽셀 색을 읽는다."""
        reply = {**VARIANTS_REPLY, "variants": [dict(v, hex="#FF0000") for v in VARIANTS_REPLY["variants"]]}
        fake_gemini.set(CLASSIFY, reply)
        r = ai.analyze_clothing(_four_shirts_b64(), d.summer_tone())
        sky = next(v for v in r["variants"] if v["name"] == "스카이블루")
        assert ai._delta_e(ai._hex_to_rgb(sky["hex"]), ai._hex_to_rgb(SKY)) < 3  # JPEG 재인코딩 오차만

    def test_single_variant_falls_back_to_single_color_path(self, fake_gemini):
        fake_gemini.set(CLASSIFY, {"category": "상의", "label": "니트", "variants": [VARIANTS_REPLY["variants"][0]]})
        r = ai.analyze_clothing(d.solid_image_b64(d.SKY), d.summer_tone())
        assert r.get("variants") in (None, [])
        assert fake_gemini.count(VERIFY) == 1

    def test_invalid_variants_dropped(self):
        out = ai._sanitize_variants([{"name": "", "hex": "#FFFFFF"}, {"name": "x", "hex": "red"}, "bad",
                                     {"name": "a", "hex": "#abcdef", "box": [1, 2]}])
        assert out == [{"name": "a", "hex": "#ABCDEF", "box": None}]

    def test_agent_emits_variant_thinking(self, agent, with_tone, fake_gemini):
        with_tone()
        fake_gemini.set(CLASSIFY, VARIANTS_REPLY)
        _, events = agent({"message": "", "image": _four_shirts_b64(), "imageIntent": "clothing"})
        assert any("색상 옵션 4가지" in e["label"] for e in d.of_type(events, "thinking"))
        res = d.of_type(events, "clothing_result")[0]["data"]
        assert res["userSeason"] == "여름 쿨톤" and len(res["variants"]) == 4


class TestToneCompare:
    def test_rows_and_nearest_colors(self):
        feats = ai._features_from_rgb((185, 211, 234))
        tc = ai._tone_compare(feats, d.summer_tone())
        assert [r["key"] for r in tc["rows"]] == ["undertone", "value", "chroma"]
        assert all(r["match"] == "good" for r in tc["rows"])
        assert tc["nearestBest"]["name"] and tc["nearestWorst"] is None
        assert tc["suggestion"] is None  # 이미 맞는 색은 바꿀 방향을 제안하지 않는다

    def test_rows_carry_scale_positions_and_points(self):
        tc = ai._tone_compare(ai._features_from_rgb((216, 162, 46), "머스타드"), d.summer_tone())
        for r in tc["rows"]:
            assert 0 <= r["pos"] <= 100 and 0 <= r["range"][0] < r["range"][1] <= 100
            assert r["hint"] and r["left"] and r["right"]
            # 판정과 점수 부호가 어긋나지 않는다
            assert (r["match"] == "bad") == (r["points"] < 0) or r["points"] == 0
        temp = tc["rows"][0]
        assert temp["match"] == "bad" and temp["pos"] > temp["range"][1]  # 따뜻한 색인데 내 범위는 차가운 쪽
        assert tc["nearestWorst"]["name"] == "골든로드" and tc["palettePoints"] < 0

    def test_warm_mismatch_suggests_palette_color(self):
        tc = ai._tone_compare(ai._features_from_rgb((241, 230, 204), "크림"), d.summer_tone())
        assert tc["rows"][0]["match"] == "bad"
        assert tc["suggestion"]["kind"] == "palette"

    def test_lightness_gap_suggests_tuned_version_that_scores_higher(self):
        tone = d.summer_tone()
        navy = ai._features_from_rgb((43, 53, 80), "네이비")
        tc = ai._tone_compare(navy, tone)
        sug = tc["suggestion"]
        assert sug["kind"] == "tuned" and "밝게" in sug["text"]
        before = ai._score_fit(navy, "상의", tone)["score"]
        after = ai._score_fit({"dominantHex": sug["hex"]}, "상의", tone)["score"]
        assert after == sug["score"] and after >= before + 8

    def test_bottoms_note_reduced_influence(self):
        tc = ai._tone_compare(ai._features_from_rgb((43, 53, 80)), d.summer_tone(), "하의")
        assert tc["weight"] == 0.7 and "70%" in tc["weightNote"]


class TestScoreV2:
    """여름 쿨톤(라이트·소프트) 기준 — 퍼스널 컬러 상식과 같은 방향으로 판단하는지."""

    @pytest.mark.parametrize("good,bad", [
        ("#BCD4EC", "#F1E6CC"),  # 스카이블루 > 크림 (같은 밝기, 온도만 반대)
        ("#D9D2F0", "#C19A6B"),  # 라벤더 > 카멜
        ("#8A8A8A", "#111111"),  # 그레이 > 블랙 (여름은 깊은 색이 무거움)
        ("#E8A0B4", "#F0388C"),  # 부드러운 핑크 > 비비드 핑크
    ])
    def test_summer_prefers_cool_light_soft(self, good, bad):
        t = d.summer_tone()
        assert ai._score_fit({"dominantHex": good}, "상의", t)["score"] > ai._score_fit({"dominantHex": bad}, "상의", t)["score"]

    def test_cream_is_not_recommended_for_summer_cool(self):
        r = ai._score_fit({"dominantHex": "#F1E6CC"}, "상의", d.summer_tone())
        assert r["fit"] != "잘 어울림" and "언더톤 불일치" in r["reasonTags"]

    def test_autumn_flips_the_judgement(self):
        a = d.autumn_tone()
        camel = ai._score_fit({"dominantHex": "#C19A6B"}, "상의", a)["score"]
        lavender = ai._score_fit({"dominantHex": "#D9D2F0"}, "상의", a)["score"]
        assert camel >= 75 > 50 > lavender

    def test_brightness_from_tone_analysis_beats_season_default(self):
        """톤 분석이 '딥'이라고 판정했으면 여름이라도 깊은 색 감점이 줄어든다."""
        light = d.summer_tone()
        deep = {**d.summer_tone(), "brightness": "딥"}
        navy = {"dominantHex": "#2B3550"}
        assert ai._score_fit(navy, "상의", deep)["score"] > ai._score_fit(navy, "상의", light)["score"]

    def test_winter_accepts_pure_black_and_white(self):
        w = {"season": "겨울 쿨톤", "undertone": "쿨톤", "bestColors": [], "worstColors": []}
        for hx in ("#0A0A0A", "#FAFAFA"):
            tc = ai._tone_compare({"dominantHex": hx}, w)
            assert tc["rows"][1]["match"] == "good" and tc["rows"][2]["match"] == "good"

    def test_ciede2000_reference_pairs(self):
        """Sharma(2005) CIEDE2000 검증 데이터."""
        assert ai._delta_e2000((50, 2.6772, -79.7751), (50, 0, -82.7485)) == pytest.approx(2.0425, abs=1e-4)
        assert ai._delta_e2000((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387)) == pytest.approx(1.2644, abs=1e-4)
        assert ai._delta_e2000((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619)) == pytest.approx(2.0373, abs=1e-4)

    def test_lab_roundtrip(self):
        for rgb in [(185, 211, 234), (216, 162, 46), (20, 20, 20), (250, 250, 250)]:
            back = ai._lab_to_rgb(ai._rgb_to_lab(rgb))
            assert max(abs(x - y) for x, y in zip(rgb, back)) <= 1

    def test_josa(self):
        assert ai._josa("크림", "이", "가") == "이"
        assert ai._josa("네이비", "이", "가") == "가"
