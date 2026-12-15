"""P1 — CIELAB Delta-E와 궁합 점수 (_extract_color_features, _score_fit, 대안 색).

이 테스트는 색 계산·점수 산정 로직의 일관성(같은 입력 → 같은 판단, 범위·경계·단조성)을 검증한다.
퍼스널 컬러 진단이 과학적으로 정확하다는 것을 입증하는 테스트가 아니다.
테스트 이미지는 모두 Pillow로 생성한다.
"""
import binascii
import itertools

import pytest
from PIL import UnidentifiedImageError

from services import ai_service as ai
from tests.fixtures import data as d


def features(img_b64: str, category: str = "상의") -> dict:
    return ai._extract_color_features(ai.resize_image_base64(img_b64), category)


def tone(**kw) -> dict:
    t = d.summer_tone()
    t.update({"value": "light", "chroma": "soft"})
    t.update(kw)
    return t


class TestDeltaE:
    def test_identical_color_is_zero(self):
        for hx in ("#000000", "#B9D3EA", "#D8A22E", "#FFFFFF"):
            rgb = ai._hex_to_rgb(hx)
            assert ai._delta_e(rgb, rgb) == pytest.approx(0.0, abs=1e-9)

    def test_black_white_is_about_100(self):
        assert ai._delta_e((0, 0, 0), (255, 255, 255)) == pytest.approx(100.0, abs=0.5)

    def test_symmetric(self):
        a, b = ai._hex_to_rgb(d.SKY), ai._hex_to_rgb(d.MUSTARD)
        assert ai._delta_e(a, b) == pytest.approx(ai._delta_e(b, a))

    def test_increases_as_color_moves_away(self):
        base = (128, 128, 128)
        dists = [ai._delta_e(base, (128 + k, 128, 128 - k)) for k in range(0, 128, 16)]
        assert dists == sorted(dists) and dists[-1] > dists[1] > 0

    @pytest.mark.parametrize("bad", ["#GGGGGG", "#12", "", "not-a-color"])
    def test_invalid_hex_raises_value_error(self, bad):
        with pytest.raises(ValueError):
            ai._hex_to_rgb(bad)

    def test_min_color_dist_skips_invalid_candidates(self):
        assert ai._min_color_dist(d.SKY, ["#GGGGGG", "#B9D3EA"]) == pytest.approx(0.0, abs=1e-9)
        assert ai._min_color_dist(d.SKY, []) is None
        assert ai._min_color_dist(d.SKY, ["#GGGGGG"]) is None


class TestPaletteParsing:
    def test_palette_hexes_filters_malformed_entries(self):
        items = [{"hex": "#b0c4de"}, {"hex": "red"}, "#123", "#E6E6FA", 42, {"name": "no hex"}]
        assert ai._palette_hexes(items) == ["#B0C4DE", "#E6E6FA"]
        assert ai._palette_hexes(None) == [] and ai._palette_hexes("x") == []


class TestScoreFit:
    SKY_F = {"dominantHex": d.SKY, "undertoneHint": "cool", "value": "light", "chroma": "soft"}
    MUSTARD_F = {"dominantHex": d.MUSTARD, "undertoneHint": "warm", "value": "light", "chroma": "clear"}

    def test_near_best_palette_scores_high(self):
        r = ai._score_fit(self.SKY_F, "상의", tone())
        assert r["score"] >= 75 and r["fit"] == "잘 어울림"
        assert "어울리는 색상과 유사" in r["reasonTags"]

    def test_near_worst_palette_scores_low(self):
        r = ai._score_fit(self.MUSTARD_F, "상의", tone())
        assert r["score"] < 50 and r["fit"] == "비추천"
        assert "피해야 할 색상과 유사" in r["reasonTags"]

    def test_worst_match_takes_precedence_over_best_match(self):
        t = tone(bestColors=[{"hex": d.MUSTARD}], worstColors=[{"hex": "#DAA520"}])
        r = ai._score_fit(self.MUSTARD_F, "상의", t)
        assert "피해야 할 색상과 유사" in r["reasonTags"]
        assert "어울리는 색상과 유사" not in r["reasonTags"]

    def test_empty_palette_does_not_crash_and_gives_no_palette_tags(self):
        r = ai._score_fit(self.SKY_F, "상의", tone(bestColors=[], worstColors=[]))
        assert not {"어울리는 색상과 유사", "피해야 할 색상과 유사"} & set(r["reasonTags"])
        assert r["altColors"] == []

    def test_malformed_palette_entries_are_ignored(self):
        t = tone(bestColors=["#GGGGGG", {"hex": "blue"}], worstColors=[None, 3])
        r = ai._score_fit(self.SKY_F, "상의", t)
        assert 0 <= r["score"] <= 100

    def test_no_user_tone_is_neutral(self):
        assert ai._score_fit(self.SKY_F, "상의", None) == {"score": 60, "fit": "애매함", "reasonTags": ["사용자 톤 정보 없음"]}

    def test_alt_colors_are_first_three_best_colors(self):
        r = ai._score_fit(self.SKY_F, "상의", tone())
        assert r["altColors"] == ["#EBBCC8", "#E6E6FA", "#B0C4DE"]

    def test_category_weight_pulls_score_toward_50(self):
        top = ai._score_fit(self.SKY_F, "상의", tone())["score"]
        acc = ai._score_fit(self.SKY_F, "악세서리", tone())["score"]
        unknown = ai._score_fit(self.SKY_F, "모자", tone())["score"]
        assert top > acc > 50
        assert unknown == ai._score_fit(self.SKY_F, "기타", tone())["score"]  # 미등록 카테고리 = 0.5

    def test_undertone_mismatch_penalty_is_larger_near_face(self):
        f = {**self.SKY_F, "dominantHex": "#4A7FC0"}  # 팔레트와 무관한 차가운 파랑
        warm = tone(undertone="웜톤", bestColors=[], worstColors=[])
        top = ai._score_fit(f, "상의", warm)
        pants = ai._score_fit(f, "하의", warm)
        assert "언더톤 불일치" in top["reasonTags"] and top["score"] < pants["score"]

    ALL = list(itertools.product(
        ["#000000", "#FFFFFF", "#808080", d.SKY, d.BEIGE, d.MUSTARD, "#DC143C", "#6B8E23"],
        ["warm", "cool", "neutral"], ["light", "mid", "deep"], ["clear", "soft"],
        ["상의", "하의", "악세서리"],
    ))

    def test_score_is_always_within_0_100_and_fit_matches_thresholds(self):
        tones = [tone(), {**d.autumn_tone(), "value": "deep", "chroma": "soft"}, tone(bestColors=[], worstColors=[])]
        for (hx, ut, val, chroma, cat), t in itertools.product(self.ALL, tones):
            r = ai._score_fit({"dominantHex": hx, "undertoneHint": ut, "value": val, "chroma": chroma}, cat, t)
            s = r["score"]
            assert isinstance(s, int) and 0 <= s <= 100
            assert r["fit"] == ("잘 어울림" if s >= 75 else "애매함" if s >= 50 else "비추천")

    def test_extremes_are_clamped(self):
        best = ai._score_fit(self.SKY_F, "상의", tone())
        worst = ai._score_fit(self.MUSTARD_F, "상의", tone(undertone="쿨톤"))
        assert 90 <= best["score"] <= 97  # 원점수 122 → 끝을 눌러 96 (100에 몰리지 않게)
        assert best["rawScore"] > 100
        assert 0 < worst["score"] < 20

    def test_soft_curve_keeps_middle_and_thresholds(self):
        assert [ai._to_score(x) for x in (20, 50, 75, 88)] == [20, 50, 75, 88]  # 가운데는 원점수 그대로
        assert ai._to_score(500) <= 97 and ai._to_score(-500) >= 6
        xs = [ai._to_score(x) for x in range(-100, 200, 5)]
        assert xs == sorted(xs)  # 원점수가 높으면 점수도 높거나 같다

    def test_same_input_same_output(self):
        assert ai._score_fit(self.SKY_F, "상의", tone()) == ai._score_fit(self.SKY_F, "상의", tone())


class TestExtractColorFeatures:
    @pytest.mark.parametrize("hx,name,ut", [(d.SKY, "스카이블루", "cool"), (d.MUSTARD, "머스타드", "warm"),
                                            ("#DC143C", "레드", "warm")])
    def test_solid_color_is_recovered(self, hx, name, ut):
        f = features(d.solid_image_b64(hx))
        assert ai._delta_e(ai._hex_to_rgb(f["dominantHex"]), ai._hex_to_rgb(hx)) < 2.3  # JND 이내
        assert f["dominantColor"] == name and f["undertoneHint"] == ut

    def test_jpeg_input_is_close_to_original(self):
        f = features(d.solid_image_b64(d.SKY, fmt="JPEG"))
        assert ai._delta_e(ai._hex_to_rgb(f["dominantHex"]), ai._hex_to_rgb(d.SKY)) < 5

    @pytest.mark.parametrize("level,name,value", [(128, "그레이", "mid"), (30, "블랙", "deep")])
    def test_grayscale_image_is_neutral(self, level, name, value):
        f = features(d.grayscale_image_b64(level))
        assert (f["dominantColor"], f["value"], f["undertoneHint"]) == (name, value, "neutral")

    @pytest.mark.parametrize("hx,name", [("#000000", "블랙"), ("#FFFFFF", "화이트")])
    def test_pure_black_and_white_garments(self, hx, name):
        assert features(d.solid_image_b64(hx))["dominantColor"] == name

    def test_majority_color_dominates(self):
        """secondaryColor는 '두 번째로 큰 KMeans 클러스터'라 같은 색의 중복 클러스터일 수 있어 단정하지 않는다."""
        img = d.stripes_image_b64("#DC143C", "#3C6EDC", ratio_a=0.7)
        f = features(img, "기타")
        dom = ai._hex_to_rgb(f["dominantHex"])
        assert ai._delta_e(dom, (220, 20, 60)) < ai._delta_e(dom, (60, 110, 220))

    def test_category_roi_crops_out_lower_part_for_tops(self):
        """상의 ROI는 세로 5~60%만 본다 → 하단 30%의 파랑은 결과에 영향이 없다."""
        f = features(d.stripes_image_b64("#DC143C", "#3C6EDC", ratio_a=0.7), "상의")
        assert f["dominantColor"] == "레드" and f["secondaryColor"] == "레드"

    def test_even_two_color_garment_is_averaged_into_a_third_color(self):
        """현재 동작 기록(설계 관찰): 비중이 비슷한 두 색은 가중 평균되어 이미지에 없는 색이 대표색이 된다."""
        f = features(d.stripes_image_b64("#DC143C", "#3C6EDC", ratio_a=0.5), "기타")
        dom = ai._hex_to_rgb(f["dominantHex"])
        assert ai._delta_e(dom, (220, 20, 60)) > 10 and ai._delta_e(dom, (60, 110, 220)) > 10

    def test_corrupt_bytes_fail_with_explicit_errors(self):
        with pytest.raises(UnidentifiedImageError):
            ai.resize_image_base64(d.CORRUPT_IMAGE_B64)
        with pytest.raises(ValueError, match="디코딩 실패"):
            ai._b64_to_bgr(d.CORRUPT_IMAGE_B64)
        with pytest.raises((binascii.Error, ValueError)):
            ai.resize_image_base64(d.NOT_BASE64)

    def test_data_url_header_is_accepted(self):
        f = features(d.solid_image_b64(d.SKY, data_url=True))
        assert f["dominantColor"] == "스카이블루"

    def test_rgba_png_is_flattened_on_white(self):
        import base64
        import io

        from PIL import Image
        im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        out = ai.resize_image_base64(base64.b64encode(buf.getvalue()).decode())
        assert features(out)["dominantColor"] == "화이트"

    @pytest.mark.parametrize("size", [(1, 1), (2, 2)])
    def test_tiny_images_raise_inside_extraction(self, size):
        """1x1·2x2 이미지는 ROI가 비어 KMeans/인덱싱에서 예외 → analyze_clothing의 대체 결과 경로로 감."""
        with pytest.raises(Exception):
            features(d.solid_image_b64(d.SKY, size=size))


class TestAnalyzeClothingPipeline:
    """OpenCV 추출 → (Fake) AI 색 검증 → 점수. 색 검증이 색을 보정하면 점수 근거도 바뀐다."""

    def test_end_to_end_scores_for_reference_colors(self, fake_gemini):
        scores = {hx: ai.analyze_clothing(d.solid_image_b64(hx), d.summer_tone())["score"]
                  for hx in (d.SKY, d.BEIGE, d.MUSTARD)}
        assert scores == {d.SKY: 96, d.BEIGE: 53, d.MUSTARD: 9}  # 끝부분은 눌러서 100·0에 몰리지 않음

    def test_ai_color_correction_overrides_cv_color(self, fake_gemini):
        from tests.fixtures.fake_gemini import VERIFY
        fake_gemini.set(VERIFY, {"color": "라벤더", "corrected": True})
        r = ai.analyze_clothing(d.solid_image_b64(d.MUSTARD), d.summer_tone())
        assert r["color"] == "라벤더" and r["colorHex"] == "#C8AAE6"
        assert r["score"] > 50

    def test_ai_color_outside_palette_is_ignored(self, fake_gemini):
        from tests.fixtures.fake_gemini import VERIFY
        fake_gemini.set(VERIFY, {"color": "형광연두", "corrected": True})
        r = ai.analyze_clothing(d.solid_image_b64(d.MUSTARD), d.summer_tone())
        assert r["color"] == "머스타드"

    def test_unknown_category_from_ai_becomes_etc(self, fake_gemini):
        from tests.fixtures.fake_gemini import CLASSIFY
        fake_gemini.set(CLASSIFY, {"category": "우주복", "label": "우주복"})
        assert ai.analyze_clothing(d.solid_image_b64(d.SKY), d.summer_tone())["category"] == "기타"

    def test_result_matches_public_schema(self, fake_gemini):
        from schemas import ClothingResponse
        ClothingResponse(**ai.analyze_clothing(d.solid_image_b64(d.SKY), d.summer_tone()))


class TestAlternativeColors:
    def test_returns_up_to_three_named_alternatives(self):
        r = {"colorHex": d.MUSTARD, "color": "머스타드", "altColors": []}
        alts = ai.find_alternative_colors_for_item(r, d.summer_tone())
        assert len(alts) == 3
        assert all(set(a) == {"hex", "name", "reason"} for a in alts)
        names = {c["name"] for c in d.summer_tone()["bestColors"]}
        assert all(a["name"] in names for a in alts)

    @pytest.mark.parametrize("r,t", [({"colorHex": ""}, d.summer_tone()), ({"colorHex": "red"}, d.summer_tone()),
                                     ({"colorHex": d.SKY}, None), ({"colorHex": d.SKY}, {"bestColors": []})])
    def test_missing_inputs_return_empty(self, r, t):
        assert ai.find_alternative_colors_for_item(r, t) == []

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: 자동 체이닝 경로는 analyze_clothing 결과의 altColors(=베스트 팔레트 '앞 3개')만 정렬한다. "
        "README·docstring은 '베스트 팔레트에서 Delta-E가 가까운 3개'라고 설명하지만, 팔레트 4번째 이후에 있는 "
        "더 가까운 색은 후보에서 빠진다. 버튼 경로(altColors 없음)는 전체 팔레트를 보므로 두 경로 결과가 다르다."))
    def test_auto_chain_considers_whole_best_palette(self):
        t = d.summer_tone()  # 앞 3개: 더스티로즈·라벤더·소프트블루 / 7번째: 더스티블루 #9CB4CC
        item = {"colorHex": "#9CB4CC", "color": "블루"}
        auto = ai.find_alternative_colors_for_item({**item, "altColors": ai._score_fit(
            {"dominantHex": "#9CB4CC", "undertoneHint": "cool", "value": "light", "chroma": "soft"}, "상의",
            {**t, "value": "light", "chroma": "soft"})["altColors"]}, t)
        button = ai.find_alternative_colors_for_item(item, t)
        assert button[0]["hex"] == "#9CB4CC"
        assert [a["hex"] for a in auto] == [a["hex"] for a in button]
