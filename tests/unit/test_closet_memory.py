"""P0 — 옷장 메모리 (가진 옷).

- find_closet_match_for_item: 중복 구매 확인은 '가진 옷(owned)'하고만 (예전 클라이언트의 wish·passed는 제외)
- _closet_context: LLM에 전달하는 가진 옷 요약

메모리는 서버가 아니라 클라이언트(localStorage)가 보관하고 요청마다 closetMemory로 보낸다.
따라서 "다른 세션의 결정이 섞이지 않는가"는 서버에 결정이 남지 않는지로 검증한다.
"""

import pytest
from pydantic import ValidationError

from routers.agent import AgentRequest, ClosetItem, _closet_context
from services import ai_service
from services.ai_service import find_closet_match_for_item
from tests.fixtures import data as d

SKY_RESULT = {"category": "상의", "label": "티셔츠", "color": "스카이블루", "colorHex": "#B9D3EA", "score": 95}


class TestClosetMatch:
    def test_only_owned_items_count_as_duplicates(self):
        closet = [d.WISH_SKY_TEE, d.PASSED_SKY_KNIT, d.OWNED_SKY_SHIRT]
        out = find_closet_match_for_item(SKY_RESULT, closet)
        assert [m["label"] for m in out] == ["스카이블루 옥스퍼드 셔츠"]

    @pytest.mark.parametrize("item", [d.WISH_SKY_TEE, d.PASSED_SKY_KNIT])
    def test_wish_and_passed_are_excluded(self, item):
        assert find_closet_match_for_item(SKY_RESULT, [item]) == []

    def test_legacy_item_without_status_is_treated_as_owned(self):
        legacy = {k: v for k, v in d.OWNED_SKY_SHIRT.items() if k != "status"}
        assert len(find_closet_match_for_item(SKY_RESULT, [legacy])) == 1

    def test_different_category_is_not_a_duplicate(self):
        pants = {**d.OWNED_SKY_SHIRT, "category": "하의"}
        assert find_closet_match_for_item(SKY_RESULT, [pants]) == []

    def test_dissimilar_color_is_not_a_duplicate(self):
        assert find_closet_match_for_item(SKY_RESULT, [d.OWNED_LAVENDER]) == []

    def test_results_sorted_by_score_and_capped_at_three(self):
        closet = [{**d.OWNED_SKY_SHIRT, "label": f"셔츠{i}", "score": s} for i, s in enumerate([70, 95, 80, 60, 90])]
        out = find_closet_match_for_item(SKY_RESULT, closet)
        assert [m["score"] for m in out] == [95, 90, 80]

    @pytest.mark.parametrize("closet", [[], None])
    def test_empty_closet(self, closet):
        assert find_closet_match_for_item(SKY_RESULT, closet) == []

    def test_works_with_pydantic_closet_items(self):
        items = [ClosetItem(**d.OWNED_SKY_SHIRT), ClosetItem(**d.WISH_SKY_TEE)]
        assert len(find_closet_match_for_item(SKY_RESULT, items)) == 1

    def test_returns_summary_fields_only(self):
        out = find_closet_match_for_item(SKY_RESULT, [d.OWNED_SKY_SHIRT])[0]
        assert set(out) == {"label", "color", "category", "fit", "score"}

    @pytest.mark.parametrize("bad_hex", ["", "red", "#12345", "#GGGGGG", None])
    def test_malformed_closet_hex_falls_back_to_color_name(self, bad_hex):
        item = {**d.OWNED_SKY_SHIRT, "colorHex": bad_hex}
        assert len(find_closet_match_for_item(SKY_RESULT, [item])) == 1  # 이름 '스카이블루'로 매칭
        item_other_name = {**item, "color": "버건디"}
        assert find_closet_match_for_item(SKY_RESULT, [item_other_name]) == []

    def test_missing_fields_do_not_crash(self):
        assert find_closet_match_for_item(SKY_RESULT, [{}, {"status": "owned"}]) == []


class TestSimilarityThreshold:
    """옷장 유사 색 비교 임계값 _SIMILAR_DELTA_E (= 10, 이하이면 비슷)."""

    def test_threshold_is_inclusive(self, monkeypatch):
        ci = {"colorHex": "#111111", "color": "버건디"}  # 이름은 겹치지 않게 → Delta-E만으로 판정
        monkeypatch.setattr(ai_service, "_delta_e", lambda *_: 10.0)
        assert ai_service._is_similar_color("#000000", "민트", ci) is True
        monkeypatch.setattr(ai_service, "_delta_e", lambda *_: 10.0001)
        assert ai_service._is_similar_color("#000000", "민트", ci) is False

    def test_real_colors_around_threshold(self):
        """하늘색에서 R 채널을 줄여가며 처음으로 Delta-E가 10을 넘는 지점을 찾고, 그 앞뒤로 판정이 바뀌는지 확인."""
        base = (0xB9, 0xD3, 0xEA)
        last_in, first_out = None, None
        for r in range(base[0], -1, -1):
            de = ai_service._delta_e(base, (r, base[1], base[2]))
            if de <= 10:
                last_in = (r, de)
            else:
                first_out = (r, de)
                break
        assert last_in and first_out
        to_hex = lambda r: ai_service._rgb_to_hex((r, base[1], base[2]))  # noqa: E731
        ci_in = {"colorHex": to_hex(last_in[0]), "color": "A"}
        ci_out = {"colorHex": to_hex(first_out[0]), "color": "A"}
        assert ai_service._is_similar_color("#B9D3EA", "B", ci_in)
        assert not ai_service._is_similar_color("#B9D3EA", "B", ci_out)

    def test_lavender_vs_sky_is_documented_as_not_similar(self):
        """코드 주석: '라벤더↔하늘색 ≈ 13은 제외'."""
        de = ai_service._delta_e(ai_service._hex_to_rgb("#D9D2F0"), ai_service._hex_to_rgb("#B9D3EA"))
        assert de > 10
        assert not ai_service._is_similar_color("#B9D3EA", "스카이블루", d.OWNED_LAVENDER)


class TestClosetContext:
    def test_only_owned_items_are_summarized(self):
        """예전 클라이언트가 보낸 위시·패스 옷은 요약에 넣지 않는다 (지금 화면은 가진 옷만 만든다)."""
        items = [ClosetItem(**x) for x in (d.OWNED_SKY_SHIRT, d.WISH_SKY_TEE, d.PASSED_MUSTARD_KNIT)]
        ctx = _closet_context(items)
        assert "[옷장 요약 — 가진 옷]\n총 1벌" in ctx
        assert "티셔츠" not in ctx and "머스터드" not in ctx and "패스" not in ctx and "위시" not in ctx

    def test_empty_closet_gives_empty_context(self):
        assert _closet_context([]) == ""

    def test_only_legacy_passed_items_gives_empty_context(self):
        assert _closet_context([ClosetItem(**d.PASSED_MUSTARD_KNIT)]) == ""


class TestClosetPayloadValidation:
    def test_invalid_status_is_rejected(self):
        with pytest.raises(ValidationError):
            ClosetItem(**{**d.OWNED_SKY_SHIRT, "status": "bought"})

    def test_missing_fields_get_defaults(self):
        ci = ClosetItem()
        assert (ci.status, ci.score, ci.colorHex) == ("owned", 0, "")

    def test_invalid_closet_payload_returns_422_before_streaming(self, client, headers_a, fake_gemini):
        res = client.post("/api/agent", headers=headers_a,
                          json={"message": "hi", "closetMemory": [{"status": "maybe"}]})
        assert res.status_code == 422
        assert fake_gemini.count() == 0

    def test_wrong_score_type_is_rejected(self):
        with pytest.raises(ValidationError):
            AgentRequest(closetMemory=[{"score": "많이"}])
