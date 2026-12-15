"""톤을 바꾸면 옷장 옷 점수도 새 톤 기준으로 다시 매겨진다 (/api/closet/rescore + toneKey)."""
import pytest

from services.ai_service import rescore_item, tone_key
from tests.fixtures import data as d

pytestmark = pytest.mark.e2e

ORANGE = {"id": "o1", "colorHex": "#E8742A", "color": "오렌지", "category": "하의"}
LAVENDER = {"id": "l1", "colorHex": "#D9D2F0", "color": "라벤더", "category": "상의"}


class TestToneKey:
    def test_same_tone_same_key_and_ignores_description(self):
        t = d.summer_tone()
        assert tone_key(t) == tone_key({**t, "description": "다른 설명", "analyzed_at": "2026-01-01"})

    def test_different_season_different_key(self):
        assert tone_key(d.summer_tone()) != tone_key(d.autumn_tone())

    def test_no_tone_empty_key(self):
        assert tone_key(None) == ""


class TestRescoreItem:
    def test_score_follows_the_tone(self):
        summer = rescore_item(ORANGE["colorHex"], "오렌지", "하의", d.summer_tone())
        autumn = rescore_item(ORANGE["colorHex"], "오렌지", "하의", d.autumn_tone())
        assert autumn["score"] > summer["score"]
        assert "가을" in autumn["headline"] and "여름" in summer["headline"]

    def test_fit_label_matches_score(self):
        r = rescore_item(LAVENDER["colorHex"], "라벤더", "상의", d.summer_tone())
        expected = "잘 어울림" if r["score"] >= 75 else "애매함" if r["score"] >= 50 else "비추천"
        assert r["fit"] == expected and r["reason"]


class TestRescoreEndpoint:
    def test_needs_tone(self, client, headers_a):
        assert client.post("/api/closet/rescore", json={"items": [ORANGE]}, headers=headers_a).status_code == 400

    def test_changing_tone_changes_scores(self, client, headers_a):
        client.put("/api/tone/update", json=d.summer_tone(), headers=headers_a)
        before = client.post("/api/closet/rescore", json={"items": [ORANGE, LAVENDER]}, headers=headers_a).json()
        client.put("/api/tone/update", json=d.autumn_tone(), headers=headers_a)
        after = client.post("/api/closet/rescore", json={"items": [ORANGE, LAVENDER]}, headers=headers_a).json()

        assert before["toneKey"] and after["toneKey"] and before["toneKey"] != after["toneKey"]
        assert after["userSeason"] == d.autumn_tone()["season"]
        b = {i["id"]: i for i in before["items"]}
        a = {i["id"]: i for i in after["items"]}
        assert a["o1"]["score"] > b["o1"]["score"]   # 오렌지는 가을에 더 잘 받는다
        assert a["l1"]["score"] < b["l1"]["score"]   # 라벤더는 여름에 더 잘 받는다

    def test_current_and_update_return_same_key(self, client, headers_a):
        upd = client.put("/api/tone/update", json=d.autumn_tone(), headers=headers_a).json()
        cur = client.get("/api/tone/current", headers=headers_a).json()
        res = client.post("/api/closet/rescore", json={"items": [ORANGE]}, headers=headers_a).json()
        assert upd["toneKey"] == cur["toneKey"] == res["toneKey"]

    def test_bad_hex_rejected(self, client, headers_a):
        client.put("/api/tone/update", json=d.summer_tone(), headers=headers_a)
        bad = {**ORANGE, "colorHex": "orange"}
        assert client.post("/api/closet/rescore", json={"items": [bad]}, headers=headers_a).status_code == 422


class TestDemoSeedUsesSameScoring:
    def test_demo_closet_scores_match_rescore(self, client, headers_a):
        seed = client.post("/api/demo/seed", headers=headers_a).json()
        cur = client.get("/api/tone/current", headers=headers_a).json()
        assert seed["toneKey"] == cur["toneKey"]   # 데모 옷장은 지금 톤 기준 → 다시 매길 필요 없음

        items = [{"id": str(i), "colorHex": c["colorHex"], "color": c["color"], "category": c["category"]}
                 for i, c in enumerate(seed["closet"])]
        res = client.post("/api/closet/rescore", json={"items": items}, headers=headers_a).json()
        for c, r in zip(seed["closet"], res["items"]):
            assert (c["score"], c["fit"], c["headline"]) == (r["score"], r["fit"], r["headline"])


class TestAgentResultCarriesToneKey:
    def test_clothing_result_has_tone_key_and_save_button(self, agent, with_tone, client, headers_a):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.SKY)})
        data = d.of_type(ev, "clothing_result")[0]["data"]
        assert data["toneKey"] == client.get("/api/tone/current", headers=headers_a).json()["toneKey"]
        assert "save_to_closet" in d.button_actions(ev)


class TestExplainEndpoint:
    BODY = {"colorHex": "#E8742A", "color": "오렌지", "category": "하의", "label": "오렌지 H 라인 스커트"}

    def test_needs_tone(self, client, headers_a):
        assert client.post("/api/closet/explain", json=self.BODY, headers=headers_a).status_code == 400

    def test_ai_writes_explanation_with_same_score_as_rescore(self, client, headers_a, fake_gemini):
        from tests.fixtures.fake_gemini import FEEDBACK
        client.put("/api/tone/update", json=d.autumn_tone(), headers=headers_a)
        out = client.post("/api/closet/explain", json=self.BODY, headers=headers_a).json()
        assert out["headline"] == "테스트 헤드라인" and out["reason"] == "테스트 이유"
        assert out["score"] == rescore_item("#E8742A", "오렌지", "하의", d.autumn_tone())["score"]
        assert fake_gemini.count(FEEDBACK) == 1
        # 같은 톤·같은 옷은 다시 부르지 않는다
        client.post("/api/closet/explain", json=self.BODY, headers=headers_a)
        assert fake_gemini.count(FEEDBACK) == 1
        # 점수 근거가 프롬프트에 들어간다 (설명이 점수와 어긋나지 않게)
        assert "[점수 근거" in fake_gemini.last(FEEDBACK).text

    def test_ai_failure_returns_502(self, client, headers_a, fake_gemini):
        from tests.fixtures.fake_gemini import FEEDBACK
        client.put("/api/tone/update", json=d.summer_tone(), headers=headers_a)
        fake_gemini.set(FEEDBACK, RuntimeError("boom"))
        assert client.post("/api/closet/explain", json=self.BODY, headers=headers_a).status_code == 502
