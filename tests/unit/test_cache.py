"""P0 — Exact-match 캐싱 (services/cache.py)과 실제 사용 지점.

AI 호출 횟수는 FakeGemini의 call_count로 직접 센다.
핵심 확인: 옷 분석 결과는 (같은 사진 + 같은 톤)에서 재사용하되, 옷장·과거 결정에 의존하는
Reflection은 캐시하지 않고 매 요청의 현재 맥락으로 다시 판단해야 한다.
"""
import pytest

from services import cache
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import CLASSIFY, DECIDE, FACE, FEEDBACK, REFLECT, VERIFY

CLOTHING_CALLS = (CLASSIFY, VERIFY, FEEDBACK)  # analyze_clothing 1회 = Gemini 3회


def clothing_llm_calls(fake) -> int:
    return sum(fake.count(k) for k in CLOTHING_CALLS)


class TestKey:
    def test_data_url_prefix_is_ignored(self):
        raw = d.solid_image_b64(d.SKY)
        assert cache._key(raw, "x") == cache._key("data:image/png;base64," + raw, "x")

    def test_any_byte_change_changes_key(self):
        a, b = d.solid_image_b64(d.SKY), d.solid_image_b64("#B9D3EB")  # 1단위 차이
        assert a != b and cache._key(a, "x") != cache._key(b, "x")

    def test_tone_signature_only_uses_season_and_palettes(self):
        t1 = d.summer_tone()
        t2 = {**d.summer_tone(), "description": "다른 설명", "analyzed_at": "2026-01-01", "confidence": "낮음"}
        assert cache._tone_signature(t1) == cache._tone_signature(t2)
        t3 = d.summer_tone()
        t3["bestColors"] = t3["bestColors"][:-1]
        assert cache._tone_signature(t1) != cache._tone_signature(t3)

    def test_tone_signature_accepts_legacy_string_palettes_and_none(self):
        assert cache._tone_signature({"season": "s", "bestColors": ["#111111"]}) == ["s", None, None, None, ["#111111"], []]
        assert cache._tone_signature(None) == [None, None, None, None, [], []]


class TestClothingCache:
    IMG = d.solid_image_b64(d.SKY)

    def test_same_image_same_tone_hits_without_llm_calls(self, fake_gemini):
        r1, hit1 = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        assert (hit1, clothing_llm_calls(fake_gemini)) == (False, 3)
        r2, hit2 = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        assert hit2 is True
        assert clothing_llm_calls(fake_gemini) == 3  # 추가 호출 0
        assert r1 == r2

    def test_reupload_as_data_url_still_hits(self, fake_gemini):
        cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        _, hit = cache.analyze_clothing_cached("data:image/png;base64," + self.IMG, d.summer_tone())
        assert hit and clothing_llm_calls(fake_gemini) == 3

    def test_same_image_different_tone_misses(self, fake_gemini):
        r1, _ = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        r2, hit = cache.analyze_clothing_cached(self.IMG, d.autumn_tone())
        assert hit is False and clothing_llm_calls(fake_gemini) == 6
        assert r1["score"] != r2["score"]

    def test_different_image_same_tone_misses(self, fake_gemini):
        cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        _, hit = cache.analyze_clothing_cached(d.solid_image_b64(d.MUSTARD), d.summer_tone())
        assert hit is False and clothing_llm_calls(fake_gemini) == 6

    def test_changed_bytes_miss(self, fake_gemini):
        cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        _, hit = cache.analyze_clothing_cached(d.solid_image_b64(d.SKY, size=(96, 129)), d.summer_tone())
        assert hit is False

    def test_hit_returns_independent_copy(self, fake_gemini):
        r1, _ = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        r1["score"] = -1
        r1["reasonTags"].append("오염")
        r2, hit = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        assert hit and r2["score"] != -1 and "오염" not in r2["reasonTags"]

    def test_cache_is_empty_at_test_start(self):
        """autouse clear_caches fixture — 앞 테스트의 캐시가 남아 있지 않다."""
        assert len(cache._clothing_cache._data) == 0

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: Gemini 하위 호출(카테고리·색 검증·설명)이 모두 실패해도 analyze_clothing은 error 없이 "
        "'기타 아이템 / 설명 생성 실패' 결과를 돌려주고, 이 불완전한 결과가 캐시된다. "
        "한도가 풀린 뒤 같은 사진을 다시 올려도 AI를 다시 부르지 않고 불완전한 결과가 재사용된다."))
    def test_degraded_result_from_gemini_failure_is_not_cached(self, fake_gemini):
        for k in CLOTHING_CALLS:
            fake_gemini.set(k, RuntimeError("429 RESOURCE_EXHAUSTED"))
        r1, _ = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        assert r1["label"] == "기타 아이템"  # 불완전 결과임을 확인
        from tests.fixtures.fake_gemini import DEFAULTS
        for k in CLOTHING_CALLS:
            fake_gemini.set(k, DEFAULTS[k])
        r2, hit = cache.analyze_clothing_cached(self.IMG, d.summer_tone())
        assert hit is False and r2["label"] == "니트"

    @pytest.mark.xfail(strict=True, reason=(
        "BUG: 너무 작은 이미지 등으로 색 추출이 실패하면 analyze_clothing이 error 없이 "
        "'알 수 없음 / 50점' 대체 결과를 돌려주고 캐시까지 된다."))
    def test_color_extraction_failure_result_is_not_cached(self, fake_gemini):
        tiny = d.solid_image_b64(d.SKY, size=(1, 1))
        r1, _ = cache.analyze_clothing_cached(tiny, d.summer_tone())
        assert r1["color"] == "알 수 없음"
        _, hit = cache.analyze_clothing_cached(tiny, d.summer_tone())
        assert hit is False

    def test_undertone_change_invalidates_cached_score(self, fake_gemini):
        cool = d.summer_tone()
        warm = {**d.summer_tone(), "undertone": "웜톤"}
        r1, _ = cache.analyze_clothing_cached(self.IMG, cool)
        r2, hit = cache.analyze_clothing_cached(self.IMG, warm)
        assert hit is False and r1["score"] != r2["score"]


class TestErrorResultsNotCached:
    def test_tone_error_result_is_not_cached(self, fake_gemini):
        fake_gemini.set(FACE, {"error": True, "message": "얼굴 사진을 업로드해주세요."})
        img = d.face_like_image_b64()
        r1, hit1 = cache.analyze_tone_cached(img)
        r2, hit2 = cache.analyze_tone_cached(img)
        assert r1["error"] and not hit1 and not hit2
        assert fake_gemini.count(FACE) == 2

    def test_exception_is_not_cached(self, fake_gemini):
        fake_gemini.set(FACE, TimeoutError("timeout"), {"error": False})
        img = d.face_like_image_b64()
        with pytest.raises(TimeoutError):
            cache.analyze_tone_cached(img)
        r, hit = cache.analyze_tone_cached(img)
        assert hit is False and r["season"] == "여름 쿨톤"

    def test_successful_tone_is_cached(self, fake_gemini):
        img = d.face_like_image_b64()
        cache.analyze_tone_cached(img)
        n = fake_gemini.count()
        _, hit = cache.analyze_tone_cached(img)
        assert hit and fake_gemini.count() == n


class TestLRU:
    def test_evicts_least_recently_used(self):
        lru = cache._LRU(2)
        lru.set("a", {"v": 1})
        lru.set("b", {"v": 2})
        assert lru.get("a") == {"v": 1}  # a를 최근 사용으로
        lru.set("c", {"v": 3})            # → b가 제거됨
        assert lru.get("b") is None
        assert lru.get("a") == {"v": 1} and lru.get("c") == {"v": 3}

    def test_capacity_overflow_through_cached_function(self, fake_gemini, monkeypatch):
        monkeypatch.setattr(cache, "_clothing_cache", cache._LRU(2))
        imgs = [d.solid_image_b64(h) for h in (d.SKY, d.BEIGE, d.MUSTARD)]
        for im in imgs:
            cache.analyze_clothing_cached(im, d.summer_tone())
        assert clothing_llm_calls(fake_gemini) == 9
        _, hit_first = cache.analyze_clothing_cached(imgs[0], d.summer_tone())  # 밀려남 → 재호출
        assert hit_first is False and clothing_llm_calls(fake_gemini) == 12
        _, hit_last = cache.analyze_clothing_cached(imgs[2], d.summer_tone())
        assert hit_last is True and clothing_llm_calls(fake_gemini) == 12

    def test_configured_sizes(self):
        assert (cache._tone_cache.maxsize, cache._clothing_cache.maxsize, cache._decide_cache.maxsize) == (30, 300, 300)


class TestDecideCache:
    IMG = d.solid_image_b64(d.SKY)

    def _call(self, **kw):
        args = dict(message="이 옷 어때?", image_b64=self.IMG, has_tone=True, user_tone=d.summer_tone(),
                    history=[], closet_context="", image_intent="clothing")
        args.update(kw)
        return cache.agent_decide_cached(**args)

    def test_same_photo_message_menu_and_tone_state_hits(self, fake_gemini):
        self._call()
        _, hit = self._call(message="  이 옷 어때?  ")  # 앞뒤 공백 무시
        assert hit and fake_gemini.count(DECIDE) == 1

    @pytest.mark.parametrize("change", [
        {"message": "다른 색은?"}, {"image_intent": "tone"}, {"has_tone": False},
        {"image_b64": d.solid_image_b64(d.BEIGE)},
    ])
    def test_any_key_part_change_misses(self, fake_gemini, change):
        self._call()
        _, hit = self._call(**change)
        assert hit is False and fake_gemini.count(DECIDE) == 2

    def test_closet_and_history_are_not_part_of_decide_key(self, fake_gemini):
        """현재 동작 기록: 옷장 요약·대화 이력이 달라도 의도 판단은 재사용된다.
        (의도 판단은 '이 사진이 얼굴인가 옷인가'가 핵심이라 허용 가능한 설계 — 보고서 참조)"""
        self._call()
        _, hit = self._call(closet_context="[가진 옷] ...", history=[{"role": "user", "content": "안녕"}])
        assert hit is True


class TestCacheHitStillUsesCurrentContext:
    """캐시 적중 후에도 Reflection·후속 도구는 현재 사용자 맥락으로 다시 판단되는지 (엔드포인트 경유)."""

    def test_high_score_hit_reevaluates_closet_duplicates(self, agent, fake_gemini, with_tone):
        with_tone()
        img = d.solid_image_b64(d.SKY)
        _, ev1 = agent({"image": img, "closetMemory": []})
        assert not d.of_type(ev1, "closet_match")

        fake_gemini.reset_calls()
        _, ev2 = agent({"image": img, "closetMemory": [d.OWNED_SKY_SHIRT]})
        assert fake_gemini.count() == 0  # 의도 판단·옷 분석 모두 캐시 → AI 호출 0회
        assert any(e.get("label") == "이전 분석 재사용" for e in ev2)
        assert d.of_type(ev2, "closet_match")[0]["data"]["matches"][0]["label"] == "스카이블루 옥스퍼드 셔츠"

