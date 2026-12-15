"""P1 — 세션 격리 (X-Session-Id → data/users/{session}/tone.json).

모든 테스트는 conftest의 session_store fixture로 임시 디렉토리를 쓴다.
실제 backend/data/users는 세션 전체 가드(_guard_real_user_data)가 변경 여부를 확인한다.
"""
import pytest

from routers import tone as tone_router
from routers.tone import get_session_id
from tests.conftest import REAL_DATA_DIR, SESSION_A, SESSION_B
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import DECIDE, FunctionCall

pytestmark = pytest.mark.e2e


def test_store_is_temporary_not_real_user_data(session_store, tmp_path):
    assert tone_router.DATA_DIR == session_store
    assert tmp_path in session_store.parents
    assert REAL_DATA_DIR not in session_store.parents and session_store != REAL_DATA_DIR


class TestSessionIdParsing:
    @pytest.mark.parametrize("sid", ["abcdefgh", "A" * 64, "1d3f-uuid_like-0000", "149ebc76-bb41-4878-9473-7a8f32911789"])
    def test_valid_ids_are_kept(self, sid):
        assert get_session_id(sid) == sid

    @pytest.mark.parametrize("sid", [None, "", "short", "A" * 65, "../../etc/passwd", "..%2F..%2Fsecret",
                                     "abc/defghij", "abc\\defghij", "세션아이디입니다요", "abcdefgh.json", "abc defghi"])
    def test_invalid_ids_fall_back_to_default(self, sid):
        assert get_session_id(sid) == "default"


class TestToneIsolation:
    def test_tone_written_in_a_is_invisible_in_b(self, client, headers_a, headers_b):
        assert client.put("/api/tone/update", json={"season": "여름 쿨톤", "undertone": "쿨톤"},
                          headers=headers_a).status_code == 200
        assert client.get("/api/tone/current", headers=headers_a).json()["season"] == "여름 쿨톤"
        assert client.get("/api/tone/current", headers=headers_b).status_code == 404

    def test_b_update_does_not_overwrite_a(self, client, headers_a, headers_b):
        client.put("/api/tone/update", json={"season": "여름 쿨톤"}, headers=headers_a)
        client.put("/api/tone/update", json={"season": "가을 웜톤"}, headers=headers_b)
        assert client.get("/api/tone/current", headers=headers_a).json()["season"] == "여름 쿨톤"
        assert client.get("/api/tone/current", headers=headers_b).json()["season"] == "가을 웜톤"

    def test_agent_tone_analysis_writes_only_own_session(self, agent, fake_gemini, with_tone, headers_b, session_store):
        with_tone(SESSION_B, d.autumn_tone())
        fake_gemini.set(DECIDE, FunctionCall("analyze_tone", {"reasoning": "셀카", "confidence": "높음"}))
        agent({"image": d.face_like_image_b64()})  # 세션 A
        assert tone_router.get_user_tone(SESSION_A)["season"] == "여름 쿨톤"
        assert tone_router.get_user_tone(SESSION_B)["season"] == "가을 웜톤"
        assert sorted(p.parent.name for p in session_store.rglob("tone.json")) == sorted([SESSION_A, SESSION_B])

    def test_clothing_score_uses_each_sessions_own_tone(self, client, with_tone, headers_a, headers_b):
        with_tone(SESSION_A, d.summer_tone())
        with_tone(SESSION_B, d.autumn_tone())
        img = d.solid_image_b64(d.MUSTARD)
        a = client.post("/api/closet/analyze", json={"image": img}, headers=headers_a).json()
        b = client.post("/api/closet/analyze", json={"image": img}, headers=headers_b).json()
        assert a["fit"] == "비추천" and b["score"] > a["score"]

    def test_clothing_without_own_tone_is_rejected(self, client, with_tone, headers_b):
        with_tone(SESSION_A)
        res = client.post("/api/closet/analyze", json={"image": d.solid_image_b64(d.SKY)}, headers=headers_b)
        assert res.status_code == 400

    def test_demo_seed_and_clear_are_per_session(self, client, headers_a, headers_b):
        client.post("/api/demo/seed", headers=headers_a)
        client.post("/api/demo/seed", headers=headers_b)
        client.delete("/api/demo/seed", headers=headers_a)
        assert client.get("/api/tone/current", headers=headers_a).status_code == 404
        assert client.get("/api/tone/current", headers=headers_b).status_code == 200


class TestUnknownAndMaliciousSessions:
    def test_unknown_session_returns_404(self, client):
        res = client.get("/api/tone/current", headers={"X-Session-Id": "never-seen-before-123"})
        assert res.status_code == 404

    def test_read_of_unknown_session_creates_empty_directory(self, client, session_store):
        """현재 동작 기록: 조회만 해도 세션 디렉토리를 만든다 (_tone_path의 mkdir). 임의 ID로 디렉토리를 계속
        만들 수 있다 → 보고서의 설계 문제 항목."""
        client.get("/api/tone/current", headers={"X-Session-Id": "never-seen-before-123"})
        assert (session_store / "never-seen-before-123").is_dir()

    @pytest.mark.parametrize("sid", ["../../escape-attempt", "..", "/etc/passwd", "a/../../b/cdefgh"])
    def test_path_traversal_ids_stay_inside_store(self, client, sid, session_store, tmp_path):
        client.put("/api/tone/update", json={"season": "해커"}, headers={"X-Session-Id": sid})
        files = [p for p in tmp_path.rglob("tone.json")]
        assert files == [session_store / "default" / "tone.json"]

    def test_missing_or_invalid_ids_share_one_default_session(self, client):
        """현재 동작 기록(보안·격리 위험): 헤더가 없거나 형식이 틀린 요청은 모두 'default' 세션을 공유한다.
        한 사용자가 쓴 톤을 다른 사용자가 읽을 수 있다."""
        client.put("/api/tone/update", json={"season": "여름 쿨톤"})  # 헤더 없음
        res = client.get("/api/tone/current", headers={"X-Session-Id": "bad!"})
        assert res.status_code == 200 and res.json()["season"] == "여름 쿨톤"


class TestToneEndpoint:
    """POST /api/tone/analyze — 톤 전용 페이지 경로."""

    def test_success_saves_to_own_session_without_drape_images(self, client, headers_a, session_store):
        res = client.post("/api/tone/analyze", json={"image": d.face_like_image_b64()}, headers=headers_a)
        body = res.json()
        assert res.status_code == 200 and body["season"] == "여름 쿨톤"
        assert set(body["drapeImages"]) == {"봄 웜톤", "여름 쿨톤", "가을 웜톤", "겨울 쿨톤"}  # 응답엔 포함
        saved = tone_router.get_user_tone(SESSION_A)
        assert "drapeImages" not in saved  # 저장 파일엔 제외 (용량)
        assert [p.parent.name for p in session_store.rglob("tone.json")] == [SESSION_A]

    def test_no_face_error_is_returned_and_not_saved(self, client, headers_a, fake_gemini):
        from tests.fixtures.fake_gemini import FACE
        fake_gemini.set(FACE, {"error": True, "message": "얼굴 사진을 업로드해주세요."})
        res = client.post("/api/tone/analyze", json={"image": d.face_like_image_b64()}, headers=headers_a)
        assert res.json()["error"] is True
        assert tone_router.get_user_tone(SESSION_A) is None

    def test_gemini_exception_returns_500_and_saves_nothing(self, client, headers_a, fake_gemini):
        from tests.fixtures.fake_gemini import TONE_STEP1
        fake_gemini.set(TONE_STEP1, TimeoutError("deadline"))
        res = client.post("/api/tone/analyze", json={"image": d.face_like_image_b64()}, headers=headers_a)
        assert res.status_code == 500
        assert tone_router.get_user_tone(SESSION_A) is None

    def test_legacy_file_without_timestamp_gets_mtime(self, session_store):
        import json
        p = session_store / SESSION_A
        p.mkdir()
        (p / "tone.json").write_text(json.dumps({"season": "여름 쿨톤"}), encoding="utf-8")
        assert "analyzed_at" in tone_router.get_user_tone(SESSION_A)
