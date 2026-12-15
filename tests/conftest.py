"""공용 Fixture.

모든 테스트에 자동 적용(autouse)되는 안전장치
1. Gemini 차단: `_get_client()`는 FakeGemini를 돌려주고, 실제 `genai.Client` 생성은 즉시 실패.
   API Key도 더미 값으로 고정 → 네트워크·비용 0.
2. 저장소 격리: 세션 톤 저장 경로(`routers.tone.DATA_DIR`)를 테스트별 임시 디렉토리로 교체.
3. 캐시 초기화: 테스트마다 프로세스 메모리 LRU 캐시를 비움.
4. Rate limit 해제: slowapi 제한을 끔 (제한 자체를 검증하는 테스트만 다시 켬).
"""
from __future__ import annotations

import os
from pathlib import Path

# main.py가 import 시 load_dotenv()를 호출하므로, 그 전에 더미 키를 넣어 실제 키가 로드되지 않게 한다
# (python-dotenv는 이미 있는 환경변수를 덮어쓰지 않는다).
os.environ["GEMINI_API_KEY"] = "test-dummy-key-never-used"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from limiter import limiter  # noqa: E402
from routers import tone as tone_router  # noqa: E402
from services import ai_service, cache  # noqa: E402
from tests.fixtures import data as d  # noqa: E402
from tests.fixtures.fake_gemini import FakeGemini  # noqa: E402

REAL_DATA_DIR = Path(tone_router.__file__).resolve().parent.parent / "data" / "users"


def _snapshot(path: Path) -> dict:
    if not path.exists():
        return {}
    return {str(p.relative_to(path)): p.stat().st_mtime_ns for p in path.rglob("*")}


@pytest.fixture(scope="session", autouse=True)
def _guard_real_user_data():
    """테스트 세션 전후로 실제 사용자 데이터 디렉토리가 바뀌지 않았는지 확인."""
    before = _snapshot(REAL_DATA_DIR)
    yield
    after = _snapshot(REAL_DATA_DIR)
    assert before == after, "테스트가 실제 data/users 디렉토리를 변경했습니다"


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch) -> FakeGemini:
    fake = FakeGemini()

    def _no_real_client(*_a, **_k):
        raise RuntimeError("테스트에서 실제 Gemini 클라이언트를 만들면 안 됩니다")

    monkeypatch.setattr(ai_service.genai, "Client", _no_real_client)
    monkeypatch.setattr(ai_service, "_client", None)
    monkeypatch.setattr(ai_service, "_get_client", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def session_store(tmp_path, monkeypatch) -> Path:
    users = tmp_path / "users"
    users.mkdir()
    monkeypatch.setattr(tone_router, "DATA_DIR", users)
    return users


@pytest.fixture(autouse=True)
def clear_caches():
    for c in (cache._tone_cache, cache._clothing_cache, cache._decide_cache):
        c._data.clear()
    ai_service._EXPLAIN_CACHE.clear()
    yield
    for c in (cache._tone_cache, cache._clothing_cache, cache._decide_cache):
        c._data.clear()


@pytest.fixture(autouse=True)
def _disable_rate_limit():
    prev = limiter.enabled
    limiter.enabled = False
    yield
    limiter.enabled = prev
    limiter.reset()


# ── FastAPI ──

@pytest.fixture
def app():
    import main
    return main.app


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


SESSION_A = "session-aaaa-1111"
SESSION_B = "session-bbbb-2222"


@pytest.fixture
def headers_a() -> dict:
    return {"X-Session-Id": SESSION_A}


@pytest.fixture
def headers_b() -> dict:
    return {"X-Session-Id": SESSION_B}


@pytest.fixture
def summer_tone() -> dict:
    return d.summer_tone()


@pytest.fixture
def with_tone(summer_tone):
    """세션에 톤을 저장하는 헬퍼: with_tone(SESSION_A) 또는 with_tone(SESSION_A, tone)."""
    def _save(session_id: str = SESSION_A, tone: dict | None = None) -> dict:
        t = tone if tone is not None else d.summer_tone()
        tone_router.save_user_tone(session_id, t)
        return t
    return _save


@pytest.fixture
def agent(client, headers_a):
    """/api/agent 호출 → (HTTP 응답, 파싱된 SSE 이벤트)."""
    def _call(payload: dict, headers: dict | None = None):
        res = client.post("/api/agent", json=payload, headers=headers or headers_a)
        assert res.status_code == 200, res.text
        return res, d.parse_sse(res.text)
    return _call


class Spy:
    def __init__(self, fn):
        self.fn = fn
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.fn(*args, **kwargs)

    @property
    def call_count(self) -> int:
        return len(self.calls)


@pytest.fixture
def spy(monkeypatch):
    """spy(module, "name") → 원래 함수를 그대로 실행하면서 호출을 기록."""
    def _spy(module, name: str) -> Spy:
        s = Spy(getattr(module, name))
        monkeypatch.setattr(module, name, s)
        return s
    return _spy
