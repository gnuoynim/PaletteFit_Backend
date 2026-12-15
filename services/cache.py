"""같은 사진 재분석 방지 캐시 (exact-match).

시맨틱 캐싱을 쓰지 않는 이유: 입력이 사진이고 답이 사용자 톤·옷장에 묶여 있어
'비슷한 질문 → 같은 답'이 성립하지 않는다. 대신 '완전히 같은 사진 + 같은 톤'일 때만
이전 결과를 재사용한다 (재시도·같은 사진 재업로드·옷장/채팅 양쪽 분석).

- 키: 사진 바이트 해시 + 결과에 영향을 주는 조건(톤 팔레트, 의도 등)
- 저장: 프로세스 메모리 LRU — 인스턴스가 재시작되면 비워진다 (데모 규모엔 충분)
- 오류 결과는 저장하지 않는다
"""
import copy
import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Callable

from services.ai_service import agent_decide, analyze_clothing, analyze_tone


class _LRU:
    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return copy.deepcopy(self._data[key])

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = copy.deepcopy(value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)


_tone_cache = _LRU(30)        # 드레이프 이미지가 커서 적게
_clothing_cache = _LRU(300)
_decide_cache = _LRU(300)


def _key(image_b64: str, *parts: Any) -> str:
    h = hashlib.sha256()
    # data URL 접두어("data:image/jpeg;base64,")는 무시하고 실제 바이트만
    h.update((image_b64 or "").split(",", 1)[-1].encode())
    for p in parts:
        h.update(b"|")
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False, default=str).encode())
    return h.hexdigest()


def _tone_signature(user_tone: dict | None) -> list:
    """옷 점수에 영향을 주는 톤 요소만 — 시즌·언더톤·밝기·선명도(_tone_profile 입력) + 베스트/워스트 팔레트."""
    t = user_tone or {}
    hexes = lambda cs: [c.get("hex") if isinstance(c, dict) else c for c in (cs or [])]  # noqa: E731
    return [t.get("season"), t.get("undertone"), t.get("brightness"), t.get("saturation"),
            hexes(t.get("bestColors")), hexes(t.get("worstColors"))]


def _cached(cache: _LRU, key: str, fn: Callable[[], dict]) -> tuple[dict, bool]:
    hit = cache.get(key)
    if hit is not None:
        return hit, True
    result = fn()
    if isinstance(result, dict) and not result.get("error"):
        cache.set(key, result)
    return result, False


def analyze_tone_cached(image_b64: str) -> tuple[dict, bool]:
    return _cached(_tone_cache, _key(image_b64, "tone"), lambda: analyze_tone(image_b64))


def analyze_clothing_cached(image_b64: str, user_tone: dict | None) -> tuple[dict, bool]:
    key = _key(image_b64, "clothing", _tone_signature(user_tone))
    return _cached(_clothing_cache, key, lambda: analyze_clothing(image_b64, user_tone))


def agent_decide_cached(
    message: str, image_b64: str, has_tone: bool, user_tone: dict | None,
    history: list, closet_context: str = "", image_intent: str | None = None,
) -> tuple[dict, bool]:
    """사진 의도 판단. 같은 사진 + 같은 요청 문장 + 같은 메뉴 + 톤 유무가 같을 때만 재사용."""
    key = _key(image_b64, "decide", (message or "").strip(), image_intent, has_tone)
    return _cached(
        _decide_cache, key,
        lambda: agent_decide(message, image_b64, has_tone, user_tone, history, closet_context, image_intent),
    )
