"""Fake Gemini 클라이언트.

`services.ai_service._get_client()` 가 돌려주는 객체를 대체한다. 실제 코드는
`client.models.generate_content(...)` / `generate_content_stream(...)` 만 쓰므로 그 두 메서드만 흉내 낸다.

설계 원칙
- Mock 경계는 "Gemini 네트워크 호출" 한 곳뿐이다. 프롬프트 조립·응답 파싱·라우터 분기·캐시·
  색 계산은 모두 실제 코드가 실행된다.
- 호출마다 어떤 용도의 호출인지(kind)를 프롬프트/설정으로 식별해 기록한다
  → 테스트가 "어떤 LLM 단계가 몇 번 호출됐는지"를 call_count로 검증할 수 있다.
- 이 Fake의 응답은 테스트가 정한 각본이다. 따라서 이 Fake 기반 테스트의 통과는
  "Gemini가 이렇게 답하면 에이전트가 올바르게 분기한다"는 뜻이지,
  실제 Gemini의 이미지 인식·의도 분류 정확도를 뜻하지 않는다.
"""
from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

from services import ai_service

# 호출 종류
FACE = "face_check"
TONE_STEP1 = "tone_step1"
TONE_STEP2 = "tone_step2"
CLASSIFY = "classify_category"
VERIFY = "verify_color"
FEEDBACK = "feedback"
DECIDE = "agent_decide"
REFLECT = "agent_reflect"
CHAT = "chat_stream"

ALL_KINDS = (FACE, TONE_STEP1, TONE_STEP2, CLASSIFY, VERIFY, FEEDBACK, DECIDE, REFLECT, CHAT)


@dataclass
class FunctionCall:
    """agent_decide 응답으로 돌려줄 function call."""
    name: str
    args: dict | None = None


@dataclass
class RawResponse:
    """candidates/text를 직접 지정하는 응답 (파싱 실패·빈 응답 재현용)."""
    text: str | None = None
    candidates: Any = None


@dataclass
class FakeRequest:
    kind: str
    model: str
    text: str
    n_images: int
    config: Any
    contents: Any


def _texts(contents) -> tuple[str, int]:
    out, n_img = [], 0
    for c in contents or []:
        for p in getattr(c, "parts", None) or []:
            if getattr(p, "text", None):
                out.append(p.text)
            if getattr(p, "inline_data", None) is not None:
                n_img += 1
    return "\n".join(out), n_img


def _classify_kind(text: str, config, stream: bool) -> str:
    if stream:
        return CHAT
    sys_inst = getattr(config, "system_instruction", None)
    if getattr(config, "tools", None):
        return DECIDE
    if sys_inst == ai_service._AGENT_REFLECT_SYSTEM:
        return REFLECT
    if sys_inst == ai_service._TONE_SYSTEM_INSTRUCTION:
        return TONE_STEP2 if "1단계 결과" in text else TONE_STEP1
    if "얼굴이 있는지 확인" in text:
        return FACE
    if "옷(의류)의 종류를 판단" in text:
        return CLASSIFY
    if "컴퓨터 비전이 이 옷의 색상을" in text:
        return VERIFY
    if "결과 해설자" in text:
        return FEEDBACK
    raise AssertionError(f"FakeGemini: 알 수 없는 Gemini 호출입니다 — 프롬프트 앞부분: {text[:80]!r}")


# ── 기본 각본 ──

QUALITY_OK = {k: {"score": 4, "reason": "양호"} for k in
              ("lighting", "obscuration", "makeup", "resolution", "skinSample", "background")}


def default_step1(_req: FakeRequest) -> dict:
    return {"qualityScores": QUALITY_OK, "undertone": "쿨톤", "warmScore": 4, "coolScore": 8,
            "confidence": "높음", "reason": "쿨 드레이프에서 피부가 맑아 보임"}


def step2_winner(score_a: int = 8, score_b: int = 5, palette: dict | None = None, **extra) -> Callable:
    """2단계 각본: 프롬프트에서 실제 후보 시즌 2개를 읽어 첫 번째 시즌에 score_a를 준다."""
    def _fn(req: FakeRequest) -> dict:
        m = re.search(r"입력: 원본 얼굴 \+ (.+?) 드레이프 4장 \+ (.+?) 드레이프 4장", req.text)
        assert m, "2단계 프롬프트에 후보 시즌이 없습니다"
        a, b = m.group(1), m.group(2)
        body = {
            "scores": {a: {"score": score_a, "reason": "a"}, b: {"score": score_b, "reason": "b"}},
            "season": a if score_a >= score_b else b,
            "brightness": "라이트", "saturation": "소프트", "confidence": "높음",
            "description": "테스트 설명",
            "personalizedPalette": palette if palette is not None else {
                "best": [{"hex": f"#B0C4D{i}", "name": f"베스트{i}", "reason": "r"} for i in range(8)],
                "worst": [{"hex": f"#FF450{i}", "name": f"워스트{i}", "reason": "r"} for i in range(4)],
            },
        }
        body.update(extra)
        return body
    return _fn


def echo_verify(req: FakeRequest) -> dict:
    """색상 검증 단계: OpenCV가 뽑은 색을 그대로 승인 (보정 없음)."""
    m = re.search(r'색상을 "(.+?)" \(#', req.text)
    return {"color": m.group(1) if m else "", "corrected": False, "reason": "일치"}


DEFAULTS: dict[str, Any] = {
    FACE: {"error": False},
    TONE_STEP1: default_step1,
    TONE_STEP2: step2_winner(),
    CLASSIFY: {"category": "상의", "label": "니트"},
    VERIFY: echo_verify,
    FEEDBACK: {"headline": "테스트 헤드라인", "reason": "테스트 이유", "tip": "테스트 팁", "nextAction": "다음 행동"},
    DECIDE: FunctionCall("analyze_clothing", {"reasoning": "행거에 걸린 옷 사진", "confidence": "높음"}),
    REFLECT: {"chain": False, "tool": "none", "reasoning": "애매한 결과라 사용자 결정에 맡겨요"},
    CHAT: ["안녕하세요, ", "여름 쿨톤이시네요."],
}


@dataclass
class FakeGemini:
    responses: dict[str, Any] = field(default_factory=lambda: dict(DEFAULTS))
    queues: dict[str, deque] = field(default_factory=dict)
    calls: list[FakeRequest] = field(default_factory=list)

    # ── 테스트 API ──
    def set(self, kind: str, *responses: Any) -> "FakeGemini":
        """kind 호출의 응답 지정. 여러 개를 주면 순서대로 소비하고 마지막 값을 계속 쓴다."""
        assert kind in ALL_KINDS, kind
        assert responses
        if len(responses) == 1:
            self.responses[kind] = responses[0]
            self.queues.pop(kind, None)
        else:
            self.queues[kind] = deque(responses[:-1])
            self.responses[kind] = responses[-1]
        return self

    def fail_all(self, exc: BaseException) -> "FakeGemini":
        for k in ALL_KINDS:
            self.set(k, exc)
        return self

    def count(self, kind: str | None = None) -> int:
        return len(self.calls) if kind is None else sum(1 for c in self.calls if c.kind == kind)

    def kinds(self) -> list[str]:
        return [c.kind for c in self.calls]

    def last(self, kind: str) -> FakeRequest:
        found = [c for c in self.calls if c.kind == kind]
        assert found, f"{kind} 호출이 없습니다"
        return found[-1]

    def reset_calls(self) -> None:
        self.calls.clear()

    # ── genai.Client 흉내 ──
    @property
    def models(self):
        return self

    def _next(self, kind: str, req: FakeRequest):
        q = self.queues.get(kind)
        value = q.popleft() if q else self.responses[kind]
        if callable(value) and not isinstance(value, BaseException):
            value = value(req)
        if isinstance(value, BaseException):
            raise value
        return value

    def generate_content(self, *, model, contents, config=None):
        text, n_img = _texts(contents)
        kind = _classify_kind(text, config, stream=False)
        req = FakeRequest(kind, model, text, n_img, config, contents)
        self.calls.append(req)
        value = self._next(kind, req)
        return _to_response(value)

    def generate_content_stream(self, *, model, contents, config=None):
        text, n_img = _texts(contents)
        req = FakeRequest(CHAT, model, text, n_img, config, contents)
        self.calls.append(req)
        chunks = self._next(CHAT, req)

        def _gen():
            for ch in chunks:
                if isinstance(ch, BaseException):
                    raise ch
                yield SimpleNamespace(text=ch)
        return _gen()


def _to_response(value):
    if isinstance(value, RawResponse):
        return SimpleNamespace(text=value.text, candidates=value.candidates)
    if isinstance(value, FunctionCall):
        part = SimpleNamespace(function_call=SimpleNamespace(name=value.name, args=value.args), text=None)
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
        return SimpleNamespace(text=None, candidates=[cand])
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    return SimpleNamespace(text=text, candidates=[])
