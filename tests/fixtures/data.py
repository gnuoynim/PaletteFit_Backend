"""테스트용 데이터 — 톤, 옷장, 이미지 생성기, SSE 파서.

이미지는 모두 Pillow로 즉석 생성한다 (외부 다운로드 없음).
"""
from __future__ import annotations

import base64
import copy
import io
import json

from PIL import Image

from routers.demo import _DEMO_TONE

# ── 사용자 톤 ──

def summer_tone() -> dict:
    """데모와 같은 여름 쿨톤 (베스트 8 / 워스트 4)."""
    return copy.deepcopy(_DEMO_TONE)


def autumn_tone() -> dict:
    return {
        "season": "가을 웜톤", "undertone": "웜톤", "brightness": "딥", "saturation": "소프트",
        "confidence": "높음", "description": "",
        "bestColors": [{"hex": "#CD853F", "name": "카멜"}, {"hex": "#6B8E23", "name": "올리브"},
                       {"hex": "#D8A22E", "name": "머스터드"}],
        "worstColors": [{"hex": "#FF69B4", "name": "핫핑크"}, {"hex": "#E6E6FA", "name": "라벤더"}],
    }


# ── 합성 이미지에서 실제 파이프라인이 내는 점수 (여름 쿨톤, 상의 기준, 실측) ──
# 하늘색 #B9D3EA → 100점(잘 어울림) / 베이지 #C8B89A → 54점(애매함) / 머스터드 #D8A22E → 3점(비추천)
SKY = "#B9D3EA"
BEIGE = "#C8B89A"
MUSTARD = "#D8A22E"
MUSTARD_2 = "#D4A030"  # 다른 사진(다른 바이트)이지만 비슷한 머스터드


def closet_item(label: str, color: str, hex_: str, status: str = "owned", category: str = "상의",
                score: int = 80, fit: str = "잘 어울림") -> dict:
    return {"label": label, "color": color, "category": category, "fit": fit,
            "score": score, "colorHex": hex_, "status": status}


OWNED_SKY_SHIRT = closet_item("스카이블루 옥스퍼드 셔츠", "스카이블루", "#B9D3EA", "owned", score=88)
WISH_SKY_TEE = closet_item("스카이블루 티셔츠", "스카이블루", "#BAD4EB", "wish", score=90)
PASSED_SKY_KNIT = closet_item("스카이블루 니트", "스카이블루", "#B8D2E9", "passed", score=85)
PASSED_MUSTARD_KNIT = closet_item("머스터드 니트", "머스터드", "#D8A22E", "passed", score=28, fit="비추천")
PASSED_BEIGE_SHIRT = closet_item("베이지 셔츠", "베이지", "#C8B89A", "passed", score=54, fit="애매함")
OWNED_LAVENDER = closet_item("라벤더 니트", "라벤더", "#D9D2F0", "owned", score=86)


def demo_like_closet() -> list[dict]:
    return [copy.deepcopy(x) for x in (OWNED_SKY_SHIRT, OWNED_LAVENDER, PASSED_MUSTARD_KNIT)]


# ── 이미지 ──

def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def solid_image_b64(hex_color: str, size=(96, 128), fmt="PNG", data_url=False) -> str:
    im = Image.new("RGB", size, _hex_rgb(hex_color))
    buf = io.BytesIO()
    im.save(buf, fmt)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{b64}" if data_url else b64


def stripes_image_b64(hex_a: str, hex_b: str, ratio_a: float = 0.7, size=(96, 128)) -> str:
    """위쪽 ratio_a 만큼 색 A, 나머지 색 B인 2색 이미지."""
    w, h = size
    im = Image.new("RGB", size, _hex_rgb(hex_b))
    im.paste(Image.new("RGB", (w, int(h * ratio_a)), _hex_rgb(hex_a)), (0, 0))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def grayscale_image_b64(level: int = 128, size=(96, 128)) -> str:
    im = Image.new("L", size, level)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def face_like_image_b64(size=(120, 160)) -> str:
    """톤 분석용 더미 '얼굴' 이미지 — 실제 판정은 Fake가 하므로 픽셀 내용은 의미 없음."""
    im = Image.new("RGB", size, (240, 220, 210))
    im.paste(Image.new("RGB", (60, 80), (225, 190, 170)), (30, 30))
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return base64.b64encode(buf.getvalue()).decode()


CORRUPT_IMAGE_B64 = base64.b64encode(b"this is not an image at all" * 10).decode()
NOT_BASE64 = "@@@ not base64 @@@" * 10


# ── SSE ──

def parse_sse(body: str) -> list[dict]:
    """`data: {...}\\n\\n` 스트림 → 이벤트 리스트. 종료 표시는 {"type": "DONE"}."""
    events = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        assert block.startswith("data: "), f"SSE 형식 위반: {block[:60]!r}"
        payload = block[len("data: "):]
        events.append({"type": "DONE"} if payload == "[DONE]" else json.loads(payload))
    return events


def types_of(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


def of_type(events: list[dict], t: str) -> list[dict]:
    return [e for e in events if e["type"] == t]


def thinking_steps(events: list[dict]) -> list[str]:
    return [e["step"] for e in events if e["type"] == "thinking"]


def texts(events: list[dict]) -> str:
    return "\n".join(e.get("content", "") for e in events if e["type"] in ("text", "text_chunk"))


def button_actions(events: list[dict]) -> list[str]:
    acts = of_type(events, "actions")
    return [b["action"] for a in acts for b in a["buttons"]]
