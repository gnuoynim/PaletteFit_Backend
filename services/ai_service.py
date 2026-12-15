import os
import json
import math
import base64
import binascii
import hashlib
import re
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from google import genai
from google.genai import types

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    return _client


def resize_image_base64(base64_str: str, max_size: int = 768) -> str:
    """Resize base64 image to reduce API cost. Handles PNG/RGBA by flattening onto white."""
    if base64_str.startswith("data:"):
        base64_str = base64_str.split(",", 1)[1]

    img_data = base64.b64decode(base64_str)
    img = Image.open(BytesIO(img_data))
    img.thumbnail((max_size, max_size))

    if img.mode != "RGB":
        if img.mode == "P":
            img = img.convert("RGBA")
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            mask = img.split()[-1]
            bg.paste(img, mask=mask)
            img = bg
        else:
            img = img.convert("RGB")

    buffer = BytesIO()
    img.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def _parse_json_response(text: str) -> dict | None:
    """Extract JSON from response text."""
    text = text.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


# Step 1 drapes: gold vs silver for warm/cool determination
UNDERTONE_DRAPES = {
    "웜톤": [
        ((212, 175, 55), "소프트골드"),
        ((240, 210, 170), "웜베이지"),
        ((230, 190, 120), "허니베이지"),
    ],
    "쿨톤": [
        ((196, 196, 204), "소프트실버"),
        ((210, 215, 230), "쿨그레이"),
        ((220, 225, 235), "아이스그레이"),
    ],
}

# 시즌별 폴백 팔레트 (AI 팔레트 생성 실패 시에만 사용)
_FALLBACK_PALETTE = {
    "봄 웜톤": {
        "best": [
            {"hex": "#FF7F50", "name": "코랄"},
            {"hex": "#FFDAB9", "name": "피치"},
            {"hex": "#FFDF80", "name": "버터옐로우"},
            {"hex": "#FFB347", "name": "살구"},
        ],
        "worst": [
            {"hex": "#000000", "name": "블랙"},
            {"hex": "#1C1C1C", "name": "차콜"},
            {"hex": "#2F3A56", "name": "콜드네이비"},
        ],
    },
    "여름 쿨톤": {
        "best": [
            {"hex": "#EBBCC8", "name": "더스티로즈"},
            {"hex": "#E6E6FA", "name": "라벤더"},
            {"hex": "#B0C4DE", "name": "소프트블루"},
            {"hex": "#D8BFD8", "name": "소프트모브"},
        ],
        "worst": [
            {"hex": "#FF4500", "name": "오렌지레드"},
            {"hex": "#FF6600", "name": "비비드오렌지"},
            {"hex": "#8B4513", "name": "다크브라운"},
        ],
    },
    "가을 웜톤": {
        "best": [
            {"hex": "#CD853F", "name": "카멜"},
            {"hex": "#6B8E23", "name": "올리브"},
            {"hex": "#D2691E", "name": "테라코타"},
            {"hex": "#A07846", "name": "브론즈브라운"},
        ],
        "worst": [
            {"hex": "#FF69B4", "name": "핫핑크"},
            {"hex": "#00FFFF", "name": "시안"},
            {"hex": "#E6E6FA", "name": "라벤더"},
        ],
    },
    "겨울 쿨톤": {
        "best": [
            {"hex": "#4169E1", "name": "로얄블루"},
            {"hex": "#DC143C", "name": "체리레드"},
            {"hex": "#BA55D3", "name": "크리스탈퍼플"},
            {"hex": "#F5F5F5", "name": "쿨화이트"},
        ],
        "worst": [
            {"hex": "#F5DEB3", "name": "휘트베이지"},
            {"hex": "#FFDAB9", "name": "피치"},
            {"hex": "#DAA520", "name": "골든로드"},
        ],
    },
}


# ── 톤 분석 프롬프트 (system_instruction + 사용자 프롬프트 분리로 캐시 가능) ──

_TONE_SYSTEM_INSTRUCTION = """당신은 퍼스널 컬러 드레이핑 전문가입니다.

공통 판단 원칙
- 색 자체의 예쁨이 아니라, 색이 얼굴(피부·윤곽)을 더 깨끗하고 조화롭게 살리는지를 봅니다.
- 1장만 보고 단정하지 말고, 같은 계열 다수에서 일관되게 반복되는 패턴을 따릅니다.
- 조명·필터·메이크업의 영향을 감안하고, 차이가 작으면 억지로 단정하지 말고 "불확실"을 사용합니다.
- 출력은 설명 없이 JSON만 반환합니다.

평가 축: 피부 맑음·화사함, 다크서클·붉은기·잡티 완화, 얼굴 윤곽 선명도, 색-얼굴 조화.

Confidence 규칙: 두 후보 점수 차 ≥3 "높음", 2 "보통", ≤1 "낮음"."""


_STEP1_PROMPT = """입력: 원본 얼굴 1장 + 웜 계열 드레이프 3장 + 쿨 계열 드레이프 3장.

Task 1) 사진 품질 6축 1~5점 평가
- lighting (조명 균일·자연광), obscuration (가림 적음), makeup (가벼움),
  resolution (피부 결 비교 가능), skinSample (이마·볼·턱 노출), background (반사 적음).

Task 2) 웜3장군 vs 쿨3장군을 종합 비교해 어느 계열이 얼굴을 더 살리는지 판단
- warmScore, coolScore 각 1~10점.
- 차이 ≤1: undertone="불확실". 사진 품질이 너무 낮아 비교 자체가 어려움: "판별불가".

반례 가드
- 웜 드레이프에서 누렇게 뜨고 쿨에서 맑아 보이면 → 쿨톤. (반대도 마찬가지)
- 4장 중 1장만 좋아 보이고 나머지는 비슷 → "불확실".

출력 JSON 형식:
{
  "qualityScores": {
    "lighting":    {"score": 1-5, "reason": "한 줄"},
    "obscuration": {"score": 1-5, "reason": "한 줄"},
    "makeup":      {"score": 1-5, "reason": "한 줄"},
    "resolution":  {"score": 1-5, "reason": "한 줄"},
    "skinSample":  {"score": 1-5, "reason": "한 줄"},
    "background":  {"score": 1-5, "reason": "한 줄"}
  },
  "undertone": "웜톤" | "쿨톤" | "불확실" | "판별불가",
  "warmScore": 1-10,
  "coolScore": 1-10,
  "confidence": "높음" | "보통" | "낮음",
  "reason": "드레이핑 근거 1~2문장"
}"""


def _step2_prompt(undertone: str, season_a: str, season_b: str, warm_score: int, cool_score: int) -> str:
    return f"""1단계 결과: undertone={undertone} (warmScore={warm_score}, coolScore={cool_score}).
입력: 원본 얼굴 + {season_a} 드레이프 4장 + {season_b} 드레이프 4장.

Task 1) 4장씩 종합 비교해 어느 시즌이 얼굴을 더 살리는지 판단.

Task 2) 결정된 시즌과 원본 얼굴을 함께 보고, **이 사람에게 맞춤 컬러 팔레트**를 생성.
- best 8개, worst 4개. 각 항목은 {{"hex":"#RRGGBB","name":"한국어 색이름","reason":"왜 이 사람에게 (안)어울리는지 1줄"}}.
- 시즌 일반 색이 아니라 이 사람의 피부 명도·채도·웜쿨 강도까지 반영해 다양하게 분포시킬 것.
- 같은 시즌이라도 사람마다 결과가 달라야 함.
- season이 "불확실"이면 personalizedPalette.best/worst를 각각 빈 배열로 둘 것.

반례 가드: 4장 중 1장만 좋아 보이고 나머지는 비슷 → "불확실"로.

출력 JSON 형식:
{{
  "scores": {{
    "{season_a}": {{"score": 1-10, "reason": "4장 종합 평가 1줄"}},
    "{season_b}": {{"score": 1-10, "reason": "4장 종합 평가 1줄"}}
  }},
  "season": "{season_a}" | "{season_b}" | "불확실",
  "brightness": "라이트" | "딥" | "불확실",
  "saturation": "클리어" | "소프트" | "불확실",
  "confidence": "높음" | "보통" | "낮음",
  "description": "왜 이 시즌인지 2~3문장",
  "personalizedPalette": {{
    "best": [{{"hex":"#RRGGBB","name":"...","reason":"..."}}, ... 총 8개],
    "worst": [{{"hex":"#RRGGBB","name":"...","reason":"..."}}, ... 총 4개]
  }}
}}"""


def _palette_hexes(items) -> list[str]:
    """팔레트 항목 리스트에서 헥스 코드만 추출 (구버전 string[] 형태도 지원)."""
    out = []
    if not isinstance(items, list):
        return out
    for it in items:
        if isinstance(it, dict):
            h = str(it.get("hex", "")).strip()
        elif isinstance(it, str):
            h = it.strip()
        else:
            continue
        if h.startswith("#") and len(h) == 7:
            out.append(h.upper())
    return out


def _palette_names(items) -> list[str]:
    """팔레트 항목 리스트에서 색상 이름만 추출 (이름 없으면 헥스 코드)."""
    out = []
    if not isinstance(items, list):
        return out
    for it in items:
        if isinstance(it, dict):
            name = str(it.get("name", "")).strip() or str(it.get("hex", "")).strip()
        elif isinstance(it, str):
            name = it.strip()
        else:
            continue
        if name:
            out.append(name)
    return out


def _normalize_palette_items(items, max_count: int) -> list[dict]:
    """AI가 반환한 팔레트 항목을 정규화 (hex/name/reason 키 존재 보장)."""
    out = []
    if not isinstance(items, list):
        return out
    for it in items[:max_count]:
        if not isinstance(it, dict):
            continue
        hex_val = str(it.get("hex", "")).strip()
        if not hex_val.startswith("#") or len(hex_val) != 7:
            continue
        out.append({
            "hex": hex_val.upper(),
            "name": str(it.get("name", "")).strip(),
            "reason": str(it.get("reason", "")).strip(),
        })
    return out


# Step 2 drapes: season-specific colors (3 per season)
SEASON_DRAPES = {
    "봄 웜톤": [
        ((255, 127, 80), "코랄"),
        ((255, 218, 185), "피치"),
        ((255, 223, 128), "버터옐로우"),
        ((255, 179, 71), "살구"),
    ],
    "여름 쿨톤": [
        ((235, 188, 200), "더스티로즈"),
        ((230, 230, 250), "라벤더"),
        ((176, 196, 222), "소프트블루"),
        ((216, 191, 216), "소프트모브"),
    ],
    "가을 웜톤": [
        ((205, 133, 63), "카멜"),
        ((107, 142, 35), "올리브"),
        ((210, 105, 30), "테라코타"),
        ((160, 120, 70), "브론즈브라운"),
    ],
    "겨울 쿨톤": [
        ((65, 105, 225), "로얄블루"),
        ((220, 20, 60), "체리레드"),
        ((186, 85, 211), "크리스탈퍼플"),
        ((245, 245, 245), "쿨화이트"),
    ],
}


def _create_drape_image(img: Image.Image, color_rgb: tuple) -> bytes:
    """Overlay a colored drape on the lower portion of the face image (fast)."""
    base = img.copy().convert("RGBA")
    w, h = base.size

    drape_top = int(h * 0.55)
    drape_h = h - drape_top

    # Solid color band
    solid = Image.new("RGBA", (w, drape_h), (*color_rgb, 220))

    # Gradient fade at top edge
    fade_h = min(int(h * 0.08), drape_h)
    for row in range(fade_h):
        alpha = int(220 * row / fade_h)
        fade_strip = Image.new("RGBA", (w, 1), (*color_rgb, alpha))
        solid.paste(fade_strip, (0, row))

    base.paste(solid, (0, drape_top), solid)

    result = base.convert("RGB")
    buf = BytesIO()
    result.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def analyze_tone(image_base64: str) -> dict:
    """Analyze personal tone using 2-step professional draping method."""
    resized = resize_image_base64(image_base64)
    img_bytes = base64.b64decode(resized)
    img = Image.open(BytesIO(img_bytes))

    # ── Step 0: Face check ──
    face_check_prompt = """이미지에 사람의 얼굴이 있는지 확인하세요.
얼굴이 없으면: {"error": true, "message": "얼굴 사진을 업로드해주세요."}
얼굴이 있으면: {"error": false}"""

    face_res = _get_client().models.generate_content(
        model=MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    types.Part.from_text(text=face_check_prompt),
                ],
            )
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=200,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            response_mime_type="application/json",
        ),
    )

    face_result = _parse_json_response(face_res.text)
    if face_result and face_result.get("error"):
        return face_result

    # ── Step 1: Gold vs Silver → Warm or Cool ──
    step1_parts = [
        types.Part.from_text(text="[원본 사진]:"),
        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
    ]

    for tone_name, colors in UNDERTONE_DRAPES.items():
        group_label = "웜 계열" if tone_name == "웜톤" else "쿨 계열"
        total = len(colors)

        for idx, (rgb, color_label) in enumerate(colors, start=1):
            d_bytes = _create_drape_image(img, rgb)
            step1_parts.append(
                types.Part.from_text(
                    text=f"[{group_label} 드레이프 {idx}/{total} - {color_label}]:"
                )
            )
            step1_parts.append(
                types.Part.from_bytes(data=d_bytes, mime_type="image/jpeg")
            )
    step1_parts.append(types.Part.from_text(text=_STEP1_PROMPT))

    step1_res = _get_client().models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=step1_parts)],
        config=types.GenerateContentConfig(
            system_instruction=_TONE_SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=1500,
            thinking_config=types.ThinkingConfig(thinking_budget=1024),
            response_mime_type="application/json",
        ),
    )

    step1_result = _parse_json_response(step1_res.text)
    if step1_result is None:
        return {"error": True, "message": "1단계 분석에 실패했습니다. 다시 시도해주세요."}

    undertone = step1_result.get("undertone")
    quality_scores = step1_result.get("qualityScores", {})

    # ── Step 2: Season draping within the determined undertone ──
    if undertone == "웜톤":
        candidates = ["봄 웜톤", "가을 웜톤"]
        other_candidates = ["여름 쿨톤", "겨울 쿨톤"]
    elif undertone == "쿨톤":
        candidates = ["여름 쿨톤", "겨울 쿨톤"]
        other_candidates = ["봄 웜톤", "가을 웜톤"]
    else:
        return {
            "error": False,
            "season": None,
            "undertone": undertone,
            "brightness": "불확실",
            "saturation": "불확실",
            "confidence": step1_result.get("confidence", "낮음"),
            "description": step1_result.get("reason", "언더톤 판별이 불확실해 시즌 분석을 진행하지 않았습니다."),
            "bestColors": [],
            "worstColors": [],
            "scores": {},
            "qualityScores": quality_scores,
            "drapeImages": {},
            "undertoneTest": {
                "warmScore": step1_result.get("warmScore", 5),
                "coolScore": step1_result.get("coolScore", 5),
                "reason": step1_result.get("reason", ""),
        },
    }

    season_a, season_b = candidates

    step2_parts = [
        types.Part.from_text(text="[원본 사진]:"),
        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
    ]

    drape_b64 = {}
    for season in candidates:
        colors = SEASON_DRAPES[season]
        total = len(colors)

        for idx, (rgb, color_label) in enumerate(colors, start=1):
            d_bytes = _create_drape_image(img, rgb)
            step2_parts.append(
                types.Part.from_text(text=f"[{season} 드레이프 {idx}/{total} - {color_label}]:")
            )
            step2_parts.append(
                types.Part.from_bytes(data=d_bytes, mime_type="image/jpeg")
            )

        # 프론트 표시용 대표 드레이프
        drape_b64[season] = base64.b64encode(
            _create_drape_image(img, colors[0][0])
        ).decode()

    for season in other_candidates:
        colors = SEASON_DRAPES[season]
        drape_b64[season] = base64.b64encode(
            _create_drape_image(img, colors[0][0])
        ).decode()

    season_a, season_b = candidates
    step2_parts.append(
        types.Part.from_text(
            text=_step2_prompt(
                undertone=undertone,
                season_a=season_a,
                season_b=season_b,
                warm_score=step1_result.get("warmScore", 5),
                cool_score=step1_result.get("coolScore", 5),
            )
        )
    )

    step2_res = _get_client().models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=step2_parts)],
        config=types.GenerateContentConfig(
            system_instruction=_TONE_SYSTEM_INSTRUCTION,
            temperature=0.2,
            max_output_tokens=3000,
            thinking_config=types.ThinkingConfig(thinking_budget=1024),
            response_mime_type="application/json",
        ),
    )

    step2_result = _parse_json_response(step2_res.text)
    if step2_result is None:
        return {"error": True, "message": "2단계 분석에 실패했습니다. 다시 시도해주세요."}

    scores = step2_result.get("scores", {})
    a_score = scores.get(season_a, {}).get("score", 0)
    b_score = scores.get(season_b, {}).get("score", 0)

    # 점수 차 기반 보정
    if abs(a_score - b_score) <= 1:
        final_season = None
        final_brightness = "불확실"
        final_saturation = "불확실"
        final_confidence = "낮음"
    else:
        final_season = step2_result.get("season", season_a)
        final_brightness = step2_result.get("brightness", "불확실")
        final_saturation = step2_result.get("saturation", "불확실")
        final_confidence = step2_result.get("confidence", "보통")

    # AI가 생성한 개인 맞춤 팔레트 우선, 실패 시 시즌별 폴백 사용
    palette = step2_result.get("personalizedPalette", {}) or {}
    best_colors = _normalize_palette_items(palette.get("best"), max_count=8)
    worst_colors = _normalize_palette_items(palette.get("worst"), max_count=4)

    if final_season and (not best_colors or not worst_colors):
        fallback = _FALLBACK_PALETTE.get(final_season, {"best": [], "worst": []})
        if not best_colors:
            best_colors = [{**c, "reason": ""} for c in fallback.get("best", [])]
        if not worst_colors:
            worst_colors = [{**c, "reason": ""} for c in fallback.get("worst", [])]

    excluded_seasons = {
        other_season: {
            "reason": f"1단계에서 {undertone}으로 판별되어 2단계 비교 대상에서 제외"
        }
        for other_season in other_candidates
    }

    result = {
        "season": final_season,
        "undertone": undertone,
        "brightness": final_brightness,
        "saturation": final_saturation,
        "confidence": final_confidence,
        "description": step2_result.get("description", ""),
        "bestColors": best_colors,
        "worstColors": worst_colors,
        "scores": scores,
        "excludedSeasons": excluded_seasons,
        "qualityScores": quality_scores,
        "drapeImages": drape_b64,
        "undertoneTest": {
            "warmScore": step1_result.get("warmScore", 5),
            "coolScore": step1_result.get("coolScore", 5),
            "reason": step1_result.get("reason", ""),
        },
    }

    return result


# =========================================================
# OpenCV + AI 하이브리드 옷 궁합 분석
# =========================================================

# 카테고리별 얼굴 근접도 가중치
_CATEGORY_WEIGHT = {
    "상의": 1.0, "아우터": 0.9, "원피스": 1.0,
    "하의": 0.7, "신발": 0.5, "악세서리": 0.4, "기타": 0.5,
}

# 색상 이름 팔레트 (RGB)
_COLOR_PALETTE = [
    ("블랙", (0, 0, 0)), ("화이트", (255, 255, 255)), ("그레이", (128, 128, 128)),
    ("네이비", (25, 35, 80)), ("블루", (60, 110, 220)), ("스카이블루", (135, 206, 235)),
    ("라벤더", (200, 170, 230)), ("퍼플", (128, 0, 128)),
    ("핑크", (255, 182, 193)), ("로즈핑크", (255, 150, 160)), ("핫핑크", (255, 105, 180)),
    ("살몬핑크", (250, 128, 114)), ("더스티핑크", (210, 150, 150)), ("라이트핑크", (255, 200, 200)),
    ("레드", (220, 20, 60)), ("버건디", (128, 0, 32)),
    ("코랄", (255, 153, 102)), ("오렌지", (255, 140, 0)),
    ("머스타드", (218, 165, 32)), ("옐로우", (255, 235, 120)),
    ("아이보리", (255, 245, 220)), ("베이지", (222, 200, 160)),
    ("카멜", (193, 154, 107)), ("브라운", (139, 69, 19)),
    ("카키", (107, 142, 35)), ("올리브", (128, 128, 0)),
    ("민트", (152, 255, 152)), ("그린", (34, 139, 34)), ("틸", (0, 128, 128)),
]

# 카테고리별 ROI (y_start%, y_end%, x_start%, x_end%)
_CATEGORY_ROI = {
    "상의": (0.05, 0.60, 0.10, 0.90),
    "아우터": (0.05, 0.75, 0.08, 0.92),
    "원피스": (0.05, 0.90, 0.12, 0.88),
    "하의": (0.40, 0.95, 0.10, 0.90),
    "신발": (0.55, 1.00, 0.05, 0.95),
    "악세서리": (0.15, 0.85, 0.15, 0.85),
    "기타": (0.08, 0.92, 0.08, 0.92),
}

# ── CIELAB 헬퍼 ──

def _rgb_to_lab(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """RGB -> CIELAB (정규화된 L*a*b* 스케일)"""
    # float32 입력이면 OpenCV가 표준 스케일(L 0~100, a·b 실수)로 바로 준다 — 8비트 반올림 오차 없음
    pixel = np.array([[[rgb[0], rgb[1], rgb[2]]]], dtype=np.float32) / 255.0
    lab = cv2.cvtColor(pixel, cv2.COLOR_RGB2Lab)[0][0]
    return float(lab[0]), float(lab[1]), float(lab[2])


def _lab_to_rgb(lab: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """CIELAB → RGB (화면에 못 그리는 색은 가장자리로 자른다)."""
    pixel = np.array([[list(lab)]], dtype=np.float32)
    rgb = np.clip(cv2.cvtColor(pixel, cv2.COLOR_Lab2RGB)[0][0], 0, 1)
    return tuple(int(round(float(c) * 255)) for c in rgb)  # type: ignore[return-value]


def _delta_e2000(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    """CIEDE2000 — 사람 눈의 색 차이에 더 가깝게 보정한 색차 (CIE76은 밝은 색·선명한 색에서 차이를 과장한다).
    대략 2 이하 = 구분 어려움, 6 이하 = 같은 색으로 봄, 15 이상 = 다른 색."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    cbar = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(cbar ** 7 / (cbar ** 7 + 25 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    dlp, dcp = L2 - L1, c2p - c1p
    if c1p * c2p == 0:
        dhp, hbar = 0.0, h1p + h2p
    else:
        dh = h2p - h1p
        dhp = dh - 360 if dh > 180 else dh + 360 if dh < -180 else dh
        s = h1p + h2p
        hbar = s / 2 if abs(h1p - h2p) <= 180 else (s + 360) / 2 if s < 360 else (s - 360) / 2
    dHp = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(dhp / 2))
    lbar, cbarp = (L1 + L2) / 2, (c1p + c2p) / 2
    t = (1 - 0.17 * math.cos(math.radians(hbar - 30)) + 0.24 * math.cos(math.radians(2 * hbar))
         + 0.32 * math.cos(math.radians(3 * hbar + 6)) - 0.20 * math.cos(math.radians(4 * hbar - 63)))
    sl = 1 + 0.015 * (lbar - 50) ** 2 / math.sqrt(20 + (lbar - 50) ** 2)
    sc = 1 + 0.045 * cbarp
    sh = 1 + 0.015 * cbarp * t
    rt = -math.sin(math.radians(60 * math.exp(-(((hbar - 275) / 25) ** 2)))) * 2 * math.sqrt(cbarp ** 7 / (cbarp ** 7 + 25 ** 7))
    return math.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dHp / sh) ** 2 + rt * (dcp / sc) * (dHp / sh))


def _delta_e(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    """CIE76 Delta-E (CIELAB 유클리드 거리)"""
    l1, a1, b1 = _rgb_to_lab(rgb1)
    l2, a2, b2 = _rgb_to_lab(rgb2)
    return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


# 사전 계산된 LAB 팔레트 (색 매칭 가속)
_COLOR_PALETTE_LAB = [(name, _rgb_to_lab(rgb)) for name, rgb in _COLOR_PALETTE]


def _is_skin_color(rgb: Tuple[int, int, int]) -> bool:
    """HSV + YCrCb 듀얼 체크로 피부색 판별"""
    pixel_bgr = np.array([[[rgb[2], rgb[1], rgb[0]]]], dtype=np.uint8)
    # HSV 체크
    hsv = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])
    hsv_ok = (0 <= h <= 25) and (20 <= s <= 180) and (80 <= v <= 255)
    # YCrCb 체크
    ycrcb = cv2.cvtColor(pixel_bgr, cv2.COLOR_BGR2YCrCb)[0][0]
    cr, cb = float(ycrcb[1]), float(ycrcb[2])
    ycrcb_ok = (133 <= cr <= 173) and (77 <= cb <= 127)
    return hsv_ok and ycrcb_ok


def _strip_b64_header(data: str) -> str:
    if "," in data and data.strip().startswith("data:"):
        return data.split(",", 1)[1]
    return data


def _b64_to_bgr(image_base64: str) -> np.ndarray:
    raw = base64.b64decode(_strip_b64_header(image_base64))
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("이미지 디코딩 실패")
    return img


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#").upper()
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _nearest_color_name(rgb: Tuple[int, int, int]) -> str:
    """LAB Delta-E 기반 가장 가까운 색상명 매칭"""
    lab = _rgb_to_lab(rgb)
    best_name, best_d = "기타", float("inf")
    for name, ref_lab in _COLOR_PALETTE_LAB:
        d = math.sqrt((lab[0] - ref_lab[0]) ** 2 + (lab[1] - ref_lab[1]) ** 2 + (lab[2] - ref_lab[2]) ** 2)
        if d < best_d:
            best_d, best_name = d, name
    return best_name


def _classify_value(v: float) -> str:
    if v >= 190: return "light"
    if v <= 90: return "deep"
    return "mid"


def _classify_chroma(s: float) -> str:
    return "clear" if s >= 145 else "soft"


def _classify_undertone(h: float, rgb: Tuple[int, int, int]) -> str:
    """OpenCV HSV hue(0-179) 기반 언더톤 분류 — 완화된 버전"""
    if max(rgb) - min(rgb) < 18:
        return "neutral"
    # 0-25: 레드~오렌지~옐로우 (warm)
    # 26-44: 옐로우그린 (warm)
    # 45-49: 그린 경계 (neutral)
    # 50-135: 그린~시안~블루~바이올렛 (cool)
    # 136-164: 바이올렛~마젠타 경계 (neutral — 이전에 warm으로 잘못 분류됨)
    # 165-179: 딥 레드/마젠타 (warm)
    if (0 <= h <= 25) or (165 <= h <= 179):
        return "warm"
    if 26 <= h <= 44:
        return "warm"
    if 50 <= h <= 135:
        return "cool"
    return "neutral"


# ── OpenCV 색상 특징 추출 ──

def _extract_color_features(image_base64: str, category: str = "") -> Dict[str, Any]:
    """카테고리 기반 ROI + GrabCut + KMeans + 피부색 필터 + 가중 평균 대표색"""
    img = _b64_to_bgr(image_base64)
    h, w = img.shape[:2]

    # ── 1) 카테고리별 ROI 크롭 ──
    roi = _CATEGORY_ROI.get(category, (0.08, 0.92, 0.08, 0.92))
    y1, y2 = int(h * roi[0]), int(h * roi[1])
    x1, x2 = int(w * roi[2]), int(w * roi[3])
    cropped = img[y1:y2, x1:x2]

    # ── 2) GrabCut 전경 분리 ──
    ch2, cw2 = cropped.shape[:2]
    mask = np.zeros((ch2, cw2), np.uint8)
    rect = (max(1, int(cw2 * 0.06)), max(1, int(ch2 * 0.06)),
            max(2, int(cw2 * 0.88)), max(2, int(ch2 * 0.88)))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cropped, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype("uint8")
    except Exception:
        fg_mask = np.zeros((ch2, cw2), dtype=np.uint8)
        cv2.ellipse(fg_mask, (cw2 // 2, ch2 // 2), (int(cw2 * 0.35), int(ch2 * 0.4)), 0, 0, 360, 1, -1)

    # ── 3) KMeans 클러스터링 (5~7개) ──
    pixels = cropped[fg_mask > 0] if np.any(fg_mask > 0) else cropped.reshape(-1, 3)
    if len(pixels) < 20:
        pixels = cropped.reshape(-1, 3)
    pixels = np.float32(pixels)
    n_clusters = min(7, max(3, len(pixels) // 10))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 0.1)
    cv2.setRNGSeed(0)  # 같은 사진 → 같은 대표색 (KMeans 초기값이 전역 난수에 따라 바뀌지 않게)
    _, labels, centers = cv2.kmeans(pixels, n_clusters, None, criteria, 8, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=n_clusters)
    total_px = float(counts.sum())

    # ── 4) 클러스터별 RGB + 비중 계산 ──
    clusters = []
    for i in range(n_clusters):
        bgr = tuple(map(int, centers[i]))
        rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        weight = counts[i] / total_px
        clusters.append((rgb, weight))
    clusters.sort(key=lambda x: -x[1])  # 비중 내림차순

    # ── 5) 필터링: 피부색 / 너무 어두움 / 너무 밝음 / 무채색 제거 ──
    def _is_valid_clothing(rgb: Tuple[int, int, int]) -> bool:
        r, g, b = rgb
        brightness = (r + g + b) / 3.0
        diff = max(r, g, b) - min(r, g, b)
        # 너무 어둡거나 밝은 클러스터 제외 (순수 검/흰)
        if brightness < 25 or brightness > 245:
            return False
        # 피부색 제외
        if _is_skin_color(rgb):
            return False
        return True

    def _is_chromatic(rgb: Tuple[int, int, int]) -> bool:
        r, g, b = rgb
        diff = max(r, g, b) - min(r, g, b)
        brightness = (r + g + b) / 3.0
        if brightness < 30 or brightness > 240:
            return diff > 30
        return diff > 25

    valid = [(rgb, w) for rgb, w in clusters if _is_valid_clothing(rgb)]
    if not valid:
        valid = clusters  # 폴백: 필터링 결과 없으면 전체 사용

    # ── 6) 가중 평균 대표색 (상위 2~3개 클러스터) ──
    top_n = valid[:3]
    total_w = sum(w for _, w in top_n)
    if total_w > 0:
        avg_r = sum(rgb[0] * w for rgb, w in top_n) / total_w
        avg_g = sum(rgb[1] * w for rgb, w in top_n) / total_w
        avg_b = sum(rgb[2] * w for rgb, w in top_n) / total_w
        weighted_rgb = (int(round(avg_r)), int(round(avg_g)), int(round(avg_b)))
    else:
        weighted_rgb = clusters[0][0]

    # 대표 색상명은 가중 평균에서, secondary는 두 번째 클러스터에서
    dominant = weighted_rgb
    secondary = valid[1][0] if len(valid) > 1 else valid[0][0]

    # 유채색/무채색 구분 — 무채색이면 그대로 사용 (블랙, 그레이, 화이트 옷도 있으므로)
    if not _is_chromatic(dominant):
        # 무채색 옷: 가장 큰 클러스터를 그대로 사용
        dominant = clusters[0][0]

    # ── 7) HSV 통계 ──
    dom_bgr = np.array([[[dominant[2], dominant[1], dominant[0]]]], dtype=np.uint8)
    dom_hsv = cv2.cvtColor(dom_bgr, cv2.COLOR_BGR2HSV)[0][0]
    avg_h, avg_s, avg_v = float(dom_hsv[0]), float(dom_hsv[1]), float(dom_hsv[2])

    return {
        "dominantColor": _nearest_color_name(dominant),
        "dominantHex": _rgb_to_hex(dominant),
        "secondaryColor": _nearest_color_name(secondary),
        "secondaryHex": _rgb_to_hex(secondary),
        "value": _classify_value(avg_v),
        "chroma": _classify_chroma(avg_s),
        "undertoneHint": _classify_undertone(avg_h, dominant),
    }


# ── 코드 기반 적합도 점수 ──

def _min_color_dist(target_hex: str, candidates: List[str]) -> Optional[float]:
    """Delta-E(LAB) 기반 최소 색상 거리"""
    if not candidates:
        return None
    target_rgb = _hex_to_rgb(target_hex)
    dists = []
    for c in candidates:
        try:
            cand_rgb = _hex_to_rgb(c)
            dists.append(_delta_e(target_rgb, cand_rgb))
        except Exception:
            continue
    return min(dists) if dists else None


# ── 퍼스널 톤 궁합 점수 ──
# 옷 색을 숫자 세 개로 잰다: 온도감(-1 차가움 ~ +1 따뜻함), 밝기(CIELAB L* 0~100), 선명도(C* 채도).
# 내 톤은 축마다 '잘 받는 범위'를 갖고, 옷 색이 범위 안이면 +, 벗어난 만큼 - 를 받는다.
# 여기에 내 베스트/워스트 팔레트와의 거리(CIEDE2000)를 더한다. 항목별 점수는 화면에 그대로 보여준다.
# (퍼스널 컬러 이론을 단순화한 규칙이다 — 과학적 진단이 아니라, 같은 입력에 같은 근거로 판단하기 위한 기준)

# LAB 색상각 → 온도감. 빨강은 푸른 쪽(라즈베리)이 쿨, 주황 쪽(코랄)이 웜. 노랑~주황이 가장 따뜻하고 파랑이 가장 차갑다.
_WARMTH_ANCHORS = [
    (0, -0.4), (20, -0.1), (35, 0.4), (55, 0.9), (75, 1.0), (95, 0.8), (115, 0.4),
    (140, 0.0), (180, -0.6), (230, -1.0), (280, -1.0), (310, -0.8), (340, -0.6), (360, -0.4),
]
_NEUTRAL_WARMTH = 0.25  # 온도감이 이보다 약하면 중립 (흰·검·회색, 아주 연한 색)


def _hue_warmth(h: float) -> float:
    for (h0, w0), (h1, w1) in zip(_WARMTH_ANCHORS, _WARMTH_ANCHORS[1:]):
        if h0 <= h <= h1:
            return w0 + (w1 - w0) * (h - h0) / (h1 - h0)
    return 0.0


def _color_metrics(rgb: Tuple[int, int, int]) -> Dict[str, float]:
    """옷 색 하나를 온도감·밝기·선명도 숫자로."""
    L, a, b = _rgb_to_lab(rgb)
    C = math.hypot(a, b)
    h = math.degrees(math.atan2(b, a)) % 360
    warmth = _hue_warmth(h) * min(1.0, C / 18.0)  # 채도가 낮을수록 온도감이 약해진다
    return {"L": round(L, 1), "C": round(C, 1), "h": round(h, 1), "warmth": round(warmth, 2)}


# 시즌별 잘 받는 범위 — 밝기 L*, 선명도 C*. 톤 분석에서 밝기·선명도를 따로 판정했으면 그 값이 우선한다.
_SEASON_PROFILE = {
    "봄": {"temp": 1, "L": (60, 93), "C": (30, 80)},
    "여름": {"temp": -1, "L": (60, 93), "C": (4, 32)},
    "가을": {"temp": 1, "L": (25, 62), "C": (12, 50)},
    "겨울": {"temp": -1, "L": (8, 50), "C": (30, 90), "contrast": True},  # 검정·순백 같은 강한 대비도 소화
}
_BRIGHT_RANGE = {"라이트": (58, 93), "딥": (18, 62), "light": (58, 93), "mid": (40, 75), "deep": (18, 62)}
_SAT_RANGE = {"클리어": (30, 90), "소프트": (4, 32), "clear": (30, 90), "soft": (4, 32)}
_NEAR_FACE = {"상의", "원피스", "아우터"}

# 점수 배분 (기본 50점에서 시작)
_PTS_TEMP = 22      # 온도감이 완전히 같은 방향 +22 / 반대 -22
_PTS_L = 12         # 밝기 범위 안 +12, 25 이상 벗어나면 -12
_PTS_C = 10         # 선명도 범위 안 +10, 20 이상 벗어나면 -10
_PTS_BEST = 25      # 베스트 컬러와 거의 같은 색 +25
_PTS_WORST = 35     # 워스트 컬러와 거의 같은 색 -35
_NEAR_PALETTE = 15.0  # CIEDE2000 이 미만이면 '비슷한 색'
_SAME_PALETTE = 6.0   # 이 이하면 '같은 색'으로 보고 가감점을 다 준다


def _tone_profile(user_tone: Dict) -> Dict[str, Any]:
    season = str(user_tone.get("season", "") or "")
    base = next((p for k, p in _SEASON_PROFILE.items() if k in season), {})
    temp = {"웜톤": 1, "쿨톤": -1, "warm": 1, "cool": -1}.get(user_tone.get("undertone", ""), base.get("temp", 0))
    L = _BRIGHT_RANGE.get(user_tone.get("brightness", "")) or _BRIGHT_RANGE.get(user_tone.get("value", "")) or base.get("L") or (35, 85)
    C = _SAT_RANGE.get(user_tone.get("saturation", "")) or _SAT_RANGE.get(user_tone.get("chroma", "")) or base.get("C") or (8, 50)
    return {"temp": temp, "L": L, "C": C, "contrast": bool(base.get("contrast"))}


def _gap(x: float, rng: Tuple[float, float]) -> float:
    """범위 밖으로 벗어난 양 (아래면 음수, 위면 양수, 안이면 0)."""
    lo, hi = rng
    return x - lo if x < lo else x - hi if x > hi else 0.0


def _nearest_palette(item_hex: str, items) -> Optional[Dict[str, Any]]:
    """팔레트에서 옷 색과 가장 가까운 색 (이름·헥스·CIEDE2000 거리)."""
    item_lab = _rgb_to_lab(_hex_to_rgb(item_hex))
    best = None
    for it in items or []:
        h = (it.get("hex") if isinstance(it, dict) else it) or ""
        h = str(h).strip().upper()
        if not _HEX_RE.match(h):
            continue
        name = (str(it.get("name", "")).strip() if isinstance(it, dict) else "") or _nearest_color_name(_hex_to_rgb(h))
        d = _delta_e2000(item_lab, _rgb_to_lab(_hex_to_rgb(h)))
        if best is None or d < best["deltaE"]:
            best = {"name": name, "hex": h, "deltaE": round(d, 1)}
    return best


def _fit_breakdown(rgb: Tuple[int, int, int], category: str, user_tone: Dict) -> Dict[str, Any]:
    """항목별 가감점과 판정. _score_fit·_tone_compare가 같은 계산을 쓴다."""
    prof = _tone_profile(user_tone)
    m = _color_metrics(rgb)
    weight = _CATEGORY_WEIGHT.get(category, 0.5)
    item_hex = _rgb_to_hex(rgb)
    achromatic_extreme = m["C"] < 10 and (m["L"] >= 90 or m["L"] <= 25)

    # 1) 온도감
    w = m["warmth"]
    if prof["temp"] == 0 or abs(w) < _NEUTRAL_WARMTH:
        temp_pts, temp_match, temp_tag = 4.0, "neutral", "중립 계열"
    else:
        k = w * prof["temp"]
        temp_pts = _PTS_TEMP * k
        temp_match, temp_tag = ("good", "언더톤 조화") if k > 0 else ("bad", "언더톤 불일치")

    # 2) 밝기 / 3) 선명도 — 겨울은 검정·순백 같은 무채색 대비색도 범위 안으로 본다
    gL = 0.0 if (prof["contrast"] and achromatic_extreme) else _gap(m["L"], prof["L"])
    gC = 0.0 if (prof["contrast"] and achromatic_extreme) else _gap(m["C"], prof["C"])
    L_pts = _PTS_L - 2 * _PTS_L * min(1.0, abs(gL) / 25)
    C_pts = _PTS_C - 2 * _PTS_C * min(1.0, abs(gC) / 20)
    # 범위를 조금 벗어나 가점이 줄기만 하면 '무난', 감점으로 넘어가면 '다름' — 판정과 점수 부호가 항상 같다
    L_match = "good" if gL == 0 else "neutral" if L_pts > -1 else "bad"
    C_match = "good" if gC == 0 else "neutral" if C_pts > -1 else "bad"

    # 4) 내 팔레트와의 거리 — 워스트와 닮았으면 베스트와 닮았어도 감점이 우선 (사면 후회할 쪽을 막는다)
    nb = _nearest_palette(item_hex, user_tone.get("bestColors", []))
    nw = _nearest_palette(item_hex, user_tone.get("worstColors", []))
    closeness = lambda d: min(1.0, (_NEAR_PALETTE - d) / (_NEAR_PALETTE - _SAME_PALETTE))  # noqa: E731
    pal_pts, pal_tag = 0.0, None
    if nw and nw["deltaE"] < _NEAR_PALETTE:
        pal_pts, pal_tag = -_PTS_WORST * closeness(nw["deltaE"]), "피해야 할 색상과 유사"
    elif nb and nb["deltaE"] < _NEAR_PALETTE:
        pal_pts, pal_tag = _PTS_BEST * closeness(nb["deltaE"]), "어울리는 색상과 유사"

    raw = 50 + (temp_pts + L_pts + C_pts + pal_pts) * weight
    tags = [t for t in (pal_tag, temp_tag) if t]
    tags.append({"good": "명도 조화", "neutral": "명도 무난", "bad": "명도 차이"}[L_match])
    tags.append({"good": "채도 조화", "neutral": "채도 무난", "bad": "채도 차이"}[C_match])
    return {
        "metrics": m, "profile": prof, "weight": weight, "raw": raw, "tags": tags,
        "temp": (temp_pts * weight, temp_match), "L": (L_pts * weight, L_match, gL),
        "C": (C_pts * weight, C_match, gC), "palette": (pal_pts * weight, pal_tag),
        "nearestBest": nb, "nearestWorst": nw,
    }


# 점수 끝부분을 부드럽게 눌러 100·0점에 몰리지 않게 한다.
# 20~88점 사이는 원점수 그대로(잘 어울림 75 / 애매함 50 기준은 그대로), 바깥은 갈수록 덜 오르고 덜 내려간다 → 대략 6~97점
_SOFT_HI, _SOFT_HI_ROOM, _SOFT_HI_SPAN = 88.0, 9.0, 12.0
_SOFT_LO, _SOFT_LO_ROOM, _SOFT_LO_SPAN = 20.0, 14.0, 15.0


def _to_score(raw: float) -> int:
    if raw > _SOFT_HI:
        v = _SOFT_HI + _SOFT_HI_ROOM * (1 - math.exp(-(raw - _SOFT_HI) / _SOFT_HI_SPAN))
    elif raw < _SOFT_LO:
        v = _SOFT_LO - _SOFT_LO_ROOM * (1 - math.exp(-(_SOFT_LO - raw) / _SOFT_LO_SPAN))
    else:
        v = raw
    return max(0, min(100, round(v)))


def _fit_label(score: int) -> str:
    return "잘 어울림" if score >= 75 else ("애매함" if score >= 50 else "비추천")


def _score_fit(features: Dict, category: str, user_tone: Optional[Dict]) -> Dict:
    if not user_tone:
        return {"score": 60, "fit": "애매함", "reasonTags": ["사용자 톤 정보 없음"]}
    bd = _fit_breakdown(_hex_to_rgb(features["dominantHex"]), category, user_tone)
    raw = round(bd["raw"], 1)  # 0~100으로 자르기 전 값 — 둘 다 100점일 때 어느 쪽이 더 맞는지 가르는 데 쓴다
    score = _to_score(bd["raw"])
    best = _palette_hexes(user_tone.get("bestColors", []))
    return {"score": score, "fit": _fit_label(score), "reasonTags": bd["tags"], "altColors": best[:3], "rawScore": raw}


def _describe_rgb(rgb: Tuple[int, int, int]) -> Dict[str, str]:
    """점수 기준과 같은 숫자로 옷 색의 명도·채도·언더톤 분류 (화면·설명 문구가 점수와 어긋나지 않게)."""
    m = _color_metrics(rgb)
    return {
        "value": "light" if m["L"] >= 70 else "deep" if m["L"] < 40 else "mid",
        "chroma": "clear" if m["C"] >= 30 else "soft",
        "undertoneHint": "warm" if m["warmth"] >= _NEUTRAL_WARMTH else "cool" if m["warmth"] <= -_NEUTRAL_WARMTH else "neutral",
    }


# ── AI: 카테고리 분류 (옷 종류만 판단) ──

def _sanitize_variants(raw) -> List[Dict[str, Any]]:
    """AI가 돌려준 색상 옵션 목록 정리 — 이름·헥스가 유효한 것만, 최대 8개, 이름 중복 제거."""
    out: List[Dict[str, Any]] = []
    seen = set()
    if not isinstance(raw, list):
        return out
    for v in raw:
        if not isinstance(v, dict):
            continue
        name = str(v.get("name", "")).strip()[:20]
        hex_val = str(v.get("hex", "")).strip().upper()
        if not name or not re.match(r"^#[0-9A-F]{6}$", hex_val) or name in seen:
            continue
        box = v.get("box")
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(n, (int, float)) for n in box)):
            box = None
        seen.add(name)
        out.append({"name": name, "hex": hex_val, "box": box})
        if len(out) >= 8:
            break
    return out


def _classify_category_ai(image_b64: str) -> Dict[str, Any]:
    """이미지에서 옷의 카테고리·아이템명을 판단하고, 같은 옷의 색상 옵션이 여러 개 보이면 목록으로 돌려준다."""
    img_bytes = base64.b64decode(_strip_b64_header(image_b64))
    prompt = """이미지에서 옷(의류)의 종류를 판단하세요.

규칙:
- 옷의 카테고리와 구체적인 아이템명을 판단하세요.
- 사람이 입고 있는 경우, 가장 눈에 띄는 의류 아이템 1개를 선택하세요.
- 옷만 있는 사진이면 해당 옷을 판단하세요.

색상 옵션:
- 쇼핑몰 상세컷처럼 '같은 디자인의 옷이 여러 색상으로 나란히' 있으면 variants에 색상마다 하나씩 모두 적으세요.
- 사진 안에 색상 이름 글자(예: 아이보리, 크림, 스카이블루, 네이비)가 있으면 그 이름을 그대로 name에 쓰세요. 없으면 한국어 색 이름을 붙이세요.
- hex는 그 옷 원단의 실제 색(배경·그림자 제외) 추정값, box는 그 옷의 위치 [ymin, xmin, ymax, xmax] (0~1000 정규화).
- 색이 한 가지뿐이거나 서로 다른 옷이 섞여 있으면 variants는 빈 배열 []로 두세요.

카테고리 목록: 상의, 하의, 아우터, 원피스, 신발, 악세서리, 기타

JSON 형식: {"category": "카테고리", "label": "구체적 아이템명 (예: 니트, 슬랙스, 트렌치코트, 플리츠스커트)", "variants": [{"name": "색 이름", "hex": "#RRGGBB", "box": [ymin, xmin, ymax, xmax]}]}"""

    res = _get_client().models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text=prompt),
        ])],
        config=types.GenerateContentConfig(
            temperature=0.1, max_output_tokens=900,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            response_mime_type="application/json",
        ),
    )
    result = _parse_json_response(res.text)
    if not result:
        return {"category": "기타", "label": "기타 아이템", "variants": []}
    cat = result.get("category", "기타")
    if cat not in _CATEGORY_WEIGHT:
        cat = "기타"
    variants = _sanitize_variants(result.get("variants"))
    return {
        "category": cat,
        "label": result.get("label", "기타 아이템"),
        # 옵션이 1개면 의미 없음 → 단일 색 경로로
        "variants": variants if len(variants) >= 2 else [],
    }


# ── 색상 옵션(여러 색) 분석 ──

def _features_from_rgb(rgb: Tuple[int, int, int], name: Optional[str] = None) -> Dict[str, Any]:
    """대표색 하나로 점수 계산에 필요한 특징(명도·채도·언더톤)을 만든다."""
    return {"dominantColor": name or _nearest_color_name(rgb), "dominantHex": _rgb_to_hex(rgb), **_describe_rgb(rgb)}


def _variant_rgb(img_bgr: np.ndarray, box: Optional[list], fallback_hex: str) -> Tuple[int, int, int]:
    """옵션 옷의 위치(box)에서 몸판 가운데를 잘라 중앙값 색을 낸다.
    잘라낸 곳이 배경과 거의 같으면(박스가 빗나감) AI가 추정한 헥스를 쓴다."""
    fallback = _hex_to_rgb(fallback_hex)
    if not box:
        return fallback
    h, w = img_bgr.shape[:2]
    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(n))) / 1000.0 for n in box]
    if ymax - ymin < 0.05 or xmax - xmin < 0.05:
        return fallback
    # 단추·라벨·소매를 피해 몸판 가운데(가로 30~45%, 세로 30~60%)만 본다
    bh, bw = (ymax - ymin) * h, (xmax - xmin) * w
    y1, y2 = int(ymin * h + bh * 0.30), int(ymin * h + bh * 0.60)
    x1, x2 = int(xmin * w + bw * 0.22), int(xmin * w + bw * 0.42)
    patch = img_bgr[y1:y2, x1:x2]
    if patch.size == 0 or patch.shape[0] < 3 or patch.shape[1] < 3:
        return fallback
    b, g, r = (int(x) for x in np.median(patch.reshape(-1, 3), axis=0))
    rgb = (r, g, b)
    # 배경색(네 모서리 중앙값)과 거의 같으면 박스가 빗나간 것
    corners = np.array([img_bgr[0, 0], img_bgr[0, w - 1], img_bgr[h - 1, 0], img_bgr[h - 1, w - 1]])
    cb, cg, cr = (int(x) for x in np.median(corners, axis=0))
    if _delta_e(rgb, (cr, cg, cb)) < 3:
        return fallback
    return rgb


def _row_hints(bd: Dict[str, Any]) -> Dict[str, str]:
    """항목마다 '그래서 얼굴에 어떻게 보이는지' 한 줄."""
    prof = bd["profile"]
    _, tm = bd["temp"]
    _, lm, gL = bd["L"]
    _, cm, gC = bd["C"]
    if tm == "good":
        temp = "같은 온도라 얼굴이 맑아 보여요"
    elif tm == "bad":
        temp = ("노란기가 돌아 얼굴이 누렇게 보이기 쉬워요" if prof["temp"] < 0
                else "푸른기가 돌아 얼굴이 창백해 보이기 쉬워요")
    else:
        temp = "온도감이 약한 색이라 누구에게나 무난해요"
    if lm == "good":
        light = "딱 맞는 밝기예요"
    elif gL < 0:
        light = "어두워서 얼굴이 무거워 보일 수 있어요" if lm == "bad" else "조금만 더 밝으면 더 좋아요"
    else:
        light = "너무 연해서 얼굴이 흐려 보일 수 있어요" if lm == "bad" else "조금만 더 깊은 색이면 더 좋아요"
    if cm == "good":
        chroma = "딱 맞는 선명도예요"
    elif gC > 0:
        chroma = "너무 선명해서 옷이 얼굴보다 먼저 보여요" if cm == "bad" else "조금만 덜 선명하면 더 좋아요"
    else:
        chroma = "탁해서 얼굴이 생기 없어 보일 수 있어요" if cm == "bad" else "조금만 더 맑으면 더 좋아요"
    return {"undertone": temp, "value": light, "chroma": chroma}


def _range_word(rng: Tuple[float, float], kind: str) -> str:
    lo, hi = rng
    if kind == "L":
        return "밝은 색" if lo >= 55 else "깊은 색" if hi <= 60 else "중간 밝기"
    return "선명한 색" if lo >= 25 else "부드러운 색" if hi <= 40 else "중간 선명도"


def _tuned_suggestion(rgb: Tuple[int, int, int], name: str, category: str, user_tone: Dict,
                      bd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """'이 색을 어떻게 바꾸면 내 톤에 맞는지' — 같은 색 계열에서 밝기·선명도만 내 범위로 옮겨 본다.
    온도감이 반대면 계열 자체가 안 맞으니 가장 가까운 베스트 컬러를 권한다."""
    score = _to_score(bd["raw"])
    if bd["temp"][1] == "bad":
        nb = bd["nearestBest"]
        if not nb:
            return None
        return {"kind": "palette", "hex": nb["hex"], "name": nb["name"],
                "text": f"온도감이 반대라 밝기·선명도만 바꿔선 맞추기 어려워요. 비슷한 옷을 '{nb['name']}' 계열로 찾아보세요."}
    gL, gC = bd["L"][2], bd["C"][2]
    if gL == 0 and gC == 0:
        return None
    m, prof = bd["metrics"], bd["profile"]
    lo, hi = prof["L"]
    L2 = min(max(m["L"], lo + 3), hi - 3)
    clo, chi = prof["C"]
    C2 = m["C"] if m["C"] < 6 else min(max(m["C"], clo + 2), chi - 2)  # 무채색은 색을 입히지 않는다
    hr = math.radians(m["h"])
    rgb2 = _lab_to_rgb((L2, C2 * math.cos(hr), C2 * math.sin(hr)))
    new_score = _to_score(_fit_breakdown(rgb2, category, user_tone)["raw"])
    if new_score < score + 8:
        return None
    adj, how = [], []
    if gL < 0:
        adj.append("밝은"); how.append("더 밝게")
    elif gL > 0:
        adj.append("깊은"); how.append("더 깊게")
    if gC > 0 and C2 != m["C"]:
        adj.append("부드러운"); how.append("덜 선명하게")
    elif gC < 0 and C2 != m["C"]:
        adj.append("맑은"); how.append("더 맑게")
    if not adj:
        return None
    if m["C"] < 6:  # 무채색은 '밝은 블랙'이 아니라 다른 이름(그레이 등)으로 부른다
        other = _nearest_color_name(rgb2)
        if other != name:
            return {"kind": "tuned", "hex": _rgb_to_hex(rgb2), "name": other, "score": new_score,
                    "text": f"{name} 대신 {other}처럼 {'·'.join(how)} 고르면 {new_score}점까지 올라가요."}
    return {"kind": "tuned", "hex": _rgb_to_hex(rgb2), "name": f"{'·'.join(adj)} {name}", "score": new_score,
            "text": f"같은 {name} 계열이라도 {'·'.join(how)} 고르면 {new_score}점까지 올라가요."}


def _tone_compare(features: Dict, user_tone: Optional[Dict], category: str = "상의") -> Optional[Dict[str, Any]]:
    """'내 톤 vs 이 옷 색' — 항목별 위치(눈금)·내 범위·가감점·한 줄 해설. 계산은 _score_fit과 같다."""
    if not user_tone:
        return None
    rgb = _hex_to_rgb(features["dominantHex"])
    bd = _fit_breakdown(rgb, category, user_tone)
    m, prof = bd["metrics"], bd["profile"]
    hints = _row_hints(bd)
    w = m["warmth"]
    c_pos = lambda c: round(min(100.0, c / 90 * 100), 1)  # noqa: E731 — 선명도 90 이상은 끝에 붙인다
    rows = [
        {"key": "undertone", "label": "온도감", "left": "차가움", "right": "따뜻함",
         "item": "따뜻한 편" if w >= _NEUTRAL_WARMTH else "차가운 편" if w <= -_NEUTRAL_WARMTH else "중립",
         "user": {1: "웜톤", -1: "쿨톤"}.get(prof["temp"], "중립"),
         "pos": round((w + 1) * 50, 1), "range": {1: [60, 100], -1: [0, 40]}.get(prof["temp"], [30, 70]),
         "match": bd["temp"][1], "points": round(bd["temp"][0]), "hint": hints["undertone"]},
        {"key": "value", "label": "밝기", "left": "어두움", "right": "밝음",
         "item": "밝은 편" if m["L"] >= 70 else "어두운 편" if m["L"] < 40 else "중간",
         "user": _range_word(prof["L"], "L"),
         "pos": m["L"], "range": list(prof["L"]),
         "match": bd["L"][1], "points": round(bd["L"][0]), "hint": hints["value"]},
        {"key": "chroma", "label": "선명도", "left": "부드러움", "right": "선명함",
         "item": "선명한 편" if m["C"] >= 30 else "부드러운 편" if m["C"] < 15 else "중간",
         "user": _range_word(prof["C"], "C"),
         "pos": c_pos(m["C"]), "range": [c_pos(prof["C"][0]), c_pos(prof["C"][1])],
         "match": bd["C"][1], "points": round(bd["C"][0]), "hint": hints["chroma"]},
    ]
    nb = bd["nearestBest"] if bd["nearestBest"] and bd["nearestBest"]["deltaE"] < _NEAR_PALETTE else None
    nw = bd["nearestWorst"] if bd["nearestWorst"] and bd["nearestWorst"]["deltaE"] < _NEAR_PALETTE else None
    pal_pts, pal_tag = bd["palette"]
    weight = bd["weight"]
    return {
        "season": user_tone.get("season", ""),
        "rows": rows,
        "nearestBest": nb,
        "nearestWorst": nw,
        "palettePoints": round(pal_pts),
        "weight": weight,
        "weightNote": (f"{category}는 얼굴에서 떨어져 있어 색 영향이 {round(weight * 100)}%만 반영돼요."
                       if weight < 1 else ""),
        "suggestion": _tuned_suggestion(rgb, features.get("dominantColor") or _nearest_color_name(rgb),
                                        category, user_tone, bd),
    }


def tone_key(user_tone: Optional[Dict]) -> str:
    """점수에 영향을 주는 톤 값만 모아 만든 짧은 지문. 옷장 옷이 어느 톤 기준으로 매겨졌는지 비교하는 데 쓴다."""
    if not user_tone:
        return ""
    basis = {
        "season": user_tone.get("season", ""), "undertone": user_tone.get("undertone", ""),
        "brightness": user_tone.get("brightness", ""), "saturation": user_tone.get("saturation", ""),
        "best": _palette_hexes(user_tone.get("bestColors", [])),
        "worst": _palette_hexes(user_tone.get("worstColors", [])),
    }
    return hashlib.sha1(json.dumps(basis, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


_EXPLAIN_CACHE: Dict[tuple, Dict[str, str]] = {}
_EXPLAIN_CACHE_MAX = 256


def explain_item(color_hex: str, color_name: str, category: str, label: str, user_tone: Dict) -> Dict[str, Any]:
    """이미 분석한 옷의 설명을 지금 톤 기준으로 AI가 다시 쓴다 (톤을 바꾼 뒤 상세 창을 열 때).
    점수는 rescore_item과 같은 계산, 설명만 AI. 같은 톤·같은 옷이면 저장해 둔 설명을 다시 쓴다."""
    rgb = _hex_to_rgb(color_hex)
    name = color_name or _nearest_color_name(rgb)
    key = (tone_key(user_tone), color_hex.upper(), category, label, name)
    features = {"dominantColor": name, "dominantHex": color_hex.upper(), "secondaryColor": "", **_describe_rgb(rgb)}
    fit = _score_fit(features, category, user_tone)
    fit["toneCompare"] = _tone_compare(features, user_tone, category)
    if key not in _EXPLAIN_CACHE:
        fb = _generate_feedback_ai(features, {"category": category, "label": label}, fit, user_tone)
        if not fb.get("headline") or fb["headline"].startswith("분석은 완료했지만"):
            raise RuntimeError("설명 생성 실패")
        if len(_EXPLAIN_CACHE) >= _EXPLAIN_CACHE_MAX:
            _EXPLAIN_CACHE.pop(next(iter(_EXPLAIN_CACHE)))
        _EXPLAIN_CACHE[key] = {"headline": fb["headline"], "reason": fb.get("reason", ""), "tip": fb.get("tip", "")}
    return {"score": fit["score"], "fit": fit["fit"], "reasonTags": fit["reasonTags"], **_EXPLAIN_CACHE[key]}


_FIT_VERDICT = {"잘 어울림": "잘 맞아요", "애매함": "무난하지만 베스트는 아니에요", "비추천": "잘 받지 않아요"}


def rescore_item(color_hex: str, color_name: str, category: str, user_tone: Dict) -> Dict[str, Any]:
    """이미 분석한 옷을 사진 없이 새 톤 기준으로 다시 매긴다 (톤을 바꿨을 때 옷장 전체 갱신용).
    점수는 처음 분석과 같은 계산(_fit_breakdown)이고, 설명은 AI 없이 같은 근거로 만든다."""
    rgb = _hex_to_rgb(color_hex)
    name = color_name or _nearest_color_name(rgb)
    bd = _fit_breakdown(rgb, category, user_tone)
    score = _to_score(bd["raw"])
    fit = _fit_label(score)
    season = str(user_tone.get("season", "") or "내 톤")
    headline = f"{name}{_josa(name, '은', '는')} {season}에 {_FIT_VERDICT[fit]}"

    # 점수를 가장 크게 움직인 항목으로 이유 한 줄
    hints = _row_hints(bd)
    pal_pts, pal_tag = bd["palette"]
    cands = [(abs(bd["temp"][0]), "undertone"), (abs(bd["L"][0]), "value"), (abs(bd["C"][0]), "chroma")]
    if pal_tag:
        cands.append((abs(pal_pts), "palette"))
    top = max(cands)[1]
    if top == "palette":
        if pal_pts < 0:
            nw = bd["nearestWorst"]["name"]
            reason = f"피해야 할 색 '{nw}'{_josa(nw, '과', '와')} 비슷해서 점수가 많이 깎였어요."
        else:
            nb = bd["nearestBest"]["name"]
            reason = f"잘 받는 색 '{nb}'{_josa(nb, '과', '와')} 비슷해서 얼굴이 맑아 보여요."
    else:
        label = {"undertone": "온도감", "value": "밝기", "chroma": "선명도"}[top]
        reason = f"{label}: {hints[top]}."
    sug = _tuned_suggestion(rgb, name, category, user_tone, bd)
    tip = sug["text"] if sug else ""
    return {"score": score, "fit": fit, "reasonTags": bd["tags"], "headline": headline,
            "reason": reason, "tip": tip, "suggestion": tip}


def _josa(word: str, with_final: str, without_final: str) -> str:
    """받침 유무로 조사 고르기 ('크림'+이 / '네이비'+가)."""
    ch = word[-1] if word else ""
    if "가" <= ch <= "힣":
        return with_final if (ord(ch) - 0xAC00) % 28 else without_final
    return f"{with_final}({without_final})"


def _variant_summary(variants: List[Dict[str, Any]], season: str) -> str:
    """색상 옵션 결과를 한 문장으로 — LLM 없이 점수로 만들어 항상 정확하게."""
    best = variants[0]
    bn = best["name"]
    who = f"{season}인 나" if season else "내 톤"
    n = len(variants)
    if best["score"] >= 75:
        head = f"{n}가지 색 중 {who}에게는 '{bn}'{_josa(bn, '이', '가')} 가장 잘 맞아요 ({best['score']}점)."
        others = [v for v in variants[1:] if v["score"] >= 75]
        if others:
            on = others[0]["name"]
            head += f" '{on}'도 잘 받아요 ({others[0]['score']}점)."
    elif best["score"] >= 50:
        head = f"{n}가지 색 중 확실히 잘 받는 색은 없어요. 고른다면 '{bn}'{_josa(bn, '이', '가')} 가장 나아요 ({best['score']}점)."
    else:
        return f"{n}가지 색 모두 {who}의 톤과 충돌해요. 그나마 '{bn}'{_josa(bn, '이', '가')} 가장 덜해요 ({best['score']}점)."
    worst = variants[-1]
    if worst["score"] < 50:
        wn = worst["name"]
        head += f" '{wn}'{_josa(wn, '은', '는')} 피하세요 ({worst['score']}점)."
    return head


# ── AI: 색상 검증 (OpenCV 추출 결과를 이미지와 대조) ──

def _verify_color_ai(image_b64: str, cv_color: str, cv_hex: str, category: str, label: str) -> Dict[str, str]:
    """OpenCV가 추출한 색상을 AI가 실제 이미지와 대조해서 검증/보정."""
    img_bytes = base64.b64decode(_strip_b64_header(image_b64))
    color_names = ", ".join(name for name, _ in _COLOR_PALETTE)
    prompt = f"""이 이미지의 {category}({label})의 실제 색상을 판단하세요.

컴퓨터 비전이 이 옷의 색상을 "{cv_color}" ({cv_hex})로 추출했습니다.

당신의 역할:
1. 이미지를 직접 보고 옷 자체의 실제 색상을 판단하세요.
2. 컴퓨터 비전 결과가 맞는지 확인하세요.
3. 틀렸다면 올바른 색상으로 수정하세요.

주의:
- 피부색, 배경색, 그림자는 무시하고 옷 원단의 색상만 판단하세요.
- 조명 영향을 고려해 옷의 본래 색상을 추정하세요.
- 검정 옷이 조명 때문에 회색이나 네이비로 보일 수 있음에 주의하세요.

색상은 반드시 아래 목록 중 하나:
{color_names}

JSON 형식: {{"color": "위 목록 중 하나", "corrected": true/false, "reason": "판단 근거 한 줄"}}"""

    res = _get_client().models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text=prompt),
        ])],
        config=types.GenerateContentConfig(
            temperature=0.1, max_output_tokens=200,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            response_mime_type="application/json",
        ),
    )
    result = _parse_json_response(res.text)
    if not result:
        return {"color": cv_color, "corrected": False}
    return {
        "color": result.get("color", cv_color),
        "corrected": result.get("corrected", False),
    }


# ── AI: 에이전트형 브리핑 생성 ──

def _generate_feedback_ai(features: Dict, ai_meta: Dict, fit: Dict, user_tone: Optional[Dict]) -> Dict[str, str]:
    tone_ctx = ""
    if user_tone:
        best_names = _palette_names(user_tone.get("bestColors", []))
        worst_names = _palette_names(user_tone.get("worstColors", []))
        tone_ctx = f"""
[사용자 톤]
- 시즌: {user_tone.get("season", "알 수 없음")}
- 언더톤: {user_tone.get("undertone", "")}
- 어울리는 색상: {", ".join(best_names)}
- 피해야 할 색상: {", ".join(worst_names)}"""

    alt_names = [_nearest_color_name(_hex_to_rgb(c)) for c in fit.get("altColors", []) if c]

    # 코드가 계산한 항목별 근거 — 해설이 점수와 다른 말을 하지 않도록 그대로 넘긴다
    tc = fit.get("toneCompare") or {}
    evidence = ""
    if tc.get("rows"):
        lines = [f"- {r['label']}: 옷은 {r['item']}, 나는 {r['user']}가 맞음 → {r['points']:+d}점 ({r['hint']})" for r in tc["rows"]]
        if tc.get("nearestWorst"):
            lines.append(f"- 내 워스트 컬러 '{tc['nearestWorst']['name']}'와 비슷함 → {tc.get('palettePoints', 0):+d}점")
        elif tc.get("nearestBest"):
            lines.append(f"- 내 베스트 컬러 '{tc['nearestBest']['name']}'와 비슷함 → {tc.get('palettePoints', 0):+d}점")
        if tc.get("weightNote"):
            lines.append(f"- {tc['weightNote']}")
        sug = tc.get("suggestion")
        if sug:
            lines.append(f"- 개선 방향: {sug['text']}")
        evidence = "\n[점수 근거 — 코드 계산, 이 내용과 어긋나는 말 금지]\n" + "\n".join(lines)
    score = fit.get("score", 50)
    fit_label = fit.get("fit", "애매함")

    variants = fit.get("variants") or []
    variant_ctx = ""
    if variants:
        listing = ", ".join(f"{v['name']} {v['score']}점({v['fit']})" for v in variants)
        variant_ctx = f"""
[색상 옵션 — 같은 디자인, {len(variants)}가지 색]
- 점수 높은 순: {listing}
- 아래 '주요 색상'은 이 중 가장 잘 맞는 '{variants[0]['name']}' 기준입니다.
- headline에는 반드시 추천 색 이름('{variants[0]['name']}')을 넣고, reason에는 피해야 할 색이 있으면 그 이름과 이유를 짧게 넣으세요."""

    prompt = f"""당신은 PaletteFit의 옷 분석 결과 해설자입니다. 옷의 톤 궁합 분석 결과를 사용자에게 자연어로 풀어줍니다 (코디 추천 아님).
분석 결과를 단순 설명하지 말고, 사용자가 다음에 무엇을 하면 좋을지까지 제안하세요.
{tone_ctx}

[옷 분석]
- 카테고리: {ai_meta.get("category")} ({ai_meta.get("label")})
- 주요 색상: {features.get("dominantColor")} ({features.get("dominantHex")})
- 보조 색상: {features.get("secondaryColor")}
- 명도: {features.get("value")}, 채도: {features.get("chroma")}, 언더톤: {features.get("undertoneHint")}
{variant_ctx}

[판정]
- 적합도: {fit_label} (점수: {score}/100)
- 판단 근거: {", ".join(fit.get("reasonTags", []))}
- 추천 대체 색상: {", ".join(alt_names)}
{evidence}

[출력 규칙]
- headline: 이 아이템이 잘 맞는지 한 줄 판단 (예: "톤은 맞지만 베스트는 아니에요", "이 아이템은 지금 톤에 잘 맞아요")
- reason: 왜 그렇게 판단했는지 핵심 이유 1문장 — [점수 근거]에서 점수를 가장 크게 움직인 항목을 골라, 얼굴에 어떻게 보이는지로 설명
- tip: 이 아이템 색상에 대한 톤 관점의 짧은 메모 1문장 (코디 조합이나 매치 제안 금지)
- nextAction: 사용자가 다음에 할 수 있는 행동 제안 1문장 (예: "옷장에 추가됐으니 비슷한 색의 다른 옷도 확인해보세요" — 코디 추천 금지)
- headline과 reason에는 옷 색 이름과 사용자 시즌 이름을 직접 쓰세요 (예: "스카이블루는 여름 쿨톤에 잘 맞아요"). '이 색'처럼 뭉뚱그리지 마세요.
- 문장은 짧고 단정하게. 블로그체, 과한 감탄 금지.
- 반드시 반말(~해요, ~에요) 체로 작성.

JSON 형식:
{{"headline": "한 줄 판단", "reason": "핵심 이유", "tip": "톤 관점 메모", "nextAction": "다음 행동 제안"}}"""

    res = _get_client().models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
        config=types.GenerateContentConfig(
            temperature=0.4, max_output_tokens=350,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            response_mime_type="application/json",
        ),
    )
    result = _parse_json_response(res.text)
    if not result:
        return {
            "headline": "분석은 완료했지만 설명 생성에 실패했어요.",
            "reason": "", "tip": "", "nextAction": "",
        }
    return {
        "headline": result.get("headline", ""),
        "reason": result.get("reason", ""),
        "tip": result.get("tip", ""),
        "nextAction": result.get("nextAction", ""),
    }


# ── 최종 오케스트레이터 ──

def analyze_clothing(image_base64: str, user_tone: dict | None = None) -> dict:
    """
    개선된 파이프라인:
    1) 이미지 리사이즈
    2) AI: 카테고리 분류 (먼저!)
    3) OpenCV: 카테고리별 ROI 기반 색상 추출
    4) AI 색상 교차 검증
    5) 코드: 퍼스널 톤 적합도 점수 계산
    6) AI: 자연어 설명 생성
    """
    # 0) 이미지 리사이즈 (한 번만)
    resized_b64 = resize_image_base64(image_base64)

    # 1) AI 카테고리 분류 (옷 종류 + 색상 옵션, 먼저 실행)
    try:
        ai_meta = _classify_category_ai(resized_b64)
    except Exception:
        ai_meta = {"category": "기타", "label": "기타 아이템", "variants": []}

    # 내 톤의 '잘 받는 범위'(온도감·밝기·선명도)는 _tone_profile이 시즌·밝기·선명도 판정에서 만든다

    # 1-b) 같은 옷의 색상 옵션이 여러 개 → 색마다 따로 점수를 매기고 가장 잘 맞는 색을 대표로
    if ai_meta.get("variants"):
        return _analyze_variants(resized_b64, ai_meta, user_tone)

    # 2) 카테고리 기반 OpenCV 색상 추출
    try:
        features = _extract_color_features(resized_b64, category=ai_meta["category"])
    except Exception:
        return {
            "category": ai_meta["category"], "label": ai_meta["label"],
            "color": "알 수 없음", "colorHex": "#888888",
            "fit": "애매함", "score": 50,
            "headline": "이미지를 분석하지 못했어요. 옷이 잘 보이는 사진으로 다시 시도해주세요.",
            "reason": "", "tip": "", "nextAction": "", "reasonTags": [],
        }

    # 3) AI 색상 검증 — OpenCV 결과를 이미지와 대조해서 보정
    try:
        color_check = _verify_color_ai(
            resized_b64,
            cv_color=features["dominantColor"],
            cv_hex=features["dominantHex"],
            category=ai_meta["category"],
            label=ai_meta["label"],
        )
        ai_color_name = color_check.get("color", "")
        ai_rgb = dict(_COLOR_PALETTE).get(ai_color_name) if ai_color_name else None
        if ai_rgb and ai_color_name != features["dominantColor"]:
            measured = _hex_to_rgb(features["dominantHex"])
            if _delta_e2000(_rgb_to_lab(measured), _rgb_to_lab(ai_rgb)) > 18:
                # 사진에서 잰 색이 AI가 본 색과 전혀 다름 → 배경·그림자를 잘못 잡은 것. AI 색으로 교체
                features.update(_features_from_rgb(ai_rgb, ai_color_name))
            else:
                # 같은 계열 → 실제로 잰 색(미묘한 밝기·채도)은 살리고 이름만 AI 판단을 따른다
                features["dominantColor"] = ai_color_name
    except Exception:
        pass  # 색상 검증 실패 시 OpenCV 결과 그대로 사용

    # 점수와 같은 기준으로 명도·채도·언더톤 분류를 맞춘다 (설명 문구가 점수와 어긋나지 않게)
    features.update(_describe_rgb(_hex_to_rgb(features["dominantHex"])))

    # 4) 코드 기반 점수 계산 + 항목별 근거
    fit_result = _score_fit(features, ai_meta["category"], user_tone)
    tone_compare = _tone_compare(features, user_tone, ai_meta["category"])
    fit_result["toneCompare"] = tone_compare

    # 5) AI 에이전트형 브리핑 생성
    try:
        feedback = _generate_feedback_ai(features, ai_meta, fit_result, user_tone)
    except Exception:
        feedback = {"headline": "분석은 완료했지만 설명 생성에 실패했어요.", "reason": "", "tip": "", "nextAction": ""}

    return {
        "category": ai_meta["category"],
        "label": ai_meta["label"],
        "color": features["dominantColor"],
        "colorHex": features["dominantHex"],
        "secondaryColor": features.get("secondaryColor", ""),
        "secondaryHex": features.get("secondaryHex", ""),
        "fit": fit_result["fit"],
        "score": fit_result["score"],
        "reasonTags": fit_result["reasonTags"],
        "headline": feedback["headline"],
        "reason": feedback["reason"],
        "tip": feedback["tip"],
        "nextAction": feedback["nextAction"],
        "altColors": fit_result.get("altColors", []),
        "toneCompare": tone_compare,
    }


def _analyze_variants(resized_b64: str, ai_meta: Dict, user_tone: Optional[Dict]) -> dict:
    """색상 옵션별 점수 → 가장 잘 맞는 색을 대표 결과로. 색 검증 AI 호출은 생략 (분류 단계가 이미 색을 읽음)."""
    img = _b64_to_bgr(resized_b64)
    scored = []
    for v in ai_meta["variants"]:
        rgb = _variant_rgb(img, v.get("box"), v["hex"])
        feats = _features_from_rgb(rgb, v["name"])
        fit = _score_fit(feats, ai_meta["category"], user_tone)
        scored.append({
            "name": v["name"], "hex": feats["dominantHex"],
            "score": fit["score"], "fit": fit["fit"], "reasonTags": fit["reasonTags"],
            "toneCompare": _tone_compare(feats, user_tone, ai_meta["category"]),
            "_features": feats, "_fit": fit,
        })
    # 점수 높은 순 — 같은 점수면 자르기 전 점수(언더톤까지 맞는 쪽)가 앞
    scored.sort(key=lambda x: (-x["score"], -x["_fit"].get("rawScore", x["score"])))
    best = scored[0]
    features, fit_result = best["_features"], dict(best["_fit"])
    fit_result["toneCompare"] = best["toneCompare"]
    public = [{k: val for k, val in s.items() if not k.startswith("_")} for s in scored]
    for i, p in enumerate(public):
        p["recommended"] = i == 0 and p["score"] >= 50
    fit_result["variants"] = public

    try:
        feedback = _generate_feedback_ai(features, ai_meta, fit_result, user_tone)
    except Exception:
        feedback = {"headline": "", "reason": "", "tip": "", "nextAction": ""}
    summary = _variant_summary(public, (user_tone or {}).get("season", ""))
    if not feedback.get("headline"):
        feedback["headline"] = summary

    return {
        "category": ai_meta["category"],
        "label": ai_meta["label"],
        "color": features["dominantColor"],
        "colorHex": features["dominantHex"],
        "secondaryColor": "",
        "secondaryHex": "",
        "fit": fit_result["fit"],
        "score": fit_result["score"],
        "reasonTags": fit_result["reasonTags"],
        "headline": feedback["headline"],
        "reason": feedback["reason"],
        "tip": feedback["tip"],
        "nextAction": feedback["nextAction"],
        "altColors": fit_result.get("altColors", []),
        "toneCompare": best["toneCompare"],
        "variants": public,
        "variantSummary": summary,
    }


_AGENT_DECIDE_SYSTEM = """당신은 PaletteFit AI 스타일 에이전트입니다.

사용자가 보낸 사진/메시지를 보고 어떤 도구를 호출할지 신중하게 결정합니다.
도구 선택 시 항상 reasoning과 confidence를 함께 출력하세요 — 사용자에게 판단 과정이 노출됩니다.

판단 원칙:
1. 사진의 주요 피사체가 무엇인지 먼저 식별 (얼굴 vs 옷 vs 둘 다 vs 둘 다 아님).
2. 사용자 메시지가 의도를 명시했다면 (예: "이 옷 어울려?", "내 톤 알려줘") 그것을 우선.
3. 메시지가 비어있거나 모호하면 사진의 피사체로 판단.
4. 사진 품질이 매우 낮거나(흐릿/너무 어두움/얼굴·옷 식별 불가) 판단 근거가 부족하면 request_clarification.
5. 사용자가 옷장에 이미 분석한 옷이 있고 새 옷이 점수가 낮게 나올 가능성이 보이면 find_better_color도 고려.

confidence 기준:
- "높음": 피사체가 명확하고 의도가 분명
- "보통": 약간의 모호함은 있으나 가장 합리적인 선택이 분명
- "낮음": 모호하지만 그래도 진행 — 사용자에게 결과 후 확인 옵션 줄 것"""


def agent_decide(message: str, image_b64: str, has_tone: bool, user_tone: dict | None, history: list, closet_context: str = "", image_intent: str | None = None) -> dict:
    """AI Agent: Gemini function calling으로 이미지 의도를 판단한다."""

    tone_status = "미분석"
    if user_tone:
        tone_status = f"분석 완료 ({user_tone.get('season', '알수없음')}, undertone={user_tone.get('undertone', '')})"

    user_context = f"[사용자 상태]\n- 퍼스널 톤: {tone_status}\n"
    if closet_context:
        user_context += f"- {closet_context}\n"
    intent_hint = {"tone": "얼굴 톤 분석", "clothing": "옷 궁합 분석"}.get(image_intent or "")
    if intent_hint:
        user_context += (
            f"- 사용자가 업로드 메뉴에서 고른 의도: {intent_hint} "
            "(강한 힌트. 단, 사진 피사체가 명백히 다르면 사진 기준으로 판단하고 reasoning에 그 이유를 밝힐 것)\n"
        )

    contents = []
    for h in history[-12:]:
        role = "user" if h["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=h["content"])]))

    resized = resize_image_base64(image_b64)
    img_bytes = base64.b64decode(resized)
    user_msg = message.strip() if message else "(메시지 없음 — 사진만 업로드)"
    parts = [
        types.Part.from_text(text=user_context),
        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
        types.Part.from_text(text=f"[사용자 메시지]\n{user_msg}\n\n위 사진과 메시지를 보고 가장 적합한 도구를 reasoning과 confidence와 함께 호출하세요."),
    ]
    contents.append(types.Content(role="user", parts=parts))

    # 모든 도구가 reasoning + confidence를 강제로 받게 함 → 판단 과정이 항상 응답에 담김
    decision_params = types.Schema(
        type="OBJECT",
        properties={
            "reasoning": types.Schema(
                type="STRING",
                description="이 도구를 선택한 이유 — 사진에서 본 것과 사용자 의도를 1~2문장으로 (사용자에게 표시됨)",
            ),
            "confidence": types.Schema(
                type="STRING",
                enum=["높음", "보통", "낮음"],
                description="판단 확신도",
            ),
        },
        required=["reasoning", "confidence"],
    )

    func_decls = [
        types.FunctionDeclaration(
            name="analyze_tone",
            description="얼굴/셀카 사진으로 퍼스널 컬러 톤을 진단합니다. 사진의 주요 피사체가 사람 얼굴일 때 사용.",
            parameters=decision_params,
        ),
    ]
    # 톤이 없어도 옷 도구는 노출 — 옷 사진을 톤 분석으로 잘못 보내지 않도록. (톤 없으면 서버가 톤 먼저 안내)
    func_decls.append(types.FunctionDeclaration(
        name="analyze_clothing",
        description="옷/의류 사진과 사용자 퍼스널 톤의 궁합을 분석합니다. 사진의 주요 피사체가 옷(행거·평면샷·쇼핑몰 컷·옷 위주 착장샷)일 때 사용. 톤이 미분석이어도 피사체가 옷이면 이 도구를 고르세요.",
        parameters=decision_params,
    ))
    if has_tone:
        func_decls.append(types.FunctionDeclaration(
            name="find_better_color",
            description="옷 사진과 함께 '이 옷 다른 색은?', '더 잘 받는 색 찾아줘'처럼 색상 대안을 명시적으로 요청할 때 사용. 옷 분석 후 대안 색까지 이어서 제시합니다.",
            parameters=decision_params,
        ))

    func_decls.append(types.FunctionDeclaration(
        name="request_clarification",
        description="사진이 흐림/너무 어두움/주제 불분명/얼굴과 옷이 모두 없음 등 분석 자체가 어려울 때, 사용자에게 어떤 사진을 다시 올려달라고 요청합니다.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "reasoning": types.Schema(type="STRING", description="왜 분석이 어려운지 1문장"),
                "confidence": types.Schema(type="STRING", enum=["높음", "보통", "낮음"]),
                "ask": types.Schema(type="STRING", description="사용자에게 보낼 안내 메시지 (어떤 사진을 다시 올려달라고)"),
            },
            required=["reasoning", "confidence", "ask"],
        ),
    ))

    response = _get_client().models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=_AGENT_DECIDE_SYSTEM,
            temperature=0.1,
            max_output_tokens=600,
            tools=[types.Tool(function_declarations=func_decls)],
            thinking_config=types.ThinkingConfig(thinking_budget=512),
        ),
    )

    if response.candidates and response.candidates[0].content.parts:
        for part in response.candidates[0].content.parts:
            if hasattr(part, "function_call") and part.function_call:
                fc = part.function_call
                args = dict(fc.args) if fc.args else {}
                return {
                    "intent": fc.name,
                    "reasoning": str(args.get("reasoning", "")).strip(),
                    "confidence": str(args.get("confidence", "보통")).strip(),
                    "ask": str(args.get("ask", "")).strip(),
                }

    return {
        "intent": "chat",
        "reasoning": "이미지에서 명확한 의도를 읽지 못했습니다.",
        "confidence": "낮음",
        "text": (response.text or "").strip(),
    }


# =========================================================
# Reflection·Tool Chaining (Level 3 패턴)
# =========================================================

_AGENT_REFLECT_SYSTEM = """당신은 PaletteFit 에이전트의 후속 액션 결정자(Reflector)입니다.
방금 옷 궁합 분석이 끝난 직후, 사용자가 추가로 알면 좋을 정보를 자율적으로 판단합니다.

판단 원칙:
1. 결과가 비추천(점수 < 50)이면 → 거의 항상 find_better_color (사용자가 다음에 뭘 입어야 할지 막막함)
2. 결과가 잘 어울림(점수 >= 75)이고 옷장에 같은 카테고리·비슷한 색상이 이미 있으면 → suggest_closet_match (중복 구매 방지 안내)
3. 결과가 애매함(50~74)이면 → no_chain (사용자 결정에 맡김 — 자동 권유는 과함. 사용자는 버튼으로 대안 색을 직접 볼 수 있음)
4. 옷장 정보가 없거나 비어있으면 → suggest_closet_match 절대 X
5. 확신이 없거나 한 도구로 분명히 떨어지지 않으면 → no_chain (자동화는 신중히)

체이닝 안 하는 게 더 자연스러우면 주저하지 말고 no_chain. 모든 결과에 무언가 권유할 필요 없음.

출력은 반드시 JSON. reasoning은 사용자에게 thinking 카드로 노출됨."""


def agent_reflect(clothing_result: dict, user_tone: dict | None, closet_summary: str) -> dict:
    """옷 분석 결과를 보고 후속 도구 호출 여부를 자율 결정.
    Returns: {"chain": bool, "tool": "find_better_color"|"suggest_closet_match"|"none", "reasoning": str}
    """
    season = (user_tone or {}).get("season", "알수없음")
    prompt = f"""[방금 옷 분석 결과]
- 카테고리: {clothing_result.get('category', '?')}
- 라벨: {clothing_result.get('label', '?')}
- 색상: {clothing_result.get('color', '?')} ({clothing_result.get('colorHex', '?')})
- 적합도: {clothing_result.get('fit', '?')}
- 점수: {clothing_result.get('score', 0)}/100

[사용자 톤] {season}

[옷장 요약]
{closet_summary or '(옷장 비어있음)'}

위 결과를 보고 다음 중 하나로 자동 진행할까요?
- find_better_color: 비슷한 핏의 더 잘 받는 색 즉시 제시 (낮은 점수에 유용)
- suggest_closet_match: 옷장의 비슷한 옷을 보여주고 중복 고려 안내 (잘 받는 옷이지만 옷장에 비슷한 게 있을 때)
- none: 체이닝 없이 사용자 결정에 맡김 (애매하거나 확신 없을 때)

출력 JSON:
{{
  "chain": true/false,
  "tool": "find_better_color" | "suggest_closet_match" | "none",
  "reasoning": "왜 이 결정을 했는지 1줄 (사용자에게 보임)"
}}"""

    try:
        res = _get_client().models.generate_content(
            model=MODEL,
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
            config=types.GenerateContentConfig(
                system_instruction=_AGENT_REFLECT_SYSTEM,
                temperature=0.1,
                max_output_tokens=300,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                response_mime_type="application/json",
            ),
        )
        parsed = _parse_json_response(res.text) or {}
        chain = bool(parsed.get("chain", False))
        tool = str(parsed.get("tool", "none")).strip()
        if tool not in ("find_better_color", "suggest_closet_match", "none"):
            tool = "none"
        if not chain or tool == "none":
            chain = False
            tool = "none"
        return {
            "chain": chain,
            "tool": tool,
            "reasoning": str(parsed.get("reasoning", "")).strip() or "추가 도움 필요 없음",
        }
    except Exception as e:
        return {"chain": False, "tool": "none", "reasoning": f"reflect 실패: {str(e)[:60]}"}


def find_alternative_colors_for_item(clothing_result: dict, user_tone: dict | None) -> list[dict]:
    """옷의 dominantHex와 사용자 베스트 팔레트를 비교해 비슷한 색 중 잘 받는 색 3개 추천.
    순수 계산 — Gemini 호출 없음.
    Returns: [{"hex": ..., "name": ..., "reason": "..."}, ...] (최대 3개)
    """
    if not user_tone:
        return []

    item_hex = clothing_result.get("colorHex", "")
    if not item_hex or not item_hex.startswith("#"):
        return []

    # altColors가 _score_fit에서 이미 계산돼 있으면 우선 활용
    alt_hexes = clothing_result.get("altColors", []) or []

    # 없으면 user의 bestColors에서 직접 계산
    if not alt_hexes:
        best_palette = user_tone.get("bestColors", [])
        alt_hexes = _palette_hexes(best_palette)

    if not alt_hexes:
        return []

    # item_hex와의 LAB 거리 기준으로 정렬 — 비슷할수록 "대안"으로 적합
    try:
        item_rgb = _hex_to_rgb(item_hex)
        scored = []
        for h in alt_hexes:
            try:
                rgb = _hex_to_rgb(h)
                d = _delta_e(item_rgb, rgb)
                scored.append((h, d))
            except Exception:
                continue
        scored.sort(key=lambda x: x[1])
        top3 = scored[:3]
    except Exception:
        top3 = [(h, 0.0) for h in alt_hexes[:3]]

    # 사용자 베스트 팔레트에서 이름 찾기 (있으면 사용, 없으면 휴리스틱 이름)
    best_palette = user_tone.get("bestColors", []) if user_tone else []
    name_by_hex = {}
    for item in best_palette:
        if isinstance(item, dict):
            h = str(item.get("hex", "")).upper()
            n = str(item.get("name", "")).strip()
            if h and n:
                name_by_hex[h] = n

    item_name = clothing_result.get("color", "이 색")
    out = []
    for h, d in top3:
        h_up = h.upper()
        name = name_by_hex.get(h_up) or _nearest_color_name(_hex_to_rgb(h))
        if d < 12:
            reason = f"{item_name}과 비슷한 톤대인데 더 잘 받는 색"
        elif d < 25:
            reason = f"{item_name}과 분위기는 비슷하지만 톤이 더 어울림"
        else:
            reason = f"{item_name} 대신 시도해볼 만한 추천 색"
        out.append({"hex": h_up, "name": name, "reason": reason})
    return out


_SIMILAR_DELTA_E = 10.0  # 이 이하면 눈으로 봐도 "같은 계열 색" (라벤더↔하늘색 ≈ 13은 제외)
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _field(ci, key: str, default=None):
    """ClosetItem(pydantic)·dict 어느 쪽이든 같은 방식으로 값을 꺼낸다."""
    return ci.get(key, default) if isinstance(ci, dict) else getattr(ci, key, default)


# 같은 색의 표기 흔들림 (AI가 "머스타드"/"머스터드"처럼 다르게 부를 때)
_COLOR_ALIASES = {"머스타드": "머스터드", "라이트 블루": "라이트블루", "스카이 블루": "스카이블루", "베이지색": "베이지"}


def _norm_color(name: str) -> str:
    name = (name or "").strip()
    for a, b in _COLOR_ALIASES.items():
        name = name.replace(a, b)
    return name


def _is_similar_color(item_hex: str, item_name: str, ci) -> bool:
    """색 비교 — CIELAB Delta-E가 가깝거나(둘 다 hex가 있을 때), 색 이름이 같은 계열이면 비슷하다고 본다."""
    ci_hex = _field(ci, "colorHex", "") or ""
    if _HEX_RE.match(item_hex or "") and _HEX_RE.match(ci_hex):
        if _delta_e(_hex_to_rgb(item_hex), _hex_to_rgb(ci_hex)) <= _SIMILAR_DELTA_E:
            return True
    a, b = _norm_color(item_name), _norm_color(_field(ci, "color", ""))
    return bool(a and b and (a in b or b in a))


def _summarize(ci) -> dict:
    return {
        "label": _field(ci, "label", ""),
        "color": _field(ci, "color", ""),
        "category": _field(ci, "category", ""),
        "fit": _field(ci, "fit", ""),
        "score": _field(ci, "score", 0),
    }


def find_closet_match_for_item(clothing_result: dict, closet_items: list) -> list[dict]:
    """중복 구매 확인 — '이미 가진 옷(owned)' 중 같은 카테고리 + 비슷한 색을 찾는다.
    (예전 클라이언트가 보낸 wish·passed 상태는 내 옷이 아니므로 제외.) 순수 계산 — Gemini 호출 없음.
    Returns: [{"label", "color", "category", "fit", "score"}, ...] (최대 3개, 점수 높은 순)
    """
    if not closet_items:
        return []
    item_category = clothing_result.get("category", "")
    item_hex = clothing_result.get("colorHex", "")
    item_name = (clothing_result.get("color") or "").strip()

    matches = [
        _summarize(ci)
        for ci in closet_items
        if (_field(ci, "status", "owned") or "owned") == "owned"
        and _field(ci, "category", "") == item_category
        and _is_similar_color(item_hex, item_name, ci)
    ]
    matches.sort(key=lambda m: m.get("score", 0), reverse=True)
    return matches[:3]


def chat_stream(message: str, history: list, use_closet: bool, user_tone: dict | None = None, closet_context: str = "", last_item_context: str = ""):
    """Stream chat response for style recommendations."""
    system_prompt = """당신은 PaletteFit의 톤·옷장 어시스턴트입니다. 사용자가 자신의 퍼스널 톤·분석한 옷·옷장에 대해 묻는 질문에 답하는 것이 유일한 역할입니다.

[역할 제한 — 반드시 지킬 것]
- 코디 조합 제안 금지 (예: "X 셔츠 + Y 슬랙스 + Z 신발").
- 외출 룩·OOTD·출근룩·데이트룩 같은 코디 추천 금지.
- "이렇게 입어보세요" 같은 스타일링 지시 금지.
- 사용자가 직접 코디 추천을 요청해도 정중히 거절하고 톤·옷장 정보로 답을 돌릴 것.
  예: "코디 조합은 직접 골라보시는 게 좋아요. 대신 어떤 색이 잘 받는지는 알려드릴 수 있어요."

[허용되는 답변 유형]
- 톤 정보 조회 ("내 톤이 뭐였더라?" → 저장된 시즌·언더톤·신뢰도 그대로 알려줌)
- 어울리는/피할 색 설명 ("라벤더는 나한테 어울려?" → 사용자 베스트 색과 비교)
- 옷장 정보 조회 ("내 옷장에서 가장 잘 받는 옷이 뭐야?" → 점수 높은 순으로 알려줌)
- 분석 결과 해석 ("이 옷이 왜 점수가 낮아?" → 색·톤 거리 근거로 설명)
- 일반 톤 지식 ("쿨톤이 피해야 할 색은?" → 사실 정보)

[답변 톤]
- 자연스러운 대화체 (한두 문단).
- 사용자 데이터(톤·옷장·직전 분석 옷)를 명시적으로 인용 — 일반론 금지.
- 모르는 정보(옷장에 없는 옷 등)는 "옷장에 그 정보는 없어요" 라고 솔직히.
- 불릿·번호·이모지 금지. 4~7줄.

[환각 금지 — 절대 규칙]
- 데이터로 주어지지 않은 정보(특히 날짜·시간·숫자·이름)는 절대 추측·창작 금지.
- 사용자가 "언제 분석했어?" 처럼 시점을 물으면, [사용자 톤]의 analyzed_at 값이 있을 때만 그 값을 그대로 사용. 없으면 "정확한 분석 시점은 기록되어 있지 않아요" 라고 답.
- "최근에", "며칠 전에" 같은 모호한 시간 표현도 데이터 근거 없으면 사용 금지.

[좋은 답변 예시]
Q: "내 옷장에서 가장 잘 받는 옷이 뭐야?"
A: 지금 옷장에 8벌이 있고, 그중 잘 받는 색으로 분류된 옷은 라벤더 니트(100점)와 라이트 워싱 데님 팬츠(96점)예요. 둘 다 여름 쿨톤에 잘 어울리는 부드러운 색이라 점수가 높게 나왔어요. 더 자세히 보고 싶은 아이템이 있으면 옷장 페이지에서 확인하실 수 있어요.

Q: "라벤더는 나한테 어울려?"
A: 네, 잘 받는 편이에요. 라벤더는 당신의 베스트 컬러 중 하나로 분석돼 있고, 옷장에 있는 라벤더 니트도 100점이 나왔어요. 비슷한 톤대의 소프트모브나 베이비라일락도 잘 어울릴 색이에요.

[피해야 할 답변]
- "라벤더 니트에 그레이 슬랙스 매치하면 잘 어울려요" (코디 추천 — 금지)
- "출근에는 X 입고 데이트에는 Y 입으세요" (시나리오 추천 — 금지)"""

    if user_tone:
        tone_lines = [
            f"시즌: {user_tone.get('season', '알 수 없음')}",
            f"어울리는 색상: {', '.join(_palette_names(user_tone.get('bestColors', [])))}",
        ]
        if user_tone.get("analyzed_at"):
            tone_lines.append(f"analyzed_at: {user_tone['analyzed_at']}")
        system_prompt += "\n\n[사용자 톤]\n" + "\n".join(tone_lines)

    if last_item_context:
        system_prompt += f"\n\n[방금 분석한 옷 — 우선 활용]\n{last_item_context}"

    if closet_context:
        system_prompt += f"\n\n{closet_context}"

    contents = [
        types.Content(role="user", parts=[types.Part.from_text(text=system_prompt)]),
        types.Content(role="model", parts=[types.Part.from_text(text="네, 알겠습니다. 톤·옷장 정보 기반 Q&A 어시스턴트로 답변하겠습니다.")]),
    ]

    for h in history[-16:]:
        role = "user" if h["role"] == "user" else "model"
        contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=h["content"])])
        )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=message)])
    )

    return _get_client().models.generate_content_stream(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=2000,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
