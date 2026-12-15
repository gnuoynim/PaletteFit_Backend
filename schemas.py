from typing import List, Optional, Union

from pydantic import BaseModel, Field


# ── 톤 분석 ──

class ColorItem(BaseModel):
    """개인 맞춤 색상 (헥스 + 한국어 이름 + 사용자 맞춤 이유)."""
    hex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    name: str = ""
    reason: str = ""


class ToneRequest(BaseModel):
    image: str = Field(..., min_length=100, description="Base64 인코딩된 얼굴 이미지")


class QualityScore(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str = ""


class QualityScores(BaseModel):
    lighting: Optional[QualityScore] = None
    obscuration: Optional[QualityScore] = None
    makeup: Optional[QualityScore] = None
    resolution: Optional[QualityScore] = None
    skinSample: Optional[QualityScore] = None
    background: Optional[QualityScore] = None


class UndertoneTest(BaseModel):
    warmScore: int = Field(ge=1, le=10)
    coolScore: int = Field(ge=1, le=10)
    reason: str = ""


class SeasonScore(BaseModel):
    score: int = Field(ge=1, le=10)
    reason: str = ""


class ToneResponse(BaseModel):
    season: str
    undertone: str
    brightness: str
    saturation: str
    confidence: str
    description: str = ""
    bestColors: List[ColorItem] = []
    worstColors: List[ColorItem] = []
    scores: dict[str, SeasonScore] = {}
    qualityScores: Optional[QualityScores] = None
    drapeImages: Optional[dict[str, str]] = None
    undertoneTest: Optional[UndertoneTest] = None


class ToneErrorResponse(BaseModel):
    error: bool = True
    message: str


class ToneUpdateRequest(BaseModel):
    season: Optional[str] = None
    undertone: Optional[str] = None
    brightness: Optional[str] = None
    saturation: Optional[str] = None
    bestColors: Optional[List[Union[ColorItem, str]]] = None
    worstColors: Optional[List[Union[ColorItem, str]]] = None


# ── 옷 궁합 분석 ──

class ClothingRequest(BaseModel):
    image: str = Field(..., min_length=100, description="Base64 인코딩된 옷 이미지")


class ClothingResponse(BaseModel):
    category: str
    label: str
    color: str
    colorHex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    secondaryColor: Optional[str] = None
    secondaryHex: Optional[str] = None
    fit: str = Field(description="잘 어울림 / 애매함 / 비추천")
    score: int = Field(ge=0, le=100)
    reasonTags: List[str] = []
    suggestion: str = ""
    matchingRecommendation: str = ""
    headline: str = ""
    reason: str = ""
    tip: str = ""
    nextAction: str = ""
    altColors: List[str] = []
    # 내 톤 vs 옷 색 항목별 비교 (온도감·밝기·선명도 + 가까운 베스트/워스트 색)
    toneCompare: Optional[dict] = None
    # 같은 디자인의 색상 옵션이 여러 개일 때 색별 점수 (점수 높은 순)
    variants: List[dict] = []
    variantSummary: str = ""
    userSeason: str = ""
    # 이 점수를 매길 때 쓴 톤의 지문 — 톤이 바뀌면 옷장이 다시 매길 옷을 알아낸다
    toneKey: str = ""


class RescoreItem(BaseModel):
    id: str = Field(..., max_length=80)
    colorHex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    color: str = Field(default="", max_length=40)
    category: str = Field(default="기타", max_length=20)


class ExplainRequest(BaseModel):
    colorHex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    color: str = Field(default="", max_length=40)
    category: str = Field(default="기타", max_length=20)
    label: str = Field(default="", max_length=80)


class RescoreRequest(BaseModel):
    items: List[RescoreItem] = Field(..., max_length=200)


# ── 채팅 ──

class ChatMessage(BaseModel):
    role: str = Field(pattern=r"^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    useCloset: bool = False
    history: List[ChatMessage] = []
