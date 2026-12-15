from fastapi import APIRouter, Depends, HTTPException, Request

from limiter import limiter
from schemas import ClothingRequest, ClothingResponse, ExplainRequest, RescoreRequest
from services.ai_service import explain_item, rescore_item, tone_key
from services.cache import analyze_clothing_cached
from routers.tone import get_session_id, get_user_tone

router = APIRouter()


@router.post("/analyze", response_model=ClothingResponse)
@limiter.limit("10/minute")
async def analyze(request: Request, req: ClothingRequest, session_id: str = Depends(get_session_id)):
    user_tone = get_user_tone(session_id)
    if user_tone is None:
        raise HTTPException(status_code=400, detail="톤 분석을 먼저 진행해주세요")
    try:
        result, _ = analyze_clothing_cached(req.image, user_tone)
        result["userSeason"] = user_tone.get("season") or ""
        result["toneKey"] = tone_key(user_tone)
        return ClothingResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rescore")
@limiter.limit("30/minute")
async def rescore(request: Request, req: RescoreRequest, session_id: str = Depends(get_session_id)):
    """톤을 바꾼 뒤 옷장 옷을 새 톤 기준으로 다시 매긴다. 사진·AI 없이 저장된 옷 색만으로 계산."""
    user_tone = get_user_tone(session_id)
    if user_tone is None:
        raise HTTPException(status_code=400, detail="톤 분석을 먼저 진행해주세요")
    return {
        "toneKey": tone_key(user_tone),
        "userSeason": user_tone.get("season") or "",
        "items": [{"id": it.id, **rescore_item(it.colorHex, it.color, it.category, user_tone)} for it in req.items],
    }


@router.post("/explain")
@limiter.limit("10/minute")
async def explain(request: Request, req: ExplainRequest, session_id: str = Depends(get_session_id)):
    """다시 매긴 옷의 설명을 AI로 새로 쓴다 — 옷 상세 창을 열 때 그 옷 하나만 (톤을 바꾼 뒤 품질 유지용)."""
    user_tone = get_user_tone(session_id)
    if user_tone is None:
        raise HTTPException(status_code=400, detail="톤 분석을 먼저 진행해주세요")
    try:
        out = explain_item(req.colorHex, req.color, req.category, req.label, user_tone)
    except Exception:
        # 실패해도 화면은 규칙으로 만든 설명을 그대로 쓴다
        raise HTTPException(status_code=502, detail="설명을 새로 쓰지 못했어요")
    return {**out, "toneKey": tone_key(user_tone)}
