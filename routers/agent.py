import asyncio
import json
import logging
import re

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from limiter import limiter
from pydantic import BaseModel, Field
from typing import List, Optional

from services.ai_service import (
    chat_stream,
    agent_reflect,
    find_alternative_colors_for_item,
    find_closet_match_for_item,
    tone_key,
)
from services.cache import agent_decide_cached, analyze_clothing_cached, analyze_tone_cached
from routers.tone import get_session_id, get_user_tone, save_user_tone

router = APIRouter()
logger = logging.getLogger("palettefit.agent")


class AgentMessage(BaseModel):
    role: str = Field(pattern=r"^(user|assistant)$")
    content: str
    msgType: str = "text"


class ClosetItem(BaseModel):
    """프론트에서 보내는 분석된 옷 요약 정보"""
    label: str = ""
    color: str = ""
    category: str = ""
    fit: str = ""
    score: int = 0
    colorHex: str = ""
    # 지금 화면은 가진 옷(owned)만 만든다. wish·passed는 예전 클라이언트 데이터 호환용으로만 받는다
    status: str = Field(default="owned", pattern=r"^(owned|wish|passed)$")


class AgentRequest(BaseModel):
    message: str = Field(default="", max_length=2000)
    image: Optional[str] = None
    imageIntent: Optional[str] = None  # "tone" / "clothing" / None(AI 판단)
    history: List[AgentMessage] = []
    closetMemory: List[ClosetItem] = []  # 이전에 분석한 옷 목록
    lastClothing: Optional[ClosetItem] = None  # 방금 분석한 옷 (있으면 챗 컨텍스트에서 우선 활용)
    action: Optional[str] = None  # 버튼으로 명시 호출한 도구 (예: "better_color")


# 분석한 옷을 샀거나 이미 가졌을 때 옷장에 바로 넣는 버튼 — 옷장이 채워져야 중복 구매 확인이 쓸모 있다
_SAVE_BUTTON = {"label": "옷장에 추가", "action": "save_to_closet"}


def _sse(event_type: str, data: dict) -> str:
    return f"data: {json.dumps({'type': event_type, **data}, ensure_ascii=False)}\n\n"


_BUSY_MSG = "지금 AI 사용량이 잠시 몰렸어요. 1분쯤 뒤에 다시 시도해주세요."


def _is_quota_error(e: BaseException) -> bool:
    text = str(e)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def _item_name(it) -> str:
    """'머스터드' + '머스터드 니트' → '머스터드 니트' (라벨에 색이 이미 있으면 반복하지 않음)."""
    color = (it.get("color") if isinstance(it, dict) else it.color) or ""
    label = (it.get("label") if isinstance(it, dict) else it.label) or ""
    return label if color and color in label else f"{color} {label}".strip()


def _rule_reflect(result: dict, closet_items: list) -> Optional[tuple[str, str]]:
    """판단이 분명한 점수 구간은 규칙으로 후속 도구를 정한다. 애매하면 None → AI(agent_reflect)에게 맡김.

    - 50점 미만: 톤과 충돌 → 대안 색 제시
    - 75점 이상: 이미 가진 옷 중 비슷한 게 있으면 중복 구매 안내, 없으면 결과만
    - 50~74점: 사용자 맥락(옷장)에 따라 달라지므로 AI 판단
    """
    score = result.get("score", 50)
    if score < 50:
        return "find_better_color", f"{score}점으로 톤과 충돌해서, 같은 디자인에 어울릴 대안 색을 바로 찾아요."
    if score >= 75:
        if find_closet_match_for_item(result, closet_items):
            return "suggest_closet_match", "잘 받는 옷이지만 옷장에 비슷한 옷이 있어 중복 구매인지 알려드려요."
        return "none", "잘 받고 옷장에 비슷한 옷도 없어서 추가 제안 없이 결과만 전달해요."
    return None


def _busy_msg(e: BaseException) -> str:
    """429 종류(분당 vs 하루 한도)와 Gemini가 알려준 대기 시간에 맞춰 안내한다."""
    text = str(e)
    m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", text)
    wait_min = None
    if m:
        h, mi, sec = int(m.group(1) or 0), int(m.group(2) or 0), float(m.group(3) or 0)
        wait_min = h * 60 + mi + (1 if sec > 0 else 0)
    if "PerDay" in text or "per day" in text:
        when = f"약 {wait_min}분 뒤" if wait_min else "잠시 뒤"
        return (
            f"오늘 쓸 수 있는 무료 AI 사용량을 모두 썼어요. {when}에 다시 시도해주세요. "
            "그동안 옷장 보기·톤 직접 선택은 그대로 쓸 수 있어요."
        )
    if wait_min and wait_min > 1:
        return f"지금 AI 사용량이 몰렸어요. 약 {wait_min}분 뒤에 다시 시도해주세요."
    return _BUSY_MSG


def _closet_context(items: List["ClosetItem"]) -> str:
    """옷장 기억 → 프롬프트용 요약. 가진 옷 통계 + 점수 높은 순 목록."""
    if not items:
        return ""

    def lines(group):
        return [
            f"- {_item_name(it)}({it.category}): {it.fit} {it.score}점"
            for it in sorted(group, key=lambda it: it.score, reverse=True)
        ]

    owned = [it for it in items if it.status == "owned"]
    parts = []
    if owned:
        good = sum(1 for it in owned if it.fit == "잘 어울림")
        meh = sum(1 for it in owned if it.fit == "애매함")
        bad = sum(1 for it in owned if it.fit == "비추천")
        parts.append(
            f"[옷장 요약 — 가진 옷]\n"
            f"총 {len(owned)}벌 · 잘 어울림 {good}벌 · 애매함 {meh}벌 · 비추천 {bad}벌 · "
            f"톤 적합도 {round(good / len(owned) * 100)}%\n\n"
            f"[가진 옷 — 점수 높은 순]\n" + "\n".join(lines(owned))
        )
    return "\n\n".join(parts)


@router.post("")
@limiter.limit("15/minute")
async def agent_chat(request: Request, req: AgentRequest, session_id: str = Depends(get_session_id)):
    async def generate():
        user_tone = get_user_tone(session_id)
        has_tone = user_tone is not None
        history_for_ai = [{"role": m.role, "content": m.content} for m in req.history if m.msgType == "text"]

        closet_context = _closet_context(req.closetMemory)

        # ── 방금 분석한 옷 컨텍스트 (있으면 챗에 우선 주입) ──
        last_item_context = ""
        if req.lastClothing and (req.lastClothing.label or req.lastClothing.color):
            lc = req.lastClothing
            last_item_context = f"{lc.color} {lc.label} ({lc.category}) — 궁합 {lc.fit}, {lc.score}점. 사용자가 이 옷을 중심으로 답변을 기대합니다."

        # ── 버튼으로 도구를 직접 호출한 경우: LLM 판단 없이 바로 실행 ──
        if req.action == "better_color":
            lc = req.lastClothing
            if not (has_tone and lc and lc.colorHex):
                yield _sse("text", {"content": "먼저 옷 사진을 분석해야 대안 색을 찾아드릴 수 있어요."})
                yield _sse("actions", {"content": "", "buttons": [{"label": "옷 사진 올리기", "action": "clothing"}]})
                yield "data: [DONE]\n\n"
                return
            yield _sse("thinking", {
                "step": "act",
                "label": "더 잘 받는 색 찾기",
                "detail": f"{lc.color} {lc.label}의 색과 {user_tone.get('season', '')} 베스트 팔레트의 거리(Delta-E)를 비교합니다",
            })
            alts = find_alternative_colors_for_item(lc.model_dump(), user_tone)
            if alts:
                yield _sse("alt_colors", {"content": "", "data": {
                    "label": lc.label, "color": lc.color, "colorHex": lc.colorHex, "alternatives": alts,
                }})
                yield _sse("text", {"content": f"{lc.color} {lc.label} 대신 고를 만한 색 {len(alts)}가지예요. 같은 디자인을 이 색으로 찾아보세요."})
            else:
                yield _sse("text", {"content": "대안 색을 계산하지 못했어요. 다른 옷으로 다시 시도해주세요."})
            yield _sse("actions", {"content": "", "buttons": [{"label": "다른 옷 분석", "action": "clothing"}]})
            yield "data: [DONE]\n\n"
            return

        # ── 이미지가 있는 경우: 항상 AI가 이미지를 보고 판단 ──
        if req.image:
            yield _sse("thinking", {"step": "perceive", "label": "사진 분석 중", "detail": "주요 피사체와 사용자 의도를 파악하고 있어요"})
            decide_hit = False
            try:
                decision, decide_hit = await asyncio.to_thread(
                    agent_decide_cached, req.message, req.image, has_tone, user_tone, history_for_ai, closet_context, req.imageIntent
                )
            except Exception as e:
                logger.warning("agent_decide failed: %s", e)
                fallback = "analyze_clothing" if (has_tone and req.imageIntent == "clothing") else ("analyze_tone" if not has_tone else "analyze_clothing")
                decision = {
                    "intent": fallback,
                    "reasoning": (
                        "AI 사용량이 몰려 판단을 건너뛰고, 사용자가 고른 메뉴 기준으로 진행합니다."
                        if _is_quota_error(e)
                        else "AI 판단이 지연돼 사용자가 고른 메뉴 기준으로 진행합니다."
                    ),
                    "confidence": "낮음",
                }

            raw_intent = decision.get("intent", "chat")
            reasoning = decision.get("reasoning", "")
            confidence = decision.get("confidence", "보통")

            # 의도 → 사람 친화적 라벨 매핑
            intent_label = {
                "analyze_tone": "퍼스널 톤 분석",
                "analyze_clothing": "옷 궁합 분석",
                "find_better_color": "옷 분석 + 더 잘 받는 색 찾기",
                "request_clarification": "사진 다시 요청",
                "chat": "대화로 이어가기",
            }.get(raw_intent, raw_intent)

            yield _sse("thinking", {
                "step": "decide",
                "label": f"판단 완료 → {intent_label}",
                "detail": (reasoning or "(이유 없음)") + ("\n(같은 사진이라 이전 판단 재사용 · AI 호출 0회)" if decide_hit else ""),
                "confidence": confidence,
            })

            if raw_intent == "analyze_tone":
                async for ev in _run_tone():
                    yield ev
            elif raw_intent in ("analyze_clothing", "find_better_color"):
                # find_better_color: 사진 속 옷을 먼저 분석한 뒤 대안 색 체이닝을 바로 실행
                forced = "find_better_color" if raw_intent == "find_better_color" else None
                async for ev in _run_clothing(forced):
                    yield ev
            elif raw_intent == "request_clarification":
                ask = decision.get("ask") or "사진을 다시 올려주세요. 얼굴이 잘 보이는 셀카 또는 옷이 또렷하게 보이는 사진이 좋아요."
                yield _sse("text", {"content": ask})
                buttons = [{"label": "얼굴 사진 다시 올리기", "action": "upload_tone"}]
                if has_tone:
                    buttons.append({"label": "옷 사진 다시 올리기", "action": "clothing"})
                yield _sse("actions", {"content": "", "buttons": buttons})
            else:
                text = decision.get("text") or reasoning or "이 사진으로 무엇을 하고 싶으신가요? 톤 분석 또는 옷 궁합 분석이 가능해요."
                yield _sse("text", {"content": text})
                buttons = [{"label": "얼굴 사진 올리기", "action": "upload_tone"}]
                if has_tone:
                    buttons.append({"label": "옷 사진 올리기", "action": "clothing"})
                yield _sse("actions", {"content": "", "buttons": buttons})
            yield "data: [DONE]\n\n"
            return

        # ── 텍스트만: 톤이 없으면 안내, 있으면 스타일 채팅 ──
        if not req.message.strip():
            yield _sse("text", {"content": "안녕하세요! 무엇을 도와드릴까요?"})
            yield "data: [DONE]\n\n"
            return

        if not has_tone:
            yield _sse("text", {"content": "옷 톤 궁합을 봐드리려면 먼저 퍼스널 톤 분석이 필요해요. 얼굴 사진을 올리거나 톤을 직접 골라주세요."})
            yield _sse("actions", {"content": "", "buttons": [
                {"label": "얼굴 사진 올리기", "action": "upload_tone"},
                {"label": "톤 직접 선택하기", "action": "select_tone"},
                {"label": "데모 톤으로 체험", "action": "demo_seed"},
            ]})
            yield "data: [DONE]\n\n"
            return

        # ── 어떤 내 데이터를 근거로 답할지 노출 (근거 기반 답변임을 보여줌) ──
        grounds = [user_tone.get('season', '') or '저장된 톤']
        owned_n = sum(1 for it in req.closetMemory if it.status == "owned")
        if owned_n:
            grounds.append(f"옷장 {owned_n}벌")
        if last_item_context:
            grounds.append(f"방금 분석한 {req.lastClothing.color} {req.lastClothing.label}".strip())
        yield _sse("thinking", {
            "step": "perceive",
            "label": "내 데이터 기반으로 답변",
            "detail": "참고: " + " · ".join(grounds),
        })

        # ── 스타일 채팅: Gemini 스트림을 청크 단위로 그대로 흘려보냄 ──
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def _worker():
            try:
                for chunk in chat_stream(
                    message=req.message,
                    history=history_for_ai,
                    use_closet=False,
                    user_tone=user_tone,
                    closet_context=closet_context,
                    last_item_context=last_item_context,
                ):
                    if chunk.text:
                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", chunk.text))
            except Exception as e:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", e))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

        worker = asyncio.create_task(asyncio.to_thread(_worker))
        sent_any = False
        while True:
            kind, payload = await queue.get()
            if kind == "chunk":
                sent_any = True
                yield _sse("text_chunk", {"content": payload})
            elif kind == "error":
                logger.warning("chat_stream failed: %s", payload)
                if sent_any:
                    msg = "\n\n(답변이 중간에 끊겼어요. 다시 질문해주세요.)"
                elif _is_quota_error(payload):
                    msg = _busy_msg(payload)
                else:
                    msg = "답변을 만드는 중 오류가 발생했어요. 잠시 후 다시 시도해주세요."
                yield _sse("text_chunk" if sent_any else "text", {"content": msg})
            else:
                break
        await worker

        yield "data: [DONE]\n\n"

    # ── 톤 분석 실행 ──
    async def _run_tone():
        yield _sse("thinking", {
            "step": "act",
            "label": "드레이핑 시뮬레이션 시작",
            "detail": "웜/쿨 6장 → 시즌 8장 드레이프를 사진에 합성해 비교합니다",
        })
        try:
            result, hit = await asyncio.to_thread(analyze_tone_cached, req.image)
            if hit:
                yield _sse("thinking", {"step": "act", "label": "이전 분석 재사용", "detail": "같은 사진을 이미 분석했어요. 결과를 그대로 가져옵니다 (AI 호출 0회)"})
        except Exception as e:
            logger.warning("analyze_tone failed: %s", e)
            yield _sse("text", {"content": _busy_msg(e) if _is_quota_error(e) else "톤 분석 중 오류가 났어요. 잠시 후 다시 시도하거나, 톤을 직접 골라주세요."})
            yield _sse("actions", {"content": "", "buttons": [
                {"label": "얼굴 사진 다시 올리기", "action": "upload_tone"},
                {"label": "톤 직접 선택하기", "action": "select_tone"},
            ]})
            return

        if result.get("error"):
            yield _sse("text", {"content": result.get("message", "분석에 실패했어요. 얼굴이 잘 보이는 사진으로 다시 시도해주세요.")})
            yield _sse("actions", {"content": "", "buttons": [
                {"label": "얼굴 사진 다시 올리기", "action": "upload_tone"},
                {"label": "톤 직접 선택하기", "action": "select_tone"},
            ]})
            return

        save_data = {k: v for k, v in result.items() if k != "drapeImages"}
        save_user_tone(session_id, save_data)

        yield _sse("tone_result", {
            "content": "",
            "data": {
                "season": result.get("season", ""),
                "undertone": result.get("undertone", ""),
                "brightness": result.get("brightness", ""),
                "saturation": result.get("saturation", ""),
                "confidence": result.get("confidence", ""),
                "description": result.get("description", ""),
                "bestColors": result.get("bestColors", []),
                "worstColors": result.get("worstColors", []),
            },
        })

        season = result.get("season", "")
        yield _sse("text", {"content": f"{season}으로 분석됐어요. 이제 옷 사진을 올리면 톤이랑 맞는지 바로 봐드릴게요."})
        yield _sse("actions", {"content": "", "buttons": [
            {"label": "옷 사진 분석", "action": "clothing"},
            {"label": "내 옷장 보기", "action": "open_closet"},
        ]})

    # ── 옷 궁합 분석 + reflect 체이닝 ──
    async def _run_clothing(forced_tool: Optional[str] = None):
        user_tone = get_user_tone(session_id)
        if not user_tone:
            yield _sse("text", {"content": "옷 궁합을 보려면 먼저 퍼스널 톤이 필요해요. 얼굴 사진을 올리거나 톤을 직접 골라주세요."})
            yield _sse("actions", {"content": "", "buttons": [
                {"label": "얼굴 사진 올리기", "action": "upload_tone"},
                {"label": "톤 직접 선택하기", "action": "select_tone"},
            ]})
            return

        yield _sse("thinking", {
            "step": "act",
            "label": "옷 궁합 분석 시작",
            "detail": f"옷 색상 추출 → {user_tone.get('season', '')}과의 거리 계산 (CIELAB Delta-E)",
        })

        try:
            result, hit = await asyncio.to_thread(analyze_clothing_cached, req.image, user_tone)
            if hit:
                yield _sse("thinking", {"step": "act", "label": "이전 분석 재사용", "detail": "같은 사진·같은 톤으로 이미 분석했어요. 결과를 그대로 가져옵니다 (AI 호출 0회)"})
        except Exception as e:
            logger.warning("analyze_clothing failed: %s", e)
            yield _sse("text", {"content": _busy_msg(e) if _is_quota_error(e) else "옷 분석 중 오류가 났어요. 옷이 또렷하게 보이는 사진으로 다시 시도해주세요."})
            yield _sse("actions", {"content": "", "buttons": [{"label": "옷 사진 다시 올리기", "action": "clothing"}]})
            return

        variants = result.get("variants") or []
        if variants:
            yield _sse("thinking", {
                "step": "perceive",
                "label": f"색상 옵션 {len(variants)}가지 발견",
                "detail": "같은 디자인의 " + " · ".join(f"{v['name']} {v['score']}점" for v in variants)
                          + f" — 색마다 {user_tone.get('season', '내 톤')}과 따로 비교했어요",
            })
        result["userSeason"] = user_tone.get("season", "")
        result["toneKey"] = tone_key(user_tone)  # 옷장에 넣을 때 어느 톤 기준 점수인지 남긴다
        yield _sse("clothing_result", {"content": "", "data": result})

        score = result.get("score", 50)
        label = result.get("label", "이 아이템")
        color = result.get("color", "")
        closet_context = _closet_context(req.closetMemory)

        # ── Reflection 단계: 결과를 보고 후속 도구 호출 여부 결정 ──
        if forced_tool:
            chained_tool = forced_tool
            reflect_reason = "사용자가 더 잘 받는 색을 요청해서 분석 직후 대안 색을 바로 찾습니다."
        elif (rule := _rule_reflect(result, req.closetMemory or [])) is not None:
            # 점수로 답이 분명한 경우 — AI 판단 없이 규칙으로 (호출 1회 절약)
            chained_tool, reflect_reason = rule
            yield _sse("thinking", {
                "step": "reflect",
                "label": "결과 돌아보기 · 규칙으로 판단",
                "detail": f"{score}점은 판단이 분명한 구간이라 AI 호출 없이 정해진 기준으로 결정했어요.",
            })
        else:
            yield _sse("thinking", {
                "step": "reflect",
                "label": "후속 도움 판단 중 · AI 판단",
                "detail": f"{score}점은 애매한 구간(50~74점)이라 AI가 결과와 옷장을 보고 후속 제안 여부를 판단합니다.",
            })
            try:
                reflection = await asyncio.to_thread(agent_reflect, result, user_tone, closet_context)
                chained_tool = reflection.get("tool", "none") if reflection.get("chain") else "none"
                reflect_reason = reflection.get("reasoning", "")
            except Exception as e:
                logger.warning("agent_reflect failed: %s", e)
                chained_tool = "none"
                reflect_reason = "후속 판단을 건너뛰고 결과만 전달합니다. 필요하면 아래 버튼으로 대안 색을 볼 수 있어요."

        chain_label = {
            "find_better_color": "→ 대안 색 자동 제시",
            "suggest_closet_match": "→ 옷장 중복 안내",
        }.get(chained_tool, "→ 추가 제안 없이 결과만 전달")
        yield _sse("thinking", {
            "step": "decide",
            "label": f"돌아보기 완료 {chain_label}",
            "detail": reflect_reason,
        })

        if chained_tool == "find_better_color":
            alts = find_alternative_colors_for_item(result, user_tone)
            if alts:
                yield _sse("alt_colors", {
                    "content": "",
                    "data": {
                        "label": label,
                        "color": color,
                        "colorHex": result.get("colorHex", ""),
                        "alternatives": alts,
                    },
                })
                yield _sse("text", {"content": f"이 {color} {label} 대신 고를 만한 잘 받는 색 {len(alts)}가지를 골라봤어요. 같은 디자인을 이 색으로 찾아보세요."})
            else:
                yield _sse("text", {"content": f"이 {color} {label}은 톤과 충돌이 좀 있어요. 다른 색을 시도해보세요."})
            yield _sse("actions", {"content": "", "buttons": [
                {"label": "다른 옷 분석", "action": "clothing"},
                _SAVE_BUTTON,
            ]})
            return

        if chained_tool == "suggest_closet_match":
            closet_matches = find_closet_match_for_item(result, req.closetMemory or [])
            if closet_matches:
                yield _sse("closet_match", {"content": "", "data": {"label": label, "matches": closet_matches}})
                yield _sse("text", {"content": f"잘 받는 색이지만, 옷장에 비슷한 {color} 옷이 {len(closet_matches)}벌 있어요. 사기 전에 한 번 더 생각해보세요."})
            else:
                yield _sse("text", {"content": "잘 받는 아이템이에요. 옷장에 비슷한 옷도 없어서 새로 들이기 좋아요."})
        elif score < 50:
            yield _sse("text", {"content": f"이 {color} {label}은 톤과 충돌이 좀 있어요. 얼굴에서 먼 하의·소품으로 쓰면 부담이 덜해요."})
        elif score < 75:
            yield _sse("text", {"content": "애매한 정도예요. 얼굴 가까이에 잘 받는 색을 함께 두면 보완돼요."})
        else:
            yield _sse("text", {"content": "잘 받는 아이템이에요."})
        yield _sse("actions", {"content": "", "buttons": [
            {"label": "다른 옷 분석", "action": "clothing"},
            {"label": "더 잘 받는 색 보기", "action": "better_color"} if score < 75 else {"label": "내 옷장 보기", "action": "open_closet"},
            _SAVE_BUTTON,
        ]})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
