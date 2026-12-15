"""SSE 프로토콜과 Perceive → Decide → Act → Reflect 단계 노출 (POST /api/agent)."""
import json

import pytest

from routers import tone as tone_router
from tests.conftest import SESSION_A
from tests.fixtures import data as d
from tests.fixtures.fake_gemini import CHAT, DECIDE, FACE, FunctionCall

pytestmark = pytest.mark.e2e


class TestProtocol:
    def test_headers_and_framing(self, client, headers_a, with_tone):
        with_tone()
        res = client.post("/api/agent", json={"image": d.solid_image_b64(d.SKY)}, headers=headers_a)
        assert res.headers["content-type"].startswith("text/event-stream")
        assert res.headers["cache-control"] == "no-cache"
        assert res.headers["x-accel-buffering"] == "no"
        blocks = [b for b in res.text.split("\n\n") if b]
        assert all(b.startswith("data: ") for b in blocks)
        assert blocks[-1] == "data: [DONE]" and res.text.count("[DONE]") == 1
        for b in blocks[:-1]:
            assert "type" in json.loads(b[6:])

    def test_korean_is_not_escaped(self, client, headers_a, with_tone):
        with_tone()
        res = client.post("/api/agent", json={"image": d.solid_image_b64(d.SKY)}, headers=headers_a)
        assert "사진 분석 중" in res.text and "\\uc0ac" not in res.text

    def test_clothing_flow_exposes_agent_loop_steps_in_order(self, agent, with_tone):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.MUSTARD), "closetMemory": [d.OWNED_SKY_SHIRT]})
        # 관찰 → 판단 → 실행 → 돌아보기 → 판단
        assert d.thinking_steps(ev) == ["perceive", "decide", "act", "reflect", "decide"]

    def test_every_thinking_event_has_label_and_detail(self, agent, with_tone):
        with_tone()
        _, ev = agent({"image": d.solid_image_b64(d.BEIGE)})
        for e in d.of_type(ev, "thinking"):
            assert e["label"] and isinstance(e["detail"], str)


class TestToneFlow:
    def test_tone_flow_saves_session_tone_without_drape_images(self, agent, fake_gemini, session_store):
        fake_gemini.set(DECIDE, FunctionCall("analyze_tone", {"reasoning": "셀카", "confidence": "높음"}))
        _, ev = agent({"image": d.face_like_image_b64(), "imageIntent": "tone"})

        assert [(e["type"], e.get("step")) for e in ev] == [
            ("thinking", "perceive"), ("thinking", "decide"), ("thinking", "act"),
            ("tone_result", None), ("text", None), ("actions", None), ("DONE", None)]
        data = d.of_type(ev, "tone_result")[0]["data"]
        assert data["season"] == "여름 쿨톤" and len(data["bestColors"]) == 8
        assert "drapeImages" not in data
        assert "여름 쿨톤으로 분석됐어요" in d.texts(ev)
        assert d.button_actions(ev) == ["clothing", "open_closet"]

        saved = tone_router.get_user_tone(SESSION_A)
        assert saved["season"] == "여름 쿨톤" and "drapeImages" not in saved and "analyzed_at" in saved
        assert (session_store / SESSION_A / "tone.json").exists()

    def test_same_face_photo_reuses_tone_analysis(self, agent, fake_gemini):
        fake_gemini.set(DECIDE, FunctionCall("analyze_tone", {"reasoning": "셀카", "confidence": "높음"}))
        img = d.face_like_image_b64()
        agent({"image": img})
        n_face = fake_gemini.count(FACE)
        _, ev = agent({"image": img, "message": "다시"})  # 메시지가 달라 의도 판단은 새로
        assert fake_gemini.count(FACE) == n_face
        assert any(e.get("label") == "이전 분석 재사용" for e in ev)


class TestTextOnly:
    def test_empty_message_greets_without_llm(self, agent, fake_gemini):
        _, ev = agent({"message": "   "})
        assert d.types_of(ev) == ["text", "DONE"] and fake_gemini.count() == 0

    def test_no_tone_guides_without_llm(self, agent, fake_gemini):
        _, ev = agent({"message": "내 톤 뭐야?"})
        assert d.button_actions(ev) == ["upload_tone", "select_tone", "demo_seed"]
        assert fake_gemini.count() == 0

    def test_chat_streams_chunks_after_grounds_card(self, agent, fake_gemini, with_tone):
        with_tone()
        last = {"label": "니트", "color": "베이지", "category": "상의", "fit": "애매함", "score": 54,
                "colorHex": d.BEIGE, "status": "owned"}
        _, ev = agent({
            "message": "방금 옷 왜 애매해?",
            "closetMemory": [d.OWNED_SKY_SHIRT, d.OWNED_LAVENDER, d.PASSED_MUSTARD_KNIT],
            "lastClothing": last,
            "history": [{"role": "user", "content": "안녕", "msgType": "text"},
                        {"role": "assistant", "content": "[카드]", "msgType": "clothing_result"}],
        })
        assert d.types_of(ev) == ["thinking", "text_chunk", "text_chunk", "DONE"]
        grounds = ev[0]["detail"]
        assert grounds == "참고: 여름 쿨톤 · 옷장 2벌 · 방금 분석한 베이지 니트"  # 예전 패스 기록은 세지 않는다
        assert "".join(e["content"] for e in d.of_type(ev, "text_chunk")) == "안녕하세요, 여름 쿨톤이시네요."

        req = fake_gemini.last(CHAT)
        assert "[방금 분석한 옷 — 우선 활용]" in req.text and "머스터드 니트" not in req.text  # 예전 패스 기록은 빠짐
        assert "[카드]" not in req.text  # 텍스트가 아닌 메시지는 이력에서 제외
        assert fake_gemini.count() == 1
