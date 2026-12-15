# PaletteFit

> **얼굴 사진으로 퍼스널 컬러를 진단하고, 옷장과 사고 싶은 옷의 톤 궁합을 알려주는 AI 에이전트**
> 코디를 대신 짜주지 않습니다. 사용자가 직접 옷을 고를 때 옆에서 "이 옷 잘 맞나?", "내 옷장에서 잘 받는 옷은?"을 빠르게 알려주는 진단·매칭 도구.

## 저장소

| | 저장소 |
|---|---|
| Frontend (Next.js) | https://github.com/gnuoynim/PaletteFit_Frontend |
| Backend (FastAPI) | https://github.com/gnuoynim/PaletteFit_Backend |

두 저장소의 README는 같은 내용입니다. 아래 실행 방법은 두 저장소를 `PaletteFit/` 아래에 `backend/`, `frontend/` 로 나란히 클론한 구조를 기준으로 합니다.

## 한 줄 요약

> "단순 챗봇이 아니라, **사진을 보고 무엇을 분석할지 스스로 결정**하는 AI 에이전트."

---

## 핵심 차별점

| | 일반 퍼스널컬러 앱 | **PaletteFit** |
|---|---|---|
| 시즌 판별 | 단일 호출로 4시즌 중 하나 단정 | **2단계 드레이핑**: 웜/쿨 6장 → 시즌 8장 비교 |
| 추천 색상 | 시즌별 동일한 하드코딩 팔레트 | **사용자 사진 기반 AI 맞춤 팔레트** (best 8 / worst 4 + 이유) |
| 사진 품질 처리 | 무시하고 분석 강행 | **6축 품질 평가** (조명·가림·메이크업·해상도·피부·배경) → 신뢰도 강등 |
| 불확실성 | 무조건 "당신은 X톤" | `"불확실"`, `"판별불가"`를 1급 결과로 처리 |
| 옷 궁합 점수 | 색이름 매칭 | **CIELAB 온도감·밝기·선명도 + CIEDE2000 거리** (항목별 근거 공개) |
| 의도 판단 | 메뉴/버튼으로 사용자가 선택 | **AI 에이전트가 사진·맥락 보고 도구 선택**, reasoning + confidence 노출 |

---

## 아키텍처

```mermaid
graph TB
    User[👤 사용자]

    subgraph Frontend["Frontend · Next.js 16"]
        UI[메인 에이전트 UI<br/>Thinking 카드/결과 카드]
        SID[localStorage<br/>Session UUID + 옷장 메모리]
    end

    subgraph Backend["Backend · FastAPI"]
        AGENT[/agent — 의도 분기<br/>SSE 스트리밍/]
        TONE[/tone — 2단계 드레이핑/]
        CLOTH[/closet — Delta-E 궁합 분석/]
        DEMO[/demo — 데모 시드/]
    end

    subgraph AI["AI Layer · Gemini 3.5 Flash"]
        DECIDE[agent_decide<br/>Function Calling +<br/>Thinking Mode]
        DRAPE[analyze_tone<br/>품질평가 + 드레이프 합성]
        FIT[analyze_clothing<br/>OpenCV 색추출 + LAB 매칭]
        FEEDBACK[feedback / chat_stream<br/>톤·옷장 Q&A]
    end

    subgraph Storage["Storage"]
        FS[(data/users/{session}/<br/>tone.json)]
    end

    User --> UI
    UI <-->|X-Session-Id| AGENT
    UI <-->|X-Session-Id| TONE
    UI <-->|X-Session-Id| CLOTH
    UI <-->|X-Session-Id| DEMO

    AGENT --> DECIDE
    AGENT --> DRAPE
    AGENT --> FIT
    AGENT --> FEEDBACK

    TONE --> DRAPE
    CLOTH --> FIT
    DRAPE --> FS
    DEMO --> FS

    SID -.동기화.-> AGENT
```

### 에이전트 의사결정 흐름

```mermaid
sequenceDiagram
    participant U as 사용자
    participant F as 프론트
    participant A as /agent
    participant G as Gemini

    U->>F: 사진 + (선택) 메시지
    F->>A: POST + X-Session-Id
    A-->>F: SSE [thinking: "👁 관찰 — 사진 분석 중"]
    A->>G: agent_decide(image, tone_state, history, closet)
    Note over G: thinking_budget=512<br/>function_calling
    G-->>A: {intent, reasoning, confidence}
    A-->>F: SSE [thinking: "🧠 판단 → 옷 궁합 분석 (높음)<br/>Reasoning: 행거에 걸린 셔츠 사진..."]
    A-->>F: SSE [thinking: "⚡ 실행 — Delta-E 거리 계산"]
    A->>G: analyze_clothing(image, user_tone)
    G-->>A: 결과 카드 데이터
    A-->>F: SSE [clothing_result]
    alt 50~74점 (애매한 구간)
        A->>G: agent_reflect(result, tone, closet)
        G-->>A: {chain, tool, reasoning}
    else 50점 미만 · 75점 이상
        Note over A: _rule_reflect — 규칙으로 결정 (LLM 호출 0회)
    end
    A-->>F: SSE [thinking: "🔁 돌아보기 → 대안 색 자동 제시"]
    A-->>F: SSE [alt_colors | closet_match]
    A-->>F: SSE [actions: 후속 옵션 버튼]
```

---

## 핵심 구현 디테일

### 1. 2단계 드레이핑 ([backend/services/ai_service.py](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/ai_service.py))

전문가가 천 대본 비교하는 방식을 모사:

- **Step 0**: 얼굴 검출 가드
- **Step 1**: 웜 계열 3장 + 쿨 계열 3장 드레이프를 얼굴에 합성 → 웜/쿨 판별 (warmScore vs coolScore)
- **Step 2**: 결정된 언더톤 안에서 시즌 4장 + 시즌 4장 비교 → 최종 시즌 + **AI 맞춤 팔레트 8+4 동시 생성**
- 점수 차 ≤1점이면 자동으로 `"불확실"`로 강등 — AI가 억지 답변 못 하게 강제

### 2. 정적 프롬프트는 system_instruction 으로 분리 → 캐시 가능

- Step 1·2의 평가 원칙·반례·confidence 규칙을 [`_TONE_SYSTEM_INSTRUCTION`](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/ai_service.py)에 격리
- 입력 토큰 약 65% 감소

### 3. AI 에이전트 의사결정 + 투명성 ([backend/services/ai_service.py — `agent_decide`](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/ai_service.py))

- Gemini Function Calling으로 4가지 의도 중 선택: `analyze_tone`, `analyze_clothing`, `find_better_color`, `request_clarification`
- 모든 도구가 `reasoning`/`confidence`를 강제 파라미터로 받아 **판단 근거가 항상 응답에 담김**
- `thinking_budget=512`로 진짜 추론 단계 활성화
- 사용자가 업로드 메뉴에서 고른 의도(톤/옷)는 **강한 힌트**로만 전달 — 사진 피사체가 명백히 다르면 AI가 사진 기준으로 판단하고 이유를 밝힘
- SSE로 `perceive → decide → act → reflect` 단계가 프론트에 카드로 노출

### 3-1. Reflection·도구 체이닝 ([`agent_reflect`](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/ai_service.py))

- 옷 분석이 끝나면 에이전트가 결과를 돌아보고 후속 도구를 **스스로** 고름
  - 비추천(< 50점) → `find_better_color`: 베스트 팔레트에서 Delta-E가 가까운 대안 색 3개
  - 잘 어울림(≥ 75점) + 옷장에 비슷한 옷 → `suggest_closet_match`: 중복 구매 안내
  - 애매함(50~74점) → `agent_reflect`가 옷장 맥락을 보고 판단 (기본은 체이닝 없음 — 사용자가 버튼으로 직접 호출 가능)
- 점수 구간은 점수 산정 로직(`_score_fit`)과 같은 75/50 기준을 사용
- 버튼으로 명시 호출한 도구(`action: "better_color"`)는 LLM 판단 없이 바로 실행 — 사용자의 명확한 의도에 추론 비용을 쓰지 않음
- **판단이 분명한 구간은 규칙, 애매한 구간만 AI** (`_rule_reflect`): 50점 미만·75점 이상은 기준이 명확해 규칙으로 결정하고, 50~74점만 `agent_reflect`가 옷장 맥락까지 보고 판단 → 사진 1장당 LLM 호출 1회 절감. 어느 쪽으로 판단했는지도 카드에 표시

### 3-1-0. 옷장 = 가진 옷 기준

- 옷장은 **가진 옷** 한 목록. '+ 옷 추가'를 누르면 파일을 고르거나 사진을 끌어다 놓을 수 있다 (여러 장 한 번에)
- **중복 구매 확인은 가진 옷과** 비교 (`find_closet_match_for_item`): 색 비교는 CIELAB Delta-E ≤ 10 또는 같은 색 계열 이름
- **톤을 바꾸면 옷장 점수도 다시 매긴다**: 옷마다 점수를 매긴 톤의 지문(`toneKey` — 시즌·언더톤·밝기·선명도·베스트/워스트 색으로 만든 해시)을 저장해 두고, 지금 톤과 다른 옷만 `POST /api/closet/rescore`로 보낸다. 사진·AI 없이 저장된 옷 색으로 처음 분석과 같은 점수 계산(`_fit_breakdown`)을 다시 하고, 이유 한 줄도 같은 근거로 만든다. 톤 저장 직후, 옷장·채팅 화면을 열 때 확인한다
- 살래요·패스 결정 버튼과 '패스한 옷 기억'은 MVP 범위에서 뺐다 (화면에서 만들지 않는 상태를 서버가 기억하는 건 쓰이지 않는 코드라 함께 정리). 대신 채팅 분석 결과에 **'옷장에 추가'** 버튼 하나를 둬서, 산 옷을 사진을 다시 올리지 않고 바로 옷장에 넣는다
- **점수 끝부분 완화** (`_to_score`): 20~88점은 원점수 그대로(75·50 판정 기준 유지), 바깥은 갈수록 덜 오르고 덜 내려가 대략 6~97점 — 100·0점에 몰려 'TOP' 순서가 무의미해지거나 너무 단정적으로 보이지 않게
- **다시 매긴 옷의 설명**: 톤을 바꿔 다시 매긴 옷은 먼저 규칙 문장으로 채우고, 옷장에서 그 옷 상세 창을 열 때만 `POST /api/closet/explain`으로 AI 설명을 새로 받는다 (그 옷 하나, 같은 톤·같은 옷은 서버 메모리에 재사용)
- **톤 직접 선택은 미리보기 후 저장**: 톤 화면·채팅 시트 모두 시즌을 눌러도 바로 저장하지 않고, '저장하면 옷장 옷 N벌 점수가 다시 매겨져요' 안내와 함께 확정한다. 시즌별 기본 색은 `frontend/src/lib/seasons.ts` 한 곳에서 관리
- 톤을 바꾼 뒤 채팅에 남은 예전 분석 카드에는 '이전 톤(…) 기준 결과' 표시

### 3-1-1. 캐싱 — 시맨틱 캐싱을 쓰지 않은 이유 ([`services/cache.py`](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/cache.py))

- 비용이 큰 호출은 매번 새 사진이 입력이고, 텍스트 답은 사용자 톤·옷장·직전 대화에 묶여 있어 "비슷한 질문 → 같은 답"이 성립하지 않음. 대화형이라 "그럼 그건?" 같은 후속 질문은 문장만 같고 뜻이 달라 오답 위험이 큼
- 대신 **완전히 같은 사진 + 같은 톤**일 때만 결과를 재사용하는 exact-match LRU (재시도·같은 사진 재업로드·채팅/옷장 양쪽 분석) → AI 호출 0회
- 대화 이력 재전송 비용은 고정 프롬프트를 앞에 두는 구조로 Gemini 암묵적 컨텍스트 캐싱에 맡김

### 3-2. 근거 기반 Q&A + 실패에 강한 흐름

- **얼굴 사진 없이 체험**: '데모 톤으로 체험'을 누르면 미리 분석한 여름 쿨톤과 데모 옷장(가진 옷 5벌)이 세팅된다. 데모 옷 점수도 손으로 적지 않고 실제 옷 분석과 같은 계산(`rescore_item`)으로 매기며, 톤 분석의 '직접 선택 → 여름 쿨톤'은 데모 톤과 같은 색 팔레트를 써서 어느 쪽으로 들어와도 점수가 같다. 이후 사고 싶은 옷 사진만 올리면 실제 에이전트 루프가 돈다
- **판단 과정 타임라인**: 한 요청의 관찰→판단→실행→돌아보기 카드를 하나로 묶어, 접혀 있어도 단계 흐름과 "규칙으로 판단 · AI 호출 절약 · 지난 결정 기억" 배지가 보이게. 처음 한 번은 펼친 채로 무엇을 AI가 스스로 정했는지 설명

- 텍스트 질문은 어떤 내 데이터(톤·옷장 N벌·방금 분석한 옷)를 근거로 답하는지 카드로 먼저 보여준 뒤, Gemini 스트림을 청크 단위로 그대로 중계 (첫 글자까지 1초 이내)
- 판단 단계가 실패하거나 AI 사용량 한도(429)에 걸려도 사용자가 고른 메뉴 기준으로 분석을 이어가고, 한도 초과는 "잠시 후 다시" 안내로 구분

### 4. 옷 궁합 점수 — 온도감·밝기·선명도 + CIEDE2000

- OpenCV로 옷 영역에서 대표색 추출 ([`_extract_color_features`](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/ai_service.py)). AI 색 검증은 같은 계열이면 이름만 바로잡고 실제로 잰 색은 유지 (CIEDE2000 > 18일 때만 교체)
- 옷 색을 CIELAB에서 숫자 세 개로 잰다: **온도감**(색상각 → -1 차가움 ~ +1 따뜻함, 채도가 낮을수록 약해짐), **밝기**(L\*), **선명도**(C\*)
- 내 톤은 축마다 '잘 받는 범위'를 갖는다. 시즌 기본값에 톤 분석의 밝기(라이트/딥)·선명도(클리어/소프트) 판정을 우선 적용. 겨울은 검정·순백 같은 무채색 대비도 허용
- 점수 = 50 + 온도감(±22) + 밝기(±12) + 선명도(±10) + 팔레트(베스트와 닮음 +25 / 워스트와 닮음 −35, CIEDE2000 < 15부터 가까울수록 커짐). 얼굴에서 먼 하의·신발·소품은 가감점을 비율로 줄임
- 항목별 가감점·눈금 위치·한 줄 해설을 그대로 화면에 보여주고(`toneCompare`), 해설 LLM에도 같은 근거를 넘겨 점수와 다른 말을 못 하게 함
- 범위를 벗어난 색은 같은 색상각에서 밝기·선명도만 내 범위로 옮긴 '내 톤 버전'을 계산해 제안 (점수가 8점 이상 오를 때만). 온도감이 반대면 가장 가까운 베스트 컬러를 제안
- 같은 디자인의 색상 옵션이 한 사진에 여러 개면 색마다 따로 점수를 매겨 추천 색을 고름

### 5. 세션 격리 — 인증 없이 멀티유저

- 프론트가 `crypto.randomUUID()`로 세션 ID 발급 → localStorage 저장
- 모든 API 호출에 `X-Session-Id` 헤더 자동 첨부
- 백엔드는 `data/users/{session_id}/tone.json` 으로 격리 저장
- 인증 UI 없이 브라우저당 자동 격리 (데모용 단순화)

---

## 테스트

### 무엇을 검증하나

커버리지 숫자를 채우는 것보다 **에이전트 설계가 의도대로 동작하는지**를 확인하는 데 초점을 둔 테스트입니다.

- Perceive → Decide → Act → Reflect 순서와 SSE 이벤트
- 규칙 판단과 LLM 판단의 분리 — 점수 경계 0 · 49 · 50 · 60 · 74 · 75 · 100
- 옷장 메모리(가진 옷)와 개인화 — 중복 구매 확인, 톤을 바꾸면 옷장 점수 다시 매기기
- Exact-match 캐시와 실제 AI 호출 수
- Gemini 오류·사용량 한도(429)에서의 Fallback
- 세션 격리

### Gemini는 Fake로 — Mock 경계는 한 곳

- Gemini 네트워크 호출 지점(`services.ai_service._get_client`)만 `FakeGemini`로 바꿉니다. 프롬프트 조립, 응답 파싱, 라우터 분기, 캐시, OpenCV 색 추출, Delta-E 점수, 세션 저장소는 **실제 코드가 실행**됩니다.
- Fake는 호출 종류(의도 판단 · 카테고리 · 색 검증 · 설명 · Reflection · 톤 1/2단계 · 채팅)를 구분해 기록합니다. "LLM Reflection 0회", "캐시 적중 시 추가 호출 0회" 같은 주장을 `call_count`로 직접 확인합니다.
- 실제 `genai.Client`를 만들면 테스트가 즉시 실패하고, API 키도 더미 값입니다 → 네트워크·API 비용 0.
- 세션 저장소는 테스트마다 임시 디렉토리, 캐시는 테스트마다 초기화. 테스트가 끝나면 실제 `data/users`가 바뀌지 않았는지 확인합니다.

> **Mock 테스트의 통과율은 AI 정확도가 아닙니다.** "Gemini가 X라고 답하면 에이전트가 올바른 도구만 실행한다"는 분기·실행 로직의 검증이며, 실제 Gemini의 이미지 인식·의도 분류 정확도는 측정하지 않습니다. 색 점수 테스트도 계산의 일관성을 확인할 뿐, 퍼스널 컬러 진단의 과학적 정확성을 입증하지 않습니다.

### 범위

| 구분 | 파일 | 검증 내용 |
|---|---|---|
| 단위 | `test_agent_decide.py` | Function Call → 의도 파싱, 의도별 실행 도구 / 실행되면 안 되는 도구, 메뉴·모델 불일치, 잘못된 도구명, 버튼 호출 시 LLM 생략 |
| 단위 | `test_reflection.py` | `_rule_reflect` 점수 경계, LLM Reflection 호출 수, `agent_reflect` 응답 정규화, 체이닝 1회 제한 |
| 단위 | `test_closet_memory.py` | 중복 검사는 가진 옷만, 색 유사 임계값(Delta-E ≤ 10), 가진 옷 요약, 잘못된 옷장 데이터 |
| 단위 | `test_cache.py` | 같은/다른 사진·톤의 적중 여부, LRU 제거, 오류 결과 미저장, 캐시 적중 후 현재 맥락 반영 |
| 단위 | `test_color_scoring.py` | Delta-E, 점수 범위(0~100)·등급 경계, 베스트/워스트 근접, 흑백·단색·2색·손상 이미지 |
| 단위 | `test_variants_and_score.py` | 색상 옵션별 점수·추천 색, 시즌별 판단 방향(여름: 스카이블루 > 크림 등), 톤 분석 밝기 우선 적용, 눈금·가감점 일관성, '내 톤 버전' 제안, CIEDE2000 검증 데이터 |
| 단위 | `test_tone_analysis.py` | 얼굴 없음, 웜/쿨 → 2단계 드레이프 선택, 점수 차 ≤ 1 불확실, 팔레트 폴백, 파싱 실패 |
| 통합 | `test_agent_flow.py` | E2E 시나리오 A~E (잘 어울림·중복 / 조건부 / 비추천 / 기억 / API 장애) |
| 통합 | `test_agent_sse.py` | SSE 형식·순서, 톤 분석 흐름, 텍스트 Q&A 스트리밍 |
| 통합 | `test_error_handling.py` | 429·Timeout·500·잘못된 JSON, 단계별 실패 시 결과 보존과 안내, 재시도 없음 |
| 통합 | `test_session_isolation.py` | 세션 간 톤 격리, 경로 조작 ID, 존재하지 않는 세션 |

테스트 이미지는 모두 Pillow로 즉석에서 만듭니다 (외부 다운로드 없음).

### 결과 (2026-12-15 로컬 측정)

- **329개: 통과 321 · 실패 0 · Skip 0 · xfail 8** (xfail = 아래 '알려진 문제'를 재현하는 테스트)
- 단위 243개 (통과 239 + xfail 4) · 통합 86개 (통과 82 + xfail 4)
- 실행 시간 약 12초 (네트워크 없음)
- 커버리지(분기 포함): `routers/agent.py` 98% · `services/ai_service.py` 92% · `services/cache.py` 100% · **전체 94%**

| 에이전트 동작 | 테스트로 확인한 결과 |
|---|---|
| 규칙 Reflection의 LLM 절감 | 대표 점수 7개(0/49/50/60/74/75/100) 중 LLM Reflection은 50·60·74에서만 호출 → 3회 (매번 호출하면 7회) |
| 버튼으로 명시한 도구 | `action: "better_color"` → Gemini 호출 0회 |
| 캐시 적중 | 같은 사진 + 같은 톤 재분석 → 옷 분석 Gemini 호출 3회 후 추가 0회. 같은 요청 전체(의도 판단 포함)도 0회 |
| 캐시 적중 후 사용자 맥락 | 분석 결과는 재사용하되, 옷장에 가진 옷을 추가하면 중복 안내가 생김 — Reflection은 캐시하지 않음 |
| 톤 변경 → 다시 매기기 | 여름 → 가을로 바꾸면 오렌지 점수↑·라벤더 점수↓, 데모 옷장 점수 = 실제 계산, AI 설명은 같은 옷·톤이면 1회만 (`test_closet_rescore.py`) |
| E2E 호출 수 | 시나리오 A·C 4회 (의도 1 + 옷 분석 3), 시나리오 B 5회 (+ Reflection 1) |

### 알려진 문제 (테스트로 재현, 코드는 아직 수정하지 않음)

`pytest.mark.xfail(strict=True)`로 남겨 두었습니다. 고치면 해당 테스트가 XPASS로 바뀌어 실패로 표시되므로 마커를 지우면 됩니다.

1. 시즌이 "불확실"(`season=None`)이면 톤 분석 완료 문구가 "None으로 분석됐어요"로 출력
2. 의도 판단 실패 시 Fallback이 '톤' 메뉴를 무시 — 톤이 있는 사용자가 셀카를 올렸는데 옷 분석이 실행됨
3. 체이닝 도구가 예외를 던지면 SSE가 `[DONE]`·오류 안내 없이 끊김 (이미 보낸 분석 결과는 남음)
4. Gemini 하위 호출이 모두 실패한 불완전 결과("기타 아이템")와 색 추출 실패 결과("알 수 없음 / 50점")가 캐시됨
5. 색 추출 실패 결과가 정상 카드로 나가고 50점이라 LLM Reflection까지 호출됨
6. 자동 체이닝의 대안 색은 베스트 팔레트 **앞 3개**만 비교 (버튼 경로는 전체 팔레트) — 같은 옷에 두 경로 결과가 다름
7. 대기 시간이 초 단위로만 오면(`retry in 3600s`) "약 1분 뒤"로 안내 (Gemini 메시지 형식에 따라 발생)

(점수 모델 개편 때 함께 해결: 불확실 시즌 톤으로 옷 분석 시 `TypeError`/500, 캐시 키에 언더톤·밝기·선명도 누락)

이 밖에 설계상 검토할 점(헤더 없는 요청이 `default` 세션을 공유 등)은 현재 동작을 기록하는 테스트로 남겼습니다.

### README와 구현의 차이

- "6축 품질 평가 → 신뢰도 강등": 코드는 품질 점수를 결과에 담기만 하고 신뢰도를 낮추지 않습니다. 강등은 프롬프트(모델 판단)에 맡겨져 있습니다.
- "베스트 팔레트에서 Delta-E가 가까운 대안 색 3개": 자동 체이닝 경로는 팔레트 앞 3개 안에서만 정렬합니다 (알려진 문제 6).
- "판단 단계가 실패해도 사용자가 고른 메뉴 기준으로": 옷 메뉴는 맞지만 톤 메뉴는 예외입니다 (알려진 문제 2).

### 한계

- Gemini의 실제 응답 품질, 이미지 인식·의도 분류 정확도는 측정하지 않습니다. 측정하려면 라벨을 붙인 실제 사진 평가셋이 따로 필요합니다.
- 테스트 이미지는 단색·2색 합성 이미지입니다. 실제 옷 사진의 조명·배경·주름은 반영하지 않습니다.
- 프론트엔드(Next.js) 자동 테스트는 없습니다. 옷장 저장 규칙(`toSummary`, 최신순 전송)은 백엔드 테스트에서 전제로만 씁니다.
- 동시성·부하·실제 네트워크에서의 SSE 끊김은 범위 밖입니다. TestClient는 스트림을 끝까지 버퍼링하므로, 부분 전송은 핸들러의 스트림을 직접 읽어 확인했습니다.
- 커버리지 수치가 높다고 로직이 맞다는 뜻은 아닙니다. 판단 근거는 위의 시나리오 검증입니다.

### 실행

API 키·네트워크 없이 실행됩니다.

```bash
cd backend
source venv/bin/activate
pip install -r requirements-dev.txt

pytest tests/ -v                 # 전체
pytest tests/unit/ -v            # 단위
pytest tests/integration/ -v     # 통합 (FastAPI → SSE)
pytest tests/ --cov=services --cov=routers --cov-report=term-missing
```

---

## 기술 스택

| 영역 | 기술 |
|---|---|
| Frontend | Next.js 16 (App Router, Turbopack), React 19, TypeScript, Tailwind v4 |
| Backend | FastAPI, Pydantic v2, SSE 스트리밍 |
| AI | Google Gemini 3.5 Flash (Function Calling, Thinking Mode, Multimodal) |
| 색공학 | OpenCV, Pillow, NumPy (CIELAB · Delta-E · KMeans) |
| 배포 | Backend: Docker → Google Cloud Run (서울) · Frontend: Vercel |

---

## 실행 방법

### 사전 요구사항

- Python 3.11+, Node 20+
- `GEMINI_API_KEY` (필수) — https://aistudio.google.com/apikey 에서 무료 발급

### 백엔드

```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # GEMINI_API_KEY 채우기
uvicorn main:app --port 8001 --reload
```

### 프론트엔드

```bash
cd frontend
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8001" > .env.local
npm run dev
```

`http://localhost:3000` 에서 인트로 모달 → "데모 시작"으로 즉시 시연 가능.

### 배포 (Google Cloud Run)

```bash
cd backend
gcloud run deploy palettefit-backend --source . --region asia-northeast3 \
  --allow-unauthenticated --memory 1Gi --min-instances 0 --max-instances 1 \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest \
  --set-env-vars "^@^ALLOWED_ORIGINS=https://palette-fit-frontend.vercel.app"
```

- Gemini 키는 Secret Manager(`gemini-api-key`)에 보관
- `--max-instances 1`: 톤 결과를 인스턴스 로컬 JSON에 저장하므로 단일 인스턴스로 고정 (데모용 단순화)

---

## 디렉토리 구조

```
PaletteFit/
├─ backend/
│  ├─ main.py                  # FastAPI 진입
│  ├─ schemas.py               # Pydantic 모델 (ColorItem 등)
│  ├─ routers/
│  │  ├─ tone.py               # 톤 분석 + 세션 저장소
│  │  ├─ closet.py             # 옷 궁합 분석
│  │  ├─ agent.py              # AI 에이전트 (의도 분기 + thinking SSE + Q&A 챗 통합)
│  │  └─ demo.py               # 데모 시드
│  ├─ services/
│  │  ├─ ai_service.py         # Gemini 호출·드레이프 합성·색추출·reflection (핵심)
│  │  └─ cache.py              # 같은 사진 재분석 방지 (exact-match LRU)
│  ├─ limiter.py               # IP 기반 rate limiting (slowapi)
│  ├─ tests/                   # pytest — unit/ · integration/ · fixtures/(Fake Gemini·테스트 데이터)
│  ├─ pytest.ini · requirements-dev.txt
│  └─ data/users/{uuid}/       # 세션별 톤 저장
├─ frontend/
│  ├─ src/app/
│  │  ├─ page.tsx              # AI 에이전트 메인
│  │  ├─ tone/                 # 톤 분석 전용 페이지
│  │  └─ closet/               # 옷장 페이지
│  ├─ src/components/
│  │  ├─ IntroModal.tsx        # 인트로 모달
│  │  ├─ ResumeModal.tsx       # 재방문 시 이어하기/새로 시작
│  │  └─ BottomNav.tsx
│  └─ src/lib/
│     ├─ api.ts                # 세션 헤더 + apiFetch 래퍼 + 옷장 저장 규칙
│     └─ image.ts              # 업로드 리사이즈 + 옷장용 썸네일
└─ README.md
```

---

## 의도적으로 안 만든 것 (데모 컨셉이라)

- 실제 사용자 인증 (세션 UUID로 대체)
- 영구 데이터베이스 (JSON 파일 사용)
- 옷장 서버 영속화 (localStorage + 요청마다 컨텍스트 전달)
- 상품 카탈로그·쇼핑몰 연동 (외부 검색으로 대체)
- 프론트엔드 자동 테스트 (테스트는 에이전트 판단이 일어나는 백엔드에 집중 — [테스트](#테스트) 참고)

이 모든 것은 **"AI 에이전트의 의사결정 흐름과 도메인 깊이를 보여주는" 포트폴리오 목적**에 집중하기 위해 의도적으로 단순화한 것입니다.

