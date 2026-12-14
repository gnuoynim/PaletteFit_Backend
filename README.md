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
| 옷 궁합 점수 | 색이름 매칭 | **CIELAB Delta-E 거리** (색공학적 정확) |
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
- SSE로 `perceive → decide → act` 3단계가 프론트에 카드로 노출

### 4. 옷 궁합 점수 — CIELAB Delta-E 기반

- OpenCV로 옷 영역에서 dominant 색상 추출 ([`_extract_color_features`](https://github.com/gnuoynim/PaletteFit_Backend/blob/main/services/ai_service.py))
- 사용자 톤의 best/worst 색상과 **LAB 공간에서 색차(Delta-E)** 계산
- Delta-E < 22 ≈ 비슷, < 25 ≈ 눈에 띄게 다름 (지각적 색차 기준)

### 5. 세션 격리 — 인증 없이 멀티유저

- 프론트가 `crypto.randomUUID()`로 세션 ID 발급 → localStorage 저장
- 모든 API 호출에 `X-Session-Id` 헤더 자동 첨부
- 백엔드는 `data/users/{session_id}/tone.json` 으로 격리 저장
- 인증 UI 없이 브라우저당 자동 격리 (데모용 단순화)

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
│  │  └─ ai_service.py         # Gemini 호출·드레이프 합성·색추출·reflection (핵심)
│  ├─ limiter.py               # IP 기반 rate limiting (slowapi)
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
│  └─ src/lib/api.ts           # 세션 헤더 + apiFetch 래퍼
└─ README.md
```

---

## 의도적으로 안 만든 것 (데모 컨셉이라)

- 실제 사용자 인증 (세션 UUID로 대체)
- 영구 데이터베이스 (JSON 파일 사용)
- 옷장 서버 영속화 (localStorage + 요청마다 컨텍스트 전달)
- 상품 카탈로그·쇼핑몰 연동 (외부 검색으로 대체)
- 테스트 커버리지

이 모든 것은 **"AI 에이전트의 의사결정 흐름과 도메인 깊이를 보여주는" 포트폴리오 목적**에 집중하기 위해 의도적으로 단순화한 것입니다.
