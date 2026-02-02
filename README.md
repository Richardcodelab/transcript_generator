# 녹취록 RAG 시스템

AI 기반 회의 녹취록 분석 및 질의응답 시스템 (Retrieval-Augmented Generation)

## 기능

- **녹취록 업로드**: 텍스트 직접 입력 또는 파일(.txt, .md) 업로드
- **RAG 기반 질의응답**: 업로드된 녹취록을 기반으로 자연어 질문에 답변
- **문서 요약**: 회의 유형별 맞춤 요약 생성
- **프롬프트 생성**: 회의 유형에 맞는 축약 프롬프트 자동 생성
- **문서 관리**: 저장된 녹취록 조회 및 삭제

## 기술 스택

- **Backend**: FastAPI, Python 3.9+
- **Vector Store**: ChromaDB
- **Embeddings**: Sentence-Transformers (다국어 지원)
- **LLM**: OpenAI GPT 또는 Anthropic Claude
- **Frontend**: HTML5, CSS3, Vanilla JavaScript

## 설치

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
```

`.env` 파일을 편집하여 API 키를 설정하세요:

```env
# OpenAI 또는 Anthropic API 키 (최소 하나 필요)
OPENAI_API_KEY=your-api-key
ANTHROPIC_API_KEY=your-api-key

# LLM 제공자 선택
LLM_PROVIDER=openai  # 또는 anthropic
LLM_MODEL=gpt-4o-mini
```

### 3. 서버 실행

```bash
python main.py
```

또는 uvicorn 직접 실행:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

서버가 시작되면 http://localhost:8000 에서 웹 인터페이스에 접근할 수 있습니다.

## 프로젝트 구조

```
transcript_generator/
├── main.py                 # FastAPI 서버
├── config.py               # 설정 관리
├── requirements.txt        # Python 의존성
├── .env.example           # 환경 변수 템플릿
├── transcript_generator.html  # 프론트엔드 UI
├── rag/                    # RAG 모듈
│   ├── __init__.py
│   ├── document_processor.py  # 문서 청킹
│   ├── embeddings.py          # 임베딩 생성
│   ├── vector_store.py        # ChromaDB 래퍼
│   └── rag_pipeline.py        # RAG 파이프라인
└── data/
    ├── transcripts/        # 원본 녹취록 저장 (선택)
    └── vectordb/           # ChromaDB 데이터
```

## API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| GET | `/` | 웹 인터페이스 |
| GET | `/health` | 서버 상태 확인 |
| POST | `/api/transcripts/upload` | 텍스트 업로드 |
| POST | `/api/transcripts/upload-file` | 파일 업로드 |
| POST | `/api/query` | RAG 질의 |
| POST | `/api/summarize` | 문서 요약 |
| GET | `/api/transcripts` | 문서 목록 |
| DELETE | `/api/transcripts/{id}` | 문서 삭제 |
| GET | `/api/stats` | 시스템 통계 |

## 사용 예시

### 녹취록 업로드

```python
import requests

response = requests.post(
    "http://localhost:8000/api/transcripts/upload",
    json={
        "text": "[김 연구원]: 프로젝트 진행 상황을 보고드리겠습니다...",
        "title": "2024년 1월 연구 회의",
        "meeting_type": "연구 프로젝트 회의"
    }
)
print(response.json())
```

### RAG 질의

```python
response = requests.post(
    "http://localhost:8000/api/query",
    json={
        "query": "회의에서 결정된 주요 사항은 무엇인가요?",
        "top_k": 5
    }
)
print(response.json()["answer"])
```

## 설정 옵션

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `LLM_PROVIDER` | openai | LLM 제공자 (openai/anthropic) |
| `LLM_MODEL` | gpt-4o-mini | 사용할 모델 |
| `EMBEDDING_MODEL` | paraphrase-multilingual-MiniLM-L12-v2 | 임베딩 모델 |
| `CHUNK_SIZE` | 500 | 청크 크기 (문자) |
| `CHUNK_OVERLAP` | 50 | 청크 오버랩 |
| `TOP_K` | 5 | 검색 결과 수 |

## 지원 회의 유형

- 연구 프로젝트 회의
- FGI (포커스 그룹 인터뷰)
- 정책포럼/학술포럼
- 킥오프 미팅
- 문제해결/이슈 대응
- 정기 업무회의
- 전략/기획 회의
- 국제협력 회의

## 라이선스

MIT License
