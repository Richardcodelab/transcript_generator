"""
FastAPI server for the RAG-based Transcript Analysis System.
"""
import os
import uuid
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import settings
from rag import RAGPipeline, DocumentProcessor, EmbeddingManager, VectorStore


# Global RAG pipeline instance
rag_pipeline: Optional[RAGPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup RAG pipeline."""
    global rag_pipeline

    # Initialize components
    embedding_manager = EmbeddingManager(model_name=settings.embedding_model)
    document_processor = DocumentProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    vector_store = VectorStore(
        persist_directory=settings.vectordb_path,
        collection_name=settings.collection_name,
        embedding_manager=embedding_manager
    )

    rag_pipeline = RAGPipeline(
        vector_store=vector_store,
        document_processor=document_processor,
        embedding_manager=embedding_manager,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        top_k=settings.top_k,
        openai_api_key=settings.openai_api_key,
        anthropic_api_key=settings.anthropic_api_key
    )

    print(f"RAG Pipeline initialized with {vector_store.count()} chunks")
    yield

    # Cleanup
    print("Shutting down RAG Pipeline")


app = FastAPI(
    title="녹취록 RAG 시스템",
    description="회의 녹취록 분석 및 질의응답을 위한 RAG 시스템",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models for API
class TranscriptUpload(BaseModel):
    """Request model for transcript upload."""
    text: str
    title: Optional[str] = None
    meeting_type: Optional[str] = None
    metadata: Optional[dict] = None


class QueryRequest(BaseModel):
    """Request model for RAG query."""
    query: str
    document_id: Optional[str] = None
    top_k: Optional[int] = 5


class SummaryRequest(BaseModel):
    """Request model for transcript summary."""
    document_id: str
    meeting_type: Optional[str] = None
    custom_prompt: Optional[str] = None


class QueryResponse(BaseModel):
    """Response model for RAG query."""
    answer: str
    sources: List[dict]
    query: str


class UploadResponse(BaseModel):
    """Response model for transcript upload."""
    document_id: str
    chunks_created: int
    message: str


class StatsResponse(BaseModel):
    """Response model for stats."""
    total_chunks: int
    collections: List[str]


# API Endpoints
@app.get("/")
async def root():
    """Serve the main HTML page."""
    return FileResponse("transcript_generator.html")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "chunks": rag_pipeline.get_stats()["total_chunks"]}


@app.post("/api/transcripts/upload", response_model=UploadResponse)
async def upload_transcript(request: TranscriptUpload):
    """
    Upload and process a transcript.
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="텍스트가 비어있습니다.")

    document_id = str(uuid.uuid4())

    metadata = request.metadata or {}
    metadata["title"] = request.title or f"Transcript-{document_id[:8]}"
    metadata["meeting_type"] = request.meeting_type

    try:
        chunks_created = rag_pipeline.ingest_transcript(
            text=request.text,
            document_id=document_id,
            metadata=metadata,
            use_speaker_context=True
        )

        return UploadResponse(
            document_id=document_id,
            chunks_created=chunks_created,
            message=f"녹취록이 성공적으로 업로드되었습니다. ({chunks_created}개 청크 생성)"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/transcripts/upload-file", response_model=UploadResponse)
async def upload_transcript_file(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    meeting_type: Optional[str] = Form(None)
):
    """
    Upload a transcript file (.txt).
    """
    if not file.filename.endswith(('.txt', '.md')):
        raise HTTPException(
            status_code=400,
            detail="지원되지 않는 파일 형식입니다. .txt 또는 .md 파일만 지원됩니다."
        )

    content = await file.read()
    try:
        text = content.decode('utf-8')
    except UnicodeDecodeError:
        try:
            text = content.decode('cp949')  # Korean encoding fallback
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="파일 인코딩을 인식할 수 없습니다.")

    document_id = str(uuid.uuid4())

    metadata = {
        "title": title or file.filename,
        "meeting_type": meeting_type,
        "filename": file.filename
    }

    try:
        chunks_created = rag_pipeline.ingest_transcript(
            text=text,
            document_id=document_id,
            metadata=metadata,
            use_speaker_context=True
        )

        return UploadResponse(
            document_id=document_id,
            chunks_created=chunks_created,
            message=f"파일이 성공적으로 업로드되었습니다. ({chunks_created}개 청크 생성)"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query", response_model=QueryResponse)
async def query_transcripts(request: QueryRequest):
    """
    Query the RAG system.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="질문이 비어있습니다.")

    filter_metadata = None
    if request.document_id:
        filter_metadata = {"document_id": request.document_id}

    try:
        response = rag_pipeline.query(
            query=request.query,
            n_results=request.top_k,
            filter_metadata=filter_metadata
        )

        return QueryResponse(
            answer=response.answer,
            sources=[{
                "id": s["id"],
                "content": s["content"][:200] + "..." if len(s["content"]) > 200 else s["content"],
                "metadata": s["metadata"],
                "relevance": 1 - s["distance"]  # Convert distance to similarity
            } for s in response.sources],
            query=response.query
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/summarize")
async def summarize_transcript(request: SummaryRequest):
    """
    Generate a summary for a transcript.
    """
    try:
        summary = rag_pipeline.summarize_transcript(
            document_id=request.document_id,
            meeting_type=request.meeting_type,
            custom_prompt=request.custom_prompt
        )

        return {
            "document_id": request.document_id,
            "summary": summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/transcripts/{document_id}")
async def delete_transcript(document_id: str):
    """
    Delete a transcript from the system.
    """
    success = rag_pipeline.delete_transcript(document_id)

    if success:
        return {"message": "녹취록이 삭제되었습니다.", "document_id": document_id}
    else:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")


@app.get("/api/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get system statistics.
    """
    stats = rag_pipeline.get_stats()
    return StatsResponse(
        total_chunks=stats["total_chunks"],
        collections=stats["collections"]
    )


@app.get("/api/transcripts")
async def list_transcripts(limit: int = 100, offset: int = 0):
    """
    List all transcripts in the system.
    """
    docs = rag_pipeline.vector_store.get_all_documents(limit=limit, offset=offset)

    # Group by document_id
    transcripts = {}
    for i, doc_id in enumerate(docs["ids"]):
        metadata = docs["metadatas"][i] if docs["metadatas"] else {}
        doc_document_id = metadata.get("document_id", "unknown")

        if doc_document_id not in transcripts:
            transcripts[doc_document_id] = {
                "document_id": doc_document_id,
                "title": metadata.get("title", "Untitled"),
                "meeting_type": metadata.get("meeting_type"),
                "chunk_count": 0
            }
        transcripts[doc_document_id]["chunk_count"] += 1

    return {"transcripts": list(transcripts.values())}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )
