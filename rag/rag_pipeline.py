"""
RAG Pipeline - Combines retrieval and generation for transcript Q&A.
"""
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import openai
import anthropic

from .document_processor import DocumentProcessor, Chunk
from .embeddings import EmbeddingManager
from .vector_store import VectorStore


@dataclass
class RetrievalResult:
    """Result from retrieval step."""
    chunks: List[Dict[str, Any]]
    query: str


@dataclass
class RAGResponse:
    """Complete RAG response."""
    answer: str
    sources: List[Dict[str, Any]]
    query: str


class RAGPipeline:
    """
    Complete RAG pipeline for transcript-based Q&A.
    Supports both OpenAI and Anthropic as LLM providers.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        document_processor: Optional[DocumentProcessor] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        top_k: int = 5,
        openai_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None
    ):
        """
        Initialize the RAG pipeline.

        Args:
            vector_store: Vector store instance.
            document_processor: Document processor instance.
            embedding_manager: Embedding manager instance.
            llm_provider: "openai" or "anthropic".
            llm_model: Model name to use.
            top_k: Number of chunks to retrieve.
            openai_api_key: OpenAI API key.
            anthropic_api_key: Anthropic API key.
        """
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.document_processor = document_processor or DocumentProcessor()
        self.vector_store = vector_store or VectorStore(
            embedding_manager=self.embedding_manager
        )

        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.top_k = top_k

        # Initialize LLM clients
        self.openai_client = None
        self.anthropic_client = None

        if openai_api_key or os.getenv("OPENAI_API_KEY"):
            self.openai_client = openai.OpenAI(
                api_key=openai_api_key or os.getenv("OPENAI_API_KEY")
            )

        if anthropic_api_key or os.getenv("ANTHROPIC_API_KEY"):
            self.anthropic_client = anthropic.Anthropic(
                api_key=anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
            )

    def ingest_transcript(
        self,
        text: str,
        document_id: str,
        metadata: Optional[Dict[str, Any]] = None,
        use_speaker_context: bool = True
    ) -> int:
        """
        Ingest a transcript into the vector store.

        Args:
            text: Transcript text.
            document_id: Unique document ID.
            metadata: Additional metadata.
            use_speaker_context: Whether to preserve speaker context.

        Returns:
            Number of chunks created.
        """
        if use_speaker_context:
            chunks = self.document_processor.process_with_speaker_context(
                text, document_id, metadata
            )
        else:
            chunks = self.document_processor.process(
                text, document_id, metadata
            )

        self.vector_store.add_chunks(chunks)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        n_results: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> RetrievalResult:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: The search query.
            n_results: Number of results to return.
            filter_metadata: Optional metadata filter.

        Returns:
            RetrievalResult with matching chunks.
        """
        n_results = n_results or self.top_k

        results = self.vector_store.query(
            query_text=query,
            n_results=n_results,
            where=filter_metadata
        )

        chunks = []
        for i, doc_id in enumerate(results["ids"]):
            chunks.append({
                "id": doc_id,
                "content": results["documents"][i],
                "metadata": results["metadatas"][i],
                "distance": results["distances"][i]
            })

        return RetrievalResult(chunks=chunks, query=query)

    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Build context string from retrieved chunks.

        Args:
            chunks: Retrieved chunks.

        Returns:
            Formatted context string.
        """
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.get("metadata", {})
            doc_id = metadata.get("document_id", "unknown")
            chunk_idx = metadata.get("chunk_index", "?")

            context_parts.append(
                f"[출처 {i}: {doc_id}, 청크 {chunk_idx}]\n{chunk['content']}"
            )

        return "\n\n---\n\n".join(context_parts)

    def _generate_with_openai(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate response using OpenAI."""
        if not self.openai_client:
            raise ValueError("OpenAI client not initialized. Provide API key.")

        default_system = """당신은 회의 녹취록을 분석하는 AI 어시스턴트입니다.
주어진 컨텍스트를 바탕으로 사용자의 질문에 정확하고 상세하게 답변하세요.
컨텍스트에 없는 정보는 추측하지 마세요.
한국어로 답변하세요."""

        messages = [
            {"role": "system", "content": system_prompt or default_system},
            {"role": "user", "content": f"""컨텍스트:
{context}

질문: {query}

위 컨텍스트를 바탕으로 질문에 답변해주세요."""}
        ]

        response = self.openai_client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000
        )

        return response.choices[0].message.content

    def _generate_with_anthropic(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate response using Anthropic."""
        if not self.anthropic_client:
            raise ValueError("Anthropic client not initialized. Provide API key.")

        default_system = """당신은 회의 녹취록을 분석하는 AI 어시스턴트입니다.
주어진 컨텍스트를 바탕으로 사용자의 질문에 정확하고 상세하게 답변하세요.
컨텍스트에 없는 정보는 추측하지 마세요.
한국어로 답변하세요."""

        message = self.anthropic_client.messages.create(
            model=self.llm_model,
            max_tokens=2000,
            system=system_prompt or default_system,
            messages=[
                {"role": "user", "content": f"""컨텍스트:
{context}

질문: {query}

위 컨텍스트를 바탕으로 질문에 답변해주세요."""}
            ]
        )

        return message.content[0].text

    def generate(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate response using configured LLM.

        Args:
            query: User query.
            context: Retrieved context.
            system_prompt: Optional custom system prompt.

        Returns:
            Generated response.
        """
        if self.llm_provider == "openai":
            return self._generate_with_openai(query, context, system_prompt)
        elif self.llm_provider == "anthropic":
            return self._generate_with_anthropic(query, context, system_prompt)
        else:
            raise ValueError(f"Unknown LLM provider: {self.llm_provider}")

    def query(
        self,
        query: str,
        n_results: Optional[int] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None
    ) -> RAGResponse:
        """
        Complete RAG query: retrieve and generate.

        Args:
            query: User question.
            n_results: Number of chunks to retrieve.
            filter_metadata: Optional metadata filter.
            system_prompt: Optional custom system prompt.

        Returns:
            RAGResponse with answer and sources.
        """
        # Retrieve relevant chunks
        retrieval_result = self.retrieve(
            query=query,
            n_results=n_results,
            filter_metadata=filter_metadata
        )

        if not retrieval_result.chunks:
            return RAGResponse(
                answer="관련 정보를 찾을 수 없습니다. 먼저 녹취록을 업로드해주세요.",
                sources=[],
                query=query
            )

        # Build context
        context = self._build_context(retrieval_result.chunks)

        # Generate response
        answer = self.generate(query, context, system_prompt)

        return RAGResponse(
            answer=answer,
            sources=retrieval_result.chunks,
            query=query
        )

    def summarize_transcript(
        self,
        document_id: str,
        meeting_type: Optional[str] = None,
        custom_prompt: Optional[str] = None
    ) -> str:
        """
        Generate a summary for a specific transcript.

        Args:
            document_id: ID of the document to summarize.
            meeting_type: Type of meeting for tailored summary.
            custom_prompt: Custom summary prompt.

        Returns:
            Summary text.
        """
        # Get all chunks for this document
        results = self.vector_store.query(
            query_text="회의 내용 요약",  # Generic query to get all relevant chunks
            n_results=20,  # Get more chunks for summary
            where={"document_id": document_id}
        )

        if not results["documents"]:
            return "해당 문서를 찾을 수 없습니다."

        # Build full context
        context = "\n\n".join(results["documents"])

        # Build summary prompt based on meeting type
        type_instructions = self._get_type_instructions(meeting_type)

        system_prompt = f"""당신은 회의 녹취록 요약 전문가입니다.
다음 지침에 따라 녹취록을 요약해주세요:

{type_instructions}

{custom_prompt or ''}

요약은 구조화되고 명확해야 합니다. 한국어로 작성하세요."""

        return self.generate(
            query="이 녹취록을 요약해주세요.",
            context=context,
            system_prompt=system_prompt
        )

    def _get_type_instructions(self, meeting_type: Optional[str]) -> str:
        """Get meeting type specific instructions."""
        type_instructions = {
            "연구 프로젝트 회의": """
- 연구 진행 현황
- 기술적 이슈 및 해결방안
- 의사결정 사항
- 담당자별 액션아이템
- 다음 마일스톤""",
            "FGI": """
- 주요 의견 및 인사이트
- 참여자별 관점
- 공통 의견과 이견
- 핵심 키워드
- 제안사항""",
            "정책포럼/학술포럼": """
- 주요 발표 내용
- 토론 핵심 쟁점
- 전문가 의견
- 정책 제언
- 향후 과제""",
            "킥오프 미팅": """
- 프로젝트 목표
- 역할 분담
- 주요 일정
- 성공 기준
- 리스크 요소""",
            "정기 업무회의": """
- 안건별 논의사항
- 결정사항
- 보류사항
- 액션아이템 (담당자, 기한)
- 다음 회의 안건"""
        }

        return type_instructions.get(meeting_type, """
- 회의 목적 및 배경
- 주요 논의 사항
- 결정사항
- 액션아이템
- 다음 단계""")

    def delete_transcript(self, document_id: str) -> bool:
        """
        Delete a transcript from the vector store.

        Args:
            document_id: ID of the document to delete.

        Returns:
            True if successful.
        """
        try:
            self.vector_store.delete_by_metadata({"document_id": document_id})
            return True
        except Exception:
            return False

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.

        Returns:
            Dictionary with stats.
        """
        return {
            "total_chunks": self.vector_store.count(),
            "collections": self.vector_store.list_collections()
        }
