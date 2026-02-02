"""
Vector store module using ChromaDB for document storage and retrieval.
"""
import os
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from .document_processor import Chunk
from .embeddings import EmbeddingManager, ChromaEmbeddingFunction


class VectorStore:
    """
    ChromaDB-based vector store for transcript chunks.
    """

    def __init__(
        self,
        persist_directory: str = "./data/vectordb",
        collection_name: str = "transcripts",
        embedding_manager: Optional[EmbeddingManager] = None
    ):
        """
        Initialize the vector store.

        Args:
            persist_directory: Directory to persist the database.
            collection_name: Name of the collection.
            embedding_manager: Optional embedding manager instance.
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # Ensure directory exists
        os.makedirs(persist_directory, exist_ok=True)

        # Initialize embedding manager
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.embedding_function = ChromaEmbeddingFunction(self.embedding_manager)

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """
        Add chunks to the vector store.

        Args:
            chunks: List of Chunk objects to add.
        """
        if not chunks:
            return

        ids = [chunk.id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # Add to collection (embeddings are generated automatically)
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

    def add_texts(
        self,
        texts: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add raw texts to the vector store.

        Args:
            texts: List of text strings.
            ids: List of unique IDs.
            metadatas: Optional list of metadata dictionaries.
        """
        self.collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Query the vector store for similar documents.

        Args:
            query_text: The query text.
            n_results: Number of results to return.
            where: Optional metadata filter.
            where_document: Optional document content filter.

        Returns:
            Dictionary with ids, documents, metadatas, and distances.
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances"]
        )

        return {
            "ids": results["ids"][0] if results["ids"] else [],
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
        }

    def query_by_embedding(
        self,
        embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Query using a pre-computed embedding.

        Args:
            embedding: The query embedding vector.
            n_results: Number of results to return.
            where: Optional metadata filter.

        Returns:
            Query results.
        """
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        return {
            "ids": results["ids"][0] if results["ids"] else [],
            "documents": results["documents"][0] if results["documents"] else [],
            "metadatas": results["metadatas"][0] if results["metadatas"] else [],
            "distances": results["distances"][0] if results["distances"] else [],
        }

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific document by ID.

        Args:
            document_id: The document ID.

        Returns:
            Document data or None if not found.
        """
        results = self.collection.get(
            ids=[document_id],
            include=["documents", "metadatas"]
        )

        if results["ids"]:
            return {
                "id": results["ids"][0],
                "document": results["documents"][0] if results["documents"] else None,
                "metadata": results["metadatas"][0] if results["metadatas"] else None
            }
        return None

    def delete_document(self, document_id: str) -> None:
        """
        Delete a document by ID.

        Args:
            document_id: The document ID to delete.
        """
        self.collection.delete(ids=[document_id])

    def delete_by_metadata(self, where: Dict[str, Any]) -> None:
        """
        Delete documents matching metadata filter.

        Args:
            where: Metadata filter for documents to delete.
        """
        self.collection.delete(where=where)

    def get_all_documents(
        self,
        limit: int = 100,
        offset: int = 0
    ) -> Dict[str, Any]:
        """
        Get all documents in the collection.

        Args:
            limit: Maximum number of documents to return.
            offset: Number of documents to skip.

        Returns:
            Dictionary with all documents.
        """
        results = self.collection.get(
            limit=limit,
            offset=offset,
            include=["documents", "metadatas"]
        )

        return {
            "ids": results["ids"],
            "documents": results["documents"],
            "metadatas": results["metadatas"]
        }

    def count(self) -> int:
        """
        Get the total number of documents in the collection.

        Returns:
            Document count.
        """
        return self.collection.count()

    def reset(self) -> None:
        """
        Reset the collection (delete all documents).
        """
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )

    def list_collections(self) -> List[str]:
        """
        List all collections in the database.

        Returns:
            List of collection names.
        """
        collections = self.client.list_collections()
        return [col.name for col in collections]
