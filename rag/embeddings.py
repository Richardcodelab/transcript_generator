"""
Embedding generation module using sentence-transformers.
"""
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingManager:
    """
    Manages embedding generation using sentence-transformers.
    Uses multilingual models for Korean text support.
    """

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initialize the embedding manager.

        Args:
            model_name: Name of the sentence-transformers model to use.
                       Default is a multilingual model with good Korean support.
        """
        self.model_name = model_name
        self._model = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy loading of the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Input text to embed.

        Returns:
            Embedding vector as a list of floats.
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.
            batch_size: Batch size for processing.

        Returns:
            List of embedding vectors.
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100
        )
        return embeddings.tolist()

    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.

        Returns:
            Embedding dimension.
        """
        return self.model.get_sentence_embedding_dimension()

    def compute_similarity(
        self,
        embedding1: Union[List[float], np.ndarray],
        embedding2: Union[List[float], np.ndarray]
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector.
            embedding2: Second embedding vector.

        Returns:
            Cosine similarity score.
        """
        if isinstance(embedding1, list):
            embedding1 = np.array(embedding1)
        if isinstance(embedding2, list):
            embedding2 = np.array(embedding2)

        # Cosine similarity
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))


class ChromaEmbeddingFunction:
    """
    Wrapper class to make EmbeddingManager compatible with ChromaDB.
    """

    def __init__(self, embedding_manager: EmbeddingManager):
        """
        Initialize with an EmbeddingManager instance.

        Args:
            embedding_manager: The embedding manager to use.
        """
        self.embedding_manager = embedding_manager

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Generate embeddings for ChromaDB.

        Args:
            input: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        return self.embedding_manager.embed_texts(input)
