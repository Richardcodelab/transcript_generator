"""
Document processing module for transcript chunking and preprocessing.
"""
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    """Represents a document chunk with metadata."""
    id: str
    content: str
    metadata: Dict[str, Any]


class DocumentProcessor:
    """
    Processes transcripts by splitting them into manageable chunks
    while preserving context and speaker information.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the document processor.

        Args:
            chunk_size: Maximum size of each chunk in characters.
            chunk_overlap: Number of overlapping characters between chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Korean-aware separators
        self.separators = [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            "。",    # Japanese period
            ".",     # English period
            "?",     # Question mark
            "!",     # Exclamation mark
            "？",    # Korean/Chinese question mark
            "！",    # Korean/Chinese exclamation mark
            " ",     # Space
            "",      # Character-level split
        ]

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
        )

    def preprocess_transcript(self, text: str) -> str:
        """
        Preprocess the transcript text.

        Args:
            text: Raw transcript text.

        Returns:
            Preprocessed text.
        """
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)

        # Normalize speaker labels (common patterns in Korean transcripts)
        # Pattern: [발언자], (발언자), 발언자:
        text = re.sub(r'\[([^\]]+)\]:', r'[\1]:', text)
        text = re.sub(r'\(([^)]+)\):', r'[\1]:', text)

        return text.strip()

    def extract_speakers(self, text: str) -> List[str]:
        """
        Extract unique speaker names from the transcript.

        Args:
            text: Transcript text.

        Returns:
            List of unique speaker names.
        """
        # Match patterns like [Speaker Name]: or Speaker Name:
        patterns = [
            r'\[([^\]]+)\]:',  # [Speaker]:
            r'^([가-힣A-Za-z\s]+):',  # Speaker: at line start
        ]

        speakers = set()
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            speakers.update(matches)

        return list(speakers)

    def split_by_speaker(self, text: str) -> List[Dict[str, str]]:
        """
        Split transcript by speaker turns.

        Args:
            text: Transcript text.

        Returns:
            List of dictionaries with speaker and content.
        """
        # Pattern to match speaker labels
        pattern = r'\[([^\]]+)\]:\s*'

        parts = re.split(pattern, text)

        turns = []
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                speaker = parts[i].strip()
                content = parts[i + 1].strip()
                if content:
                    turns.append({
                        "speaker": speaker,
                        "content": content
                    })

        return turns

    def process(
        self,
        text: str,
        document_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """
        Process a transcript into chunks.

        Args:
            text: The transcript text to process.
            document_id: Unique identifier for the document.
            metadata: Additional metadata to attach to chunks.

        Returns:
            List of Chunk objects.
        """
        if metadata is None:
            metadata = {}

        # Preprocess the text
        processed_text = self.preprocess_transcript(text)

        # Extract speakers for metadata
        speakers = self.extract_speakers(processed_text)
        metadata["speakers"] = speakers

        # Split into chunks
        text_chunks = self.text_splitter.split_text(processed_text)

        # Create Chunk objects
        chunks = []
        for i, chunk_text in enumerate(text_chunks):
            chunk_id = f"{document_id}_chunk_{i}"

            chunk_metadata = {
                **metadata,
                "document_id": document_id,
                "chunk_index": i,
                "total_chunks": len(text_chunks),
            }

            chunks.append(Chunk(
                id=chunk_id,
                content=chunk_text,
                metadata=chunk_metadata
            ))

        return chunks

    def process_with_speaker_context(
        self,
        text: str,
        document_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        """
        Process transcript while preserving speaker context in each chunk.

        Args:
            text: The transcript text.
            document_id: Unique identifier for the document.
            metadata: Additional metadata.

        Returns:
            List of Chunk objects with speaker information.
        """
        if metadata is None:
            metadata = {}

        # Preprocess
        processed_text = self.preprocess_transcript(text)

        # Split by speaker turns first
        speaker_turns = self.split_by_speaker(processed_text)

        if not speaker_turns:
            # Fall back to regular processing if no speaker patterns found
            return self.process(text, document_id, metadata)

        # Combine turns into larger chunks while preserving speaker info
        chunks = []
        current_chunk = []
        current_length = 0
        current_speakers = set()

        for turn in speaker_turns:
            turn_text = f"[{turn['speaker']}]: {turn['content']}"
            turn_length = len(turn_text)

            if current_length + turn_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = "\n".join(current_chunk)
                chunk_id = f"{document_id}_chunk_{len(chunks)}"

                chunk_metadata = {
                    **metadata,
                    "document_id": document_id,
                    "chunk_index": len(chunks),
                    "speakers_in_chunk": list(current_speakers),
                }

                chunks.append(Chunk(
                    id=chunk_id,
                    content=chunk_text,
                    metadata=chunk_metadata
                ))

                # Keep overlap
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-1]
                    current_chunk = [overlap_text]
                    current_length = len(overlap_text)
                    current_speakers = {turn['speaker'] for turn in [speaker_turns[0]] if turn}
                else:
                    current_chunk = []
                    current_length = 0
                    current_speakers = set()

            current_chunk.append(turn_text)
            current_length += turn_length
            current_speakers.add(turn['speaker'])

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = "\n".join(current_chunk)
            chunk_id = f"{document_id}_chunk_{len(chunks)}"

            chunk_metadata = {
                **metadata,
                "document_id": document_id,
                "chunk_index": len(chunks),
                "total_chunks": len(chunks) + 1,
                "speakers_in_chunk": list(current_speakers),
            }

            chunks.append(Chunk(
                id=chunk_id,
                content=chunk_text,
                metadata=chunk_metadata
            ))

        # Update total_chunks in all chunks
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks
