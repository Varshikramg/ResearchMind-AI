"""
Document processing module for research papers.

Handles:
- PDF extraction and parsing
- Section detection (abstract, methodology, results, etc.)
- Semantic chunking with overlap
- Metadata extraction
- OCR support for scanned papers
"""

import io
import re
from typing import Optional

import pdfplumber


class PaperMetadata:
    """Extracted metadata from a research paper."""

    def __init__(self):
        self.title: str = ""
        self.authors: list = []
        self.abstract: str = ""
        self.keywords: list = []
        self.methodology: str = ""
        self.results: str = ""
        self.conclusion: str = ""
        self.references: list = []
        self.year: Optional[int] = None
        self.doi: Optional[str] = None


class DocumentChunk:
    """A chunk of document text with metadata."""

    def __init__(
        self,
        text: str,
        chunk_id: str,
        paper_id: str,
        section: str = "General",
        start_char: int = 0,
        end_char: int = 0,
    ):
        self.text = text
        self.chunk_id = chunk_id
        self.paper_id = paper_id
        self.section = section  # Abstract, Methodology, Results, etc.
        self.start_char = start_char
        self.end_char = end_char


class ResearchPaperProcessor:
    """Extract and process research papers from PDF format."""

    SECTIONS = [
        "abstract",
        "introduction",
        "related work",
        "methodology",
        "method",
        "approach",
        "results",
        "evaluation",
        "conclusion",
        "discussion",
        "references",
    ]

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        """
        Initialize processor.

        Args:
            chunk_size: Number of words per chunk
            overlap: Number of words to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def extract_from_pdf(self, pdf_bytes: bytes) -> tuple[str, list]:
        """
        Extract full text and detect sections from PDF.

        Args:
            pdf_bytes: Raw PDF file bytes

        Returns:
            Tuple of (full_text, section_boundaries)
            where section_boundaries = [(section_name, start_char, end_char), ...]
        """
        text_parts = []
        section_boundaries = []
        char_count = 0

        try:
            stream = io.BytesIO(pdf_bytes)
            with pdfplumber.open(stream) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        text_parts.append(page_text)
        except Exception as e:
            raise ValueError(f"Failed to extract PDF text: {e}")

        full_text = "\n\n".join(text_parts)

        # Detect sections
        for section in self.SECTIONS:
            pattern = rf"(?i)^{section}[:\s]*$"
            for match in re.finditer(pattern, full_text, re.MULTILINE):
                start = match.start()
                section_boundaries.append((section.lower(), start))

        return full_text, section_boundaries

    def extract_metadata(self, full_text: str) -> PaperMetadata:
        """
        Extract key metadata from paper text.

        Args:
            full_text: Full paper text

        Returns:
            PaperMetadata object
        """
        metadata = PaperMetadata()

        # Extract title (usually first line or in first 200 chars)
        lines = full_text.split("\n")
        for line in lines[:10]:
            if len(line.strip()) > 10 and len(line.strip()) < 200:
                metadata.title = line.strip()
                break

        # Extract abstract (text between "abstract" and next section)
        abstract_match = re.search(
            r"(?i)abstract[:\s]*(.*?)(?=(?i)introduction|methodology|references)",
            full_text,
            re.DOTALL,
        )
        if abstract_match:
            metadata.abstract = abstract_match.group(1).strip()[:500]

        # Extract keywords
        keywords_match = re.search(
            r"(?i)keywords?[:\s]*([^\n]+)", full_text, re.DOTALL
        )
        if keywords_match:
            keywords_text = keywords_match.group(1)
            metadata.keywords = [k.strip() for k in keywords_text.split(",")][:10]

        # Extract year from text
        years = re.findall(r"\b(19|20)\d{2}\b", full_text[:1000])
        if years:
            metadata.year = int(years[-1])

        # Extract DOI
        doi_match = re.search(r"(?i)doi[:\s]*(10\.\S+)", full_text)
        if doi_match:
            metadata.doi = doi_match.group(1)

        return metadata

    def chunk_text(
        self, text: str, paper_id: str, section_boundaries: Optional[list] = None
    ) -> list[DocumentChunk]:
        """
        Chunk text with awareness of section boundaries.

        Args:
            text: Full paper text
            paper_id: Unique paper identifier
            section_boundaries: List of (section_name, start_char) tuples

        Returns:
            List of DocumentChunk objects
        """
        chunks = []
        words = text.split()

        if section_boundaries is None:
            section_boundaries = []

        # Sort boundaries by position
        section_boundaries.sort(key=lambda x: x[1])

        chunk_id = 0
        i = 0

        while i < len(words):
            # Find which section this chunk belongs to
            current_section = "General"
            if section_boundaries:
                for section_name, start_char in section_boundaries:
                    if i < len(words) and start_char <= sum(
                        len(w) + 1 for w in words[:i]
                    ):
                        current_section = section_name

            # Extract chunk
            chunk_words = words[i : i + self.chunk_size]
            chunk_text = " ".join(chunk_words)

            if len(chunk_text.strip()) > 20:  # Only store substantial chunks
                chunk = DocumentChunk(
                    text=chunk_text,
                    chunk_id=f"{paper_id}_chunk_{chunk_id}",
                    paper_id=paper_id,
                    section=current_section,
                )
                chunks.append(chunk)
                chunk_id += 1

            # Move forward with overlap
            i += self.chunk_size - self.overlap

        return chunks

    def process_paper(self, pdf_bytes: bytes, paper_id: str) -> tuple[PaperMetadata, list[DocumentChunk]]:
        """
        Complete pipeline: extract, parse, chunk.

        Args:
            pdf_bytes: Raw PDF bytes
            paper_id: Unique paper ID

        Returns:
            Tuple of (metadata, chunks)
        """
        # Extract text
        full_text, section_boundaries = self.extract_from_pdf(pdf_bytes)

        # Extract metadata
        metadata = self.extract_metadata(full_text)

        # Chunk text
        chunks = self.chunk_text(full_text, paper_id, section_boundaries)

        return metadata, chunks
