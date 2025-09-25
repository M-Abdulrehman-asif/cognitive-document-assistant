import logging
from PyPDF2 import PdfReader
from docx import Document
from typing import Union, BinaryIO
import io

logger = logging.getLogger(__name__)


def parse_pdf(file: Union[BinaryIO, bytes]) -> str:
    """
    Parse PDF file and extract text content.

    Args:
        file: File object or bytes content

    Returns:
        Extracted text as string
    """
    try:
        if isinstance(file, bytes):
            file = io.BytesIO(file)

        pdf_reader = PdfReader(file)
        text = ""

        for page_num, page in enumerate(pdf_reader.pages):
            try:
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    text += f"{page_text}\n"
            except Exception as page_error:
                logger.warning(f"Error extracting text from page {page_num + 1}: {page_error}")
                continue

        logger.info(f"PDF parsed successfully. Extracted {len(text)} characters.")
        return text.strip()

    except Exception as e:
        logger.error(f"Error parsing PDF: {str(e)}")
        raise Exception(f"Failed to parse PDF: {str(e)}")


def parse_docx(file: Union[BinaryIO, bytes]) -> str:
    """
    Parse DOCX file and extract text content.

    Args:
        file: File object or bytes content

    Returns:
        Extracted text as string
    """
    try:
        # Always read file into bytes if it's not already bytes
        if hasattr(file, "read"):  # e.g., SpooledTemporaryFile or UploadFile
            file_bytes = file.read()
            file = io.BytesIO(file_bytes)
        elif isinstance(file, bytes):
            file = io.BytesIO(file)

        doc = Document(file)
        text = ""

        # Extract paragraphs
        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                text += f"{paragraph.text}\n"

        # Extract table content
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text and cell.text.strip():
                        text += f"{cell.text}\n"

        logger.info(f"DOCX parsed successfully. Extracted {len(text)} characters.")
        return text.strip()

    except Exception as e:
        logger.error(f"Error parsing DOCX: {str(e)}")
        raise Exception(f"Failed to parse DOCX: {str(e)}")


def get_text_chunks(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """
    Split text into chunks for processing.

    Args:
        text: Input text to chunk
        chunk_size: Maximum size of each chunk
        chunk_overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    if not text or len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        break_pos = text.rfind('.', start, end)
        if break_pos == -1:
            break_pos = text.rfind(' ', start, end)

        if break_pos != -1 and break_pos > start:
            end = break_pos + 1

        chunks.append(text[start:end])
        start = end - chunk_overlap

    logger.info(f"Text split into {len(chunks)} chunks")
    return chunks