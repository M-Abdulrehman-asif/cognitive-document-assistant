import logging
from PyPDF2 import PdfReader
from docx import Document
from typing import Union, BinaryIO
import io

from streamlit import markdown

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
        if hasattr(file, "read"):
            file_bytes = file.read()
            file = io.BytesIO(file_bytes)
        elif isinstance(file, bytes):
            file = io.BytesIO(file)

        doc = Document(file)
        text = ""

        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                text += f"{paragraph.text}\n"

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

def parse_txt(file_content):
    """Parse TXT file content"""
    try:
        return file_content.decode('utf-8')
    except Exception as e:
        raise Exception(f"TXT parsing error: {str(e)}")

def parse_pptx(file_content, pptx=None):
    """Parse PPTX file content"""
    try:
        ppt_file = io.BytesIO(file_content)
        presentation = pptx.Presentation(ppt_file)
        text = ""
        for slide in presentation.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
        return text
    except Exception as e:
        raise Exception(f"PPTX parsing error: {str(e)}")

def parse_html(file_content):
    """Parse HTML file content"""
    try:
        soup = BeautifulSoup(file_content, 'html.parser')
        return soup.get_text()
    except Exception as e:
        raise Exception(f"HTML parsing error: {str(e)}")


class BeautifulSoup:
    pass


def parse_markdown(file_content):
    """Parse Markdown file content"""
    try:
        html = markdown.markdown(file_content.decode('utf-8'))
        soup = BeautifulSoup(html, 'html.parser')
        return soup.get_text()
    except Exception as e:
        raise Exception(f"Markdown parsing error: {str(e)}")