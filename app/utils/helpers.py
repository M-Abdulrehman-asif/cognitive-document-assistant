import uuid
import time
import hashlib
import logging
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def generate_id(prefix: str = "doc") -> str:
    """
    Generate a unique ID with optional prefix.

    Args:
        prefix: Prefix for the ID

    Returns:
        Unique ID string
    """
    unique_id = str(uuid.uuid4())[:8]
    return f"{prefix}_{unique_id}"


def format_timestamp(timestamp: Optional[float] = None,
                     format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    Format timestamp to readable string.

    Args:
        timestamp: Unix timestamp (uses current time if None)
        format_str: Format string for datetime

    Returns:
        Formatted timestamp string
    """
    if timestamp is None:
        timestamp = time.time()

    return datetime.fromtimestamp(timestamp).strftime(format_str)


def chunk_text(text: str, max_length: int = 1000, overlap: int = 100) -> List[str]:
    """
    Split text into chunks with overlap.

    Args:
        text: Text to chunk
        max_length: Maximum length of each chunk
        overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + max_length
        if end < len(text):
            break_chars = ['.', '!', '?', '\n', ' ']
            for break_char in break_chars:
                break_pos = text.rfind(break_char, start, end)
                if break_pos != -1 and break_pos > start + max_length // 2:
                    end = break_pos + 1
                    break

        chunks.append(text[start:end].strip())
        start = end - overlap

        if start >= len(text):
            break

    return chunks


def calculate_md5(content: str) -> str:
    """
    Calculate MD5 hash of content for deduplication.

    Args:
        content: Text content to hash

    Returns:
        MD5 hash string
    """
    return hashlib.md5(content.encode('utf-8')).hexdigest()


def safe_get(dictionary: Dict, keys: List[str], default: Any = None) -> Any:
    """
    Safely get nested dictionary values.

    Args:
        dictionary: Dictionary to search
        keys: List of keys to traverse
        default: Default value if key not found

    Returns:
        Value or default if not found
    """
    current = dictionary
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def format_bytes(size: int) -> str:
    """
    Format bytes to human readable string.

    Args:
        size: Size in bytes

    Returns:
        Formatted size string
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def timeit(func):
    """
    Decorator to measure function execution time.

    Args:
        func: Function to time

    Returns:
        Wrapped function with timing
    """

    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        logger.debug(f"Function {func.__name__} executed in {execution_time:.4f} seconds")
        return result

    return wrapper


def validate_email(email: str) -> bool:
    """
    Basic email validation.

    Args:
        email: Email address to validate

    Returns:
        True if email is valid
    """
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename to remove unsafe characters.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename
    """
    import re
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)
    sanitized = sanitized.strip(' .')
    return sanitized[:255]