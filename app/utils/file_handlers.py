import os
import uuid
import logging
from typing import BinaryIO, Optional
from fastapi import UploadFile, HTTPException
from app.core.config import settings

logger = logging.getLogger(__name__)


def validate_file_type(filename: str) -> bool:
    """
    Validate if file type is allowed.

    Args:
        filename: Name of the file to validate

    Returns:
        True if file type is allowed
    """
    allowed_extensions = settings.allowed_file_types_list
    file_extension = filename.split('.')[-1].lower() if '.' in filename else ''

    is_valid = file_extension in allowed_extensions
    if not is_valid:
        logger.warning(f"Invalid file type: {filename}. Allowed: {allowed_extensions}")

    return is_valid


def validate_file_size(file_size: int) -> bool:
    """
    Validate if file size is within limits.

    Args:
        file_size: Size of the file in bytes

    Returns:
        True if file size is within limits
    """
    is_valid = file_size <= settings.MAX_FILE_SIZE
    if not is_valid:
        logger.warning(f"File size {file_size} exceeds limit {settings.MAX_FILE_SIZE}")

    return is_valid


async def save_uploaded_file(upload_file: UploadFile, save_dir: str = "uploads") -> str:
    """
    Save uploaded file to disk with unique filename.

    Args:
        upload_file: FastAPI UploadFile object
        save_dir: Directory to save the file

    Returns:
        Path to the saved file
    """
    try:
        os.makedirs(save_dir, exist_ok=True)

        file_extension = upload_file.filename.split('.')[-1] if '.' in upload_file.filename else ''
        unique_filename = f"{uuid.uuid4()}.{file_extension}"
        file_path = os.path.join(save_dir, unique_filename)

        content = await upload_file.read()

        with open(file_path, "wb") as f:
            f.write(content)

        logger.info(f"File saved successfully: {file_path}")
        return file_path

    except Exception as e:
        logger.error(f"Error saving file {upload_file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")


def get_file_metadata(file_path: str) -> dict:
    """
    Get metadata for a file.

    Args:
        file_path: Path to the file

    Returns:
        Dictionary containing file metadata
    """
    try:
        stat = os.stat(file_path)
        return {
            "size": stat.st_size,
            "created": stat.st_ctime,
            "modified": stat.st_mtime,
            "filename": os.path.basename(file_path)
        }
    except Exception as e:
        logger.error(f"Error getting file metadata for {file_path}: {str(e)}")
        return {}


def cleanup_file(file_path: str) -> bool:
    """
    Delete a file from disk.

    Args:
        file_path: Path to the file to delete

    Returns:
        True if file was deleted successfully
    """
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"File deleted: {file_path}")
            return True
        return False
    except Exception as e:
        logger.error(f"Error deleting file {file_path}: {str(e)}")
        return False


def read_file_chunks(file_path: str, chunk_size: int = 8192):
    """
    Read file in chunks to handle large files efficiently.

    Args:
        file_path: Path to the file
        chunk_size: Size of each chunk in bytes

    Yields:
        File chunks
    """
    try:
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                yield chunk
    except Exception as e:
        logger.error(f"Error reading file {file_path}: {str(e)}")
        raise