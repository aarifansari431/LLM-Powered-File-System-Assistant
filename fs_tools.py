import os
import logging
import pathlib
from typing import Dict, List, Optional, Any
import pdfplumber
from docx import Document

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def read_file(filepath: str) -> Dict[str, Any]:
    """
    Read the content of a file (PDF, DOCX, or TXT) and return structured data.

    Args:
        filepath (str): Path to the file to read.

    Returns:
        Dict containing success status, filepath, content, metadata, and error if any.
    """
    try:
        path = pathlib.Path(filepath)
        if not path.exists():
            return {
                "success": False,
                "filepath": filepath,
                "content": "",
                "metadata": {},
                "error": "File not found"
            }

        ext = path.suffix.lower()
        content = ""

        if ext == '.txt':
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
        elif ext == '.pdf':
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        content += page_text + '\n'
        elif ext == '.docx':
            doc = Document(path)
            content = '\n'.join([para.text for para in doc.paragraphs])
        else:
            return {
                "success": False,
                "filepath": filepath,
                "content": "",
                "metadata": {},
                "error": "Unsupported file type. Supported: .txt, .pdf, .docx"
            }

        stat = path.stat()
        return {
            "success": True,
            "filepath": str(path),
            "content": content,
            "metadata": {
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "type": ext[1:] if ext else "unknown"
            },
            "error": None
        }
    except Exception as e:
        logging.error(f"Error reading file {filepath}: {e}")
        return {
            "success": False,
            "filepath": filepath,
            "content": "",
            "metadata": {},
            "error": str(e)
        }

def list_files(directory: str, extension: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    List files in a directory, optionally filtered by extension.

    Args:
        directory (str): Path to the directory.
        extension (Optional[str]): File extension to filter by (e.g., '.pdf').

    Returns:
        List of dictionaries with file information.
    """
    try:
        path = pathlib.Path(directory)
        if not path.is_dir():
            logging.warning(f"Directory {directory} does not exist or is not a directory")
            return []

        files = []
        for f in path.iterdir():
            if f.is_file():
                if extension and not f.name.endswith(extension):
                    continue
                stat = f.stat()
                files.append({
                    "name": f.name,
                    "path": str(f),
                    "size": stat.st_size,
                    "modified": stat.st_mtime
                })
        return files
    except Exception as e:
        logging.error(f"Error listing files in {directory}: {e}")
        return []

def write_file(filepath: str, content: str) -> Dict[str, Any]:
    """
    Write content to a file, creating directories if necessary.

    Args:
        filepath (str): Path to the file to write.
        content (str): Content to write to the file.

    Returns:
        Dict containing success status, filepath, and error if any.
    """
    try:
        path = pathlib.Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        return {
            "success": True,
            "filepath": str(path),
            "error": None
        }
    except Exception as e:
        logging.error(f"Error writing to file {filepath}: {e}")
        return {
            "success": False,
            "filepath": filepath,
            "error": str(e)
        }

def search_in_file(filepath: str, keyword: str) -> Dict[str, List[Dict[str, str]]]:
    """
    Search for a keyword in a file and return matches with context.

    Args:
        filepath (str): Path to the file to search.
        keyword (str): Keyword to search for (case-insensitive).

    Returns:
        Dict containing list of matches with line and context.
    """
    try:
        result = read_file(filepath)
        if not result["success"]:
            return {"matches": []}

        content = result["content"]
        lines = content.split('\n')
        matches = []
        keyword_lower = keyword.lower()

        for i, line in enumerate(lines):
            if keyword_lower in line.lower():
                # Get context: 2 lines before and after
                start = max(0, i - 2)
                end = min(len(lines), i + 3)
                context = '\n'.join(lines[start:end])
                matches.append({
                    "line": line,
                    "context": context
                })

        return {"matches": matches}
    except Exception as e:
        logging.error(f"Error searching in file {filepath}: {e}")
        return {"matches": []}