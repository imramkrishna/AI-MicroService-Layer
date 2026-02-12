import re
from typing import List, Dict, Any

def chunk_text(text: str, chunk_size: int = 1024, overlap: int = 256) -> List[Dict[str, Any]]:
    return chunktext(text, chunk_size, overlap)

def chunktext(text: str, chunk_size: int = 1024, overlap: int = 256) -> List[Dict[str, Any]]:
    """
    Chunk text using recursive splitting strategy.
    Optimized for semantic coherence and semantic boundaries.
    """
    chunks: List[Dict[str, Any]] = []

    # Split by paragraph first
    paragraphs = re.split(r'\n\n+', text)

    current_chunk = ""
    chunk_start_idx = 0

    for paragraph in paragraphs:
        # Split paragraph into sentences
        sentences = re.split(r'(?<=[.!?])\s+', paragraph)

        for sentence in sentences:
            if len(f"{current_chunk} {sentence}") <= chunk_size:
                current_chunk += (" " if current_chunk else "") + sentence
            elif current_chunk:
                # Check if the current_chunk ends at a semantic boundary
                if re.search(r'[.!?]\s*$', current_chunk):
                    chunks.append({
                        "content": current_chunk,
                        "startIdx": chunk_start_idx,
                        "endIdx": chunk_start_idx + len(current_chunk)
                    })
                    chunk_start_idx += len(current_chunk) - overlap
                    current_chunk = sentence
                else:
                    # Find the last semantic boundary in current_chunk
                    last_boundary = max(
                        [m.end() for m in re.finditer(r'[.!?]\s*', current_chunk)] + [0]
                    )
                    if last_boundary > 0:
                        # Split at the last semantic boundary
                        split_chunk = current_chunk[:last_boundary].strip()
                        remaining = current_chunk[last_boundary:].strip()
                        chunks.append({
                            "content": split_chunk,
                            "startIdx": chunk_start_idx,
                            "endIdx": chunk_start_idx + len(split_chunk)
                        })
                        chunk_start_idx += len(split_chunk) - overlap
                        current_chunk = remaining + (" " if remaining else "") + sentence
                    else:
                        # No semantic boundary found, split as before
                        chunks.append({
                            "content": current_chunk,
                            "startIdx": chunk_start_idx,
                            "endIdx": chunk_start_idx + len(current_chunk)
                        })
                        chunk_start_idx += len(current_chunk) - overlap
                        current_chunk = sentence
            else:
                # Sentence longer than chunk size, split by words
                words = sentence.split(" ")
                word_chunk = ""
                for word in words:
                    if len(f"{word_chunk} {word}") <= chunk_size:
                        word_chunk += (" " if word_chunk else "") + word
                    else:
                        if word_chunk:
                            # Check for semantic boundaries in word_chunk
                            if re.search(r'[.!?]\s*$', word_chunk):
                                chunks.append({
                                    "content": word_chunk,
                                    "startIdx": chunk_start_idx,
                                    "endIdx": chunk_start_idx + len(word_chunk)
                                })
                                chunk_start_idx += len(word_chunk) - overlap
                            else:
                                # Find the last semantic boundary in word_chunk
                                last_boundary = max(
                                    [m.end() for m in re.finditer(r'[.!?]\s*', word_chunk)] + [0]
                                )
                                if last_boundary > 0:
                                    split_chunk = word_chunk[:last_boundary].strip()
                                    remaining = word_chunk[last_boundary:].strip()
                                    chunks.append({
                                        "content": split_chunk,
                                        "startIdx": chunk_start_idx,
                                        "endIdx": chunk_start_idx + len(split_chunk)
                                    })
                                    chunk_start_idx += len(split_chunk) - overlap
                                    word_chunk = remaining + (" " if remaining else "") + word
                                else:
                                    chunks.append({
                                        "content": word_chunk,
                                        "startIdx": chunk_start_idx,
                                        "endIdx": chunk_start_idx + len(word_chunk)
                                    })
                                    chunk_start_idx += len(word_chunk) - overlap
                                    word_chunk = word
                        else:
                            word_chunk = word
                if word_chunk:
                    current_chunk = word_chunk

    if current_chunk:
        chunks.append({
            "content": current_chunk,
            "startIdx": chunk_start_idx,
            "endIdx": chunk_start_idx + len(current_chunk)
        })

    return chunks