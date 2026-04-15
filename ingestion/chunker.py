"""Markdown Chunker — splits notes into embeddable chunks.

Strategy: heading-first with merge/split fallbacks.
1. Split at ## and ### headings
2. Merge small sections (<100 tokens)
3. Sub-split large sections (>500 tokens) by paragraph
4. Prepend note title + heading path for context

Based on:
- RAPTOR (Stanford 2024) — hierarchical chunking
- Best practices from LlamaIndex and LangChain chunking
"""
import re
import logging

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)


def extract_frontmatter(content: str) -> tuple:
    """Parse YAML frontmatter from markdown. Returns (metadata_dict, body)."""
    if content.startswith("---"):
        end = content.find("---", 3)
        if end != -1:
            try:
                import yaml
                meta = yaml.safe_load(content[3:end])
                return meta or {}, content[end + 3:].strip()
            except Exception:
                pass
    return {}, content


def extract_tags(content: str) -> list:
    """Extract #tags from markdown content."""
    return list(set(re.findall(r"#([a-zA-Z][\w-]*)", content)))


def extract_wikilinks(content: str) -> list:
    """Extract [[wikilinks]] from markdown content."""
    return list(set(re.findall(r"\[\[([^\]|]+)", content)))


def word_count(text: str) -> int:
    return len(text.split())


def chunk_by_headings(
    content: str,
    note_title: str = "",
    max_tokens: int = None,
    min_tokens: int = None,
) -> list:
    """Split markdown by headings with merge/split logic.

    Returns list of dicts: {text, heading_path, word_count}
    """
    if max_tokens is None:
        max_tokens = _config.MAX_CHUNK_TOKENS
    if min_tokens is None:
        min_tokens = _config.MIN_CHUNK_TOKENS

    # Split at headings (##, ###)
    sections = re.split(r"(?=^#{1,3}\s)", content, flags=re.MULTILINE)
    chunks = []
    heading_path = []

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract heading level and text
        heading_match = re.match(r"^(#{1,3})\s+(.+)", section)
        if heading_match:
            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()
            heading_path = heading_path[: level - 1] + [heading]

        wc = word_count(section)

        if wc < min_tokens and chunks:
            # Merge with previous chunk (too small)
            chunks[-1]["text"] += "\n\n" + section
            chunks[-1]["word_count"] = word_count(chunks[-1]["text"])
        elif wc > max_tokens:
            # Sub-split by paragraph
            paragraphs = section.split("\n\n")
            current_text = ""
            for para in paragraphs:
                if word_count(current_text + "\n\n" + para) > max_tokens and current_text:
                    chunks.append({
                        "text": current_text.strip(),
                        "heading_path": " > ".join(heading_path),
                        "word_count": word_count(current_text),
                    })
                    current_text = para
                else:
                    current_text = (current_text + "\n\n" + para).strip()
            if current_text.strip():
                chunks.append({
                    "text": current_text.strip(),
                    "heading_path": " > ".join(heading_path),
                    "word_count": word_count(current_text),
                })
        else:
            chunks.append({
                "text": section,
                "heading_path": " > ".join(heading_path),
                "word_count": wc,
            })

    # If no chunks were produced, use the whole content
    if not chunks and content.strip():
        chunks.append({
            "text": content.strip(),
            "heading_path": "",
            "word_count": word_count(content),
        })

    # Prepend note title context to each chunk
    for chunk in chunks:
        prefix = f"Note: {note_title}"
        if chunk["heading_path"]:
            prefix += f" > {chunk['heading_path']}"
        chunk["context_prefix"] = prefix

    return chunks
