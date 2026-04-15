"""Vault Ingestion — indexes Obsidian vault notes into the cognitive brain.

Processes markdown files:
1. Parse frontmatter + extract metadata
2. Chunk by headings
3. Embed chunks with nomic-embed-text
4. Store in LanceDB (episodic vector store)
5. Extract knowledge graph triples (semantic memory)
"""
import os
import glob
import hashlib
import time
import logging

import lancedb
import ollama

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import VAULT_PATH, DB_PATH, EMBED_MODEL, EMBED_DIMS
from ingestion.chunker import (
    chunk_by_headings, extract_frontmatter, extract_tags, extract_wikilinks,
)

logger = logging.getLogger(__name__)

NOTES_TABLE = "vault_notes"


def embed(text: str) -> list:
    response = ollama.embed(model=EMBED_MODEL, input=text)
    return response["embeddings"][0]


def ingest_vault(vault_path: str = None, rebuild: bool = False):
    """Index all markdown files in the vault into LanceDB.

    Args:
        vault_path: Path to vault directory. Defaults to config VAULT_PATH.
        rebuild: If True, drop and recreate the table.
    """
    vault = vault_path or str(VAULT_PATH)
    if not os.path.isdir(vault):
        logger.error(f"Vault path does not exist: {vault}")
        return {"error": f"Vault not found: {vault}"}

    db = lancedb.connect(str(DB_PATH))

    # Find all markdown files
    md_files = glob.glob(os.path.join(vault, "**", "*.md"), recursive=True)
    if not md_files:
        logger.warning(f"No .md files found in {vault}")
        return {"files": 0, "chunks": 0}

    logger.info(f"Found {len(md_files)} markdown files in {vault}")

    records = []
    total_chunks = 0

    for filepath in md_files:
        rel_path = os.path.relpath(filepath, vault)
        title = os.path.splitext(os.path.basename(filepath))[0]

        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            raw_content = f.read()

        if not raw_content.strip():
            continue

        content_hash = hashlib.sha256(raw_content.encode()).hexdigest()[:16]
        meta, body = extract_frontmatter(raw_content)
        tags = meta.get("tags", []) or extract_tags(body)
        if isinstance(tags, str):
            tags = [tags]
        links = extract_wikilinks(body)

        try:
            stat = os.stat(filepath)
            created = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)
            )
            modified = created
        except Exception:
            created = modified = ""

        # Chunk the note
        chunks = chunk_by_headings(body, note_title=title)

        for i, chunk in enumerate(chunks):
            # Create embeddable text with context prefix
            embed_text = f"{chunk['context_prefix']}\n\n{chunk['text']}"

            try:
                vector = embed(embed_text)
            except Exception as e:
                logger.warning(f"Embedding failed for {rel_path} chunk {i}: {e}")
                continue

            records.append({
                "id": f"{rel_path}::{i}",
                "text": chunk["text"],
                "vector": vector,
                "note_title": title,
                "note_path": rel_path,
                "heading_path": chunk["heading_path"],
                "tags_json": ",".join(tags),
                "created_date": created,
                "modified_date": modified,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "links_json": ",".join(links),
                "content_hash": content_hash,
                "word_count": chunk["word_count"],
            })

        total_chunks += len(chunks)
        logger.info(f"  Chunked: {title} → {len(chunks)} chunks")

    if not records:
        logger.warning("No chunks to index.")
        return {"files": len(md_files), "chunks": 0}

    # Create / overwrite table
    try:
        if rebuild:
            try:
                db.drop_table(NOTES_TABLE)
            except Exception:
                pass
        table = db.create_table(NOTES_TABLE, data=records, mode="overwrite")
        logger.info(
            f"Indexed {len(records)} chunks from {len(md_files)} notes "
            f"into table '{NOTES_TABLE}'"
        )
    except Exception as e:
        logger.error(f"Failed to create table: {e}")
        return {"error": str(e)}

    return {
        "files": len(md_files),
        "chunks": len(records),
        "table": NOTES_TABLE,
    }


def ingest_single_note(filepath: str, vault_path: str = None):
    """Re-index a single note (for file watcher updates)."""
    vault = vault_path or str(VAULT_PATH)
    rel_path = os.path.relpath(filepath, vault)
    title = os.path.splitext(os.path.basename(filepath))[0]

    db = lancedb.connect(str(DB_PATH))
    try:
        table = db.open_table(NOTES_TABLE)
    except Exception:
        # Table doesn't exist yet — do full ingest
        return ingest_vault(vault)

    # Delete old chunks for this note
    try:
        table.delete(f"note_path = '{rel_path}'")
    except Exception:
        pass

    # Read and re-chunk
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        raw_content = f.read()

    if not raw_content.strip():
        return {"note": title, "chunks": 0}

    content_hash = hashlib.sha256(raw_content.encode()).hexdigest()[:16]
    meta, body = extract_frontmatter(raw_content)
    tags = meta.get("tags", []) or extract_tags(body)
    if isinstance(tags, str):
        tags = [tags]
    links = extract_wikilinks(body)

    chunks = chunk_by_headings(body, note_title=title)
    records = []

    for i, chunk in enumerate(chunks):
        embed_text = f"{chunk['context_prefix']}\n\n{chunk['text']}"
        try:
            vector = embed(embed_text)
        except Exception:
            continue

        records.append({
            "id": f"{rel_path}::{i}",
            "text": chunk["text"],
            "vector": vector,
            "note_title": title,
            "note_path": rel_path,
            "heading_path": chunk["heading_path"],
            "tags_json": ",".join(tags),
            "created_date": "",
            "modified_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "chunk_index": i,
            "total_chunks": len(chunks),
            "links_json": ",".join(links),
            "content_hash": content_hash,
            "word_count": chunk["word_count"],
        })

    if records:
        table.add(records)
        logger.info(f"Re-indexed {title}: {len(records)} chunks")

    return {"note": title, "chunks": len(records)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = ingest_vault()
    print(f"\nIngestion complete: {result}")
