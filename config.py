"""Cognitive Brain Configuration."""
import os
from pathlib import Path

# Paths
VAULT_PATH = Path(os.environ.get(
    "VAULT_PATH",
    os.path.expanduser("~/obsidian-vault")
))
DB_PATH = Path(os.environ.get(
    "LANCE_DB_PATH",
    os.path.expanduser("~/cognitive-brain-db")
))
KG_PATH = DB_PATH / "knowledge_graph.json"

# Embedding
EMBED_MODEL = os.environ.get("EMBEDDING_MODEL", "nomic-embed-text")
EMBED_DIMS = 768
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# LLM (for reasoning, extraction, reflection)
REASONING_MODEL = os.environ.get("REASONING_MODEL", "llama3.1")

# Memory parameters
MEMORY_DECAY_RATE = 0.995          # exponential decay per hour
IMPORTANCE_THRESHOLD = 150         # trigger reflection when sum > this
CONSOLIDATION_INTERVAL_HOURS = 24  # run consolidation every N hours
FORGETTING_THRESHOLD = 0.01       # archive memories below this activation
MAX_WORKING_MEMORY_TOKENS = 4000   # context budget for retrieved memories

# Retrieval weights (Generative Agents formula)
RECENCY_WEIGHT = 1.0
IMPORTANCE_WEIGHT = 1.0
RELEVANCE_WEIGHT = 1.0

# Chunking
MAX_CHUNK_TOKENS = 500
MIN_CHUNK_TOKENS = 15

# Ensure DB path exists
DB_PATH.mkdir(parents=True, exist_ok=True)
