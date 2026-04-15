"""Episodic Memory — stores personal experiences with temporal context.

Based on:
- Generative Agents (Stanford/Google 2023) — memory stream with
  recency x importance x relevance scoring
- MemGPT/Letta (UC Berkeley 2023) — self-managed archival memory
"""
import math
import time
import hashlib
import logging

import lancedb
import ollama

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)


def _init_record():
    return {
        "id": "_init_ep",
        "content": "System initialized.",
        "vector": [0.0] * _config.EMBED_DIMS,
        "timestamp": "1970-01-01T00:00:00Z",
        "importance": 0,
        "access_count": 0,
        "last_accessed": "",
        "memory_type": "init",
        "context_json": "{}",
        "source_ids_json": "[]",
        "content_hash": "",
        "surprise_score": 0.0,
    }


class EpisodicMemory:
    """Vector-backed episodic memory with Generative Agents scoring."""

    def __init__(self):
        self.db = lancedb.connect(str(_config.DB_PATH))
        self._ensure_table()

    def _ensure_table(self):
        try:
            self.table = self.db.open_table("episodic")
        except Exception:
            self.table = self.db.create_table("episodic", data=[_init_record()])
            self.table.delete('id = "_init_ep"')
            logger.info("Created episodic memory table.")

    def embed(self, text: str) -> list:
        """Generate embedding using local Ollama model."""
        response = ollama.embed(model=_config.EMBED_MODEL, input=text)
        return response["embeddings"][0]

    def _compute_surprise_score(self, embedding: list) -> float:
        """Compute a surprise score for a new memory based on its novelty.

        Compares the new memory's embedding to the most similar existing memory
        using cosine similarity:
        - cosine > 0.8  (very similar to existing): surprise = 0.2 (low)
        - cosine < 0.3  (very different from all):  surprise = 1.0 (high)
        - In between: linearly interpolated

        Returns:
            Float in [0.0, 1.0] where 1.0 = maximally surprising.
        """
        try:
            # Search for the single most similar existing memory
            candidates = self.table.search(embedding).limit(1).to_pandas()
            if candidates.empty:
                # First memory ever — maximally surprising
                return 1.0

            # LanceDB _distance is L2 squared; convert to cosine similarity
            # cosine_sim ~= 1 - (L2^2 / 2) for unit-normalised vectors
            dist = float(candidates.iloc[0].get("_distance", 1.0))
            cosine_sim = max(0.0, 1.0 - dist / 2.0)

            # Map cosine similarity to surprise score
            if cosine_sim > 0.8:
                # Very similar — low surprise
                return 0.2
            elif cosine_sim < 0.3:
                # Very different — high surprise
                return 1.0
            else:
                # Linear interpolation: sim 0.8 -> 0.2, sim 0.3 -> 1.0
                return 0.2 + (0.8 - cosine_sim) * (0.8 / 0.5)
        except Exception as e:
            logger.warning(f"Surprise score computation failed: {e}")
            return 0.5  # neutral default

    def add(
        self,
        content: str,
        importance: int = 5,
        memory_type: str = "observation",
        context: dict = None,
        source_ids: list = None,
    ) -> str:
        """Store a new episodic memory with surprise-based importance adjustment.

        Computes a surprise_score by comparing the new memory's embedding to
        existing memories. Highly novel memories get an importance boost;
        redundant memories get a reduction. The surprise_score is stored as
        metadata for downstream use.

        Returns the memory ID.
        """
        import json
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        mem_id = f"ep_{hashlib.md5(f'{content}{now}'.encode()).hexdigest()[:12]}"

        embedding = self.embed(content)
        surprise_score = self._compute_surprise_score(embedding)

        # Adjust importance based on surprise
        # High surprise (>0.7): bump importance up by 1-2
        # Low surprise (<0.3): reduce importance by 1-2
        adjusted_importance = importance
        if surprise_score > 0.7:
            adjusted_importance = min(importance + round(surprise_score * 2), 10)
        elif surprise_score < 0.3:
            adjusted_importance = max(importance - round((1 - surprise_score)), 1)

        record = {
            "id": mem_id,
            "content": content,
            "vector": embedding,
            "timestamp": now,
            "importance": min(max(adjusted_importance, 1), 10),
            "access_count": 0,
            "last_accessed": "",
            "memory_type": memory_type,
            "context_json": json.dumps(context or {}),
            "source_ids_json": json.dumps(source_ids or []),
            "content_hash": hashlib.sha256(content.encode()).hexdigest()[:16],
            "surprise_score": round(surprise_score, 4),
        }
        self.table.add([record])
        logger.info(
            f"Stored episodic memory {mem_id}: {content[:80]}... "
            f"(surprise={surprise_score:.2f}, importance={adjusted_importance})"
        )
        return mem_id

    def search(
        self,
        query: str,
        limit: int = 5,
        memory_type: str = None,
    ) -> list:
        """Retrieve memories using the Generative Agents scoring formula.

        score = α·recency + β·importance + γ·relevance
        """
        query_vec = self.embed(query)

        try:
            candidates = self.table.search(query_vec).limit(limit * 4).to_pandas()
        except Exception:
            return []

        if candidates.empty:
            return []

        now_ts = time.time()
        scored = []

        for _, row in candidates.iterrows():
            if row["id"].startswith("_init"):
                continue

            # --- Recency: exponential decay ---
            recency = 0.5
            try:
                mem_time = time.mktime(
                    time.strptime(row["timestamp"], "%Y-%m-%dT%H:%M:%SZ")
                )
                hours_ago = max((now_ts - mem_time) / 3600, 0.01)
                recency = math.exp(-((1 - _config.MEMORY_DECAY_RATE) * hours_ago))
            except Exception:
                pass

            # --- Importance: normalized 0-1 ---
            importance = float(row["importance"]) / 10.0

            # --- Relevance: cosine similarity (LanceDB _distance is L2) ---
            dist = float(row.get("_distance", 1.0))
            relevance = max(0.0, 1.0 - dist / 2.0)

            # --- Combined score ---
            score = (
                _config.RECENCY_WEIGHT * recency
                + _config.IMPORTANCE_WEIGHT * importance
                + _config.RELEVANCE_WEIGHT * relevance
            )

            scored.append({
                "id": row["id"],
                "content": row["content"],
                "timestamp": row["timestamp"],
                "importance": int(row["importance"]),
                "memory_type": row["memory_type"],
                "score": round(score, 4),
                "recency": round(recency, 4),
                "relevance": round(relevance, 4),
            })

        if memory_type:
            scored = [s for s in scored if s["memory_type"] == memory_type]

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]

    def get_recent(self, hours: int = 24, limit: int = 100) -> list:
        """Get recent memories (for consolidation)."""
        cutoff = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(time.time() - hours * 3600),
        )
        try:
            results = (
                self.table.search()
                .where(f"timestamp >= '{cutoff}'")
                .limit(limit)
                .to_pandas()
            )
            return results.to_dict("records") if not results.empty else []
        except Exception:
            return []

    def get_importance_sum_since_last_reflection(self) -> float:
        """Check if reflection should be triggered."""
        try:
            reflections = (
                self.table.search()
                .where("memory_type = 'reflection'")
                .limit(1)
                .to_pandas()
            )
            if reflections.empty:
                cutoff = "1970-01-01T00:00:00Z"
            else:
                cutoff = reflections.iloc[0]["timestamp"]

            recent = (
                self.table.search()
                .where(f"timestamp > '{cutoff}'")
                .limit(200)
                .to_pandas()
            )
            if recent.empty:
                return 0.0
            return float(recent["importance"].sum())
        except Exception:
            return 0.0

    def count(self) -> int:
        try:
            return self.table.count_rows()
        except Exception:
            return 0
