"""Procedural Memory — learned strategies, patterns, how-to knowledge.

Based on:
- Voyager (2023) — skill library pattern
- Buffer of Thoughts (2024) — meta-buffer of reusable thought templates
"""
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
        "id": "_init_proc",
        "trigger": "",
        "strategy": "",
        "vector": [0.0] * _config.EMBED_DIMS,
        "learned_from_json": "[]",
        "success_count": 0,
        "fail_count": 0,
        "last_used": "",
        "category": "",
    }


class ProceduralMemory:
    """Vector-backed procedural skill library with success tracking."""

    def __init__(self):
        self.db = lancedb.connect(str(_config.DB_PATH))
        self._ensure_table()

    def _ensure_table(self):
        try:
            self.table = self.db.open_table("procedural")
        except Exception:
            self.table = self.db.create_table("procedural", data=[_init_record()])
            self.table.delete('id = "_init_proc"')
            logger.info("Created procedural memory table.")

    def embed(self, text: str) -> list[float]:
        response = ollama.embed(model=_config.EMBED_MODEL, input=text)
        return response["embeddings"][0]

    def add(
        self,
        trigger: str,
        strategy: str,
        category: str = "general",
        learned_from: list = None,
    ) -> str:
        """Store a new procedural skill."""
        import json
        proc_id = f"proc_{hashlib.md5(trigger.encode()).hexdigest()[:12]}"
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        record = {
            "id": proc_id,
            "trigger": trigger,
            "strategy": strategy,
            "vector": self.embed(f"{trigger}\n{strategy}"),
            "learned_from_json": json.dumps(learned_from or []),
            "success_count": 0,
            "fail_count": 0,
            "last_used": now,
            "category": category,
        }
        self.table.add([record])
        logger.info(f"Stored procedure {proc_id}: {trigger[:60]}...")
        return proc_id

    def search(self, situation: str, limit: int = 3) -> list[dict]:
        """Find relevant procedures for the current situation."""
        vec = self.embed(situation)
        try:
            results = self.table.search(vec).limit(limit).to_pandas()
        except Exception:
            return []

        if results.empty:
            return []

        procedures = []
        for _, row in results.iterrows():
            if row["id"].startswith("_init"):
                continue
            total = int(row["success_count"]) + int(row["fail_count"])
            success_rate = (
                int(row["success_count"]) / total if total > 0 else 0.0
            )
            procedures.append({
                "id": row["id"],
                "trigger": row["trigger"],
                "strategy": row["strategy"],
                "category": row["category"],
                "success_rate": success_rate,
                "times_used": total,
                "last_used": row["last_used"],
            })
        return procedures

    def record_outcome(self, proc_id: str, success: bool):
        """Update success/fail counts after using a procedure."""
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            results = (
                self.table.search()
                .where(f"id = '{proc_id}'")
                .limit(1)
                .to_pandas()
            )
            if results.empty:
                return
            row = results.iloc[0]
            field = "success_count" if success else "fail_count"
            new_val = int(row[field]) + 1
            self.table.update(
                where=f"id = '{proc_id}'",
                values={field: new_val, "last_used": now},
            )
            logger.info(f"Recorded {'success' if success else 'failure'} for {proc_id}")
        except Exception as e:
            logger.warning(f"Failed to record outcome: {e}")

    def count(self) -> int:
        try:
            return self.table.count_rows()
        except Exception:
            return 0
