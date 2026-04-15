"""Memory Garbage Collection — deduplication, decay, and archival.

Maintains memory health by:
1. Deduplicating memories with cosine similarity > 0.95 (keep most recent)
2. Decaying unaccessed memories older than 30 days (multiply importance by 0.8)
3. Archiving memories below importance threshold 0.5
4. Reporting stats on what was cleaned

Based on:
- Ebbinghaus forgetting curve — unused memories fade
- Human memory consolidation — redundant traces merge
"""
import time
import logging

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)

# GC-specific thresholds
DEDUP_COSINE_THRESHOLD = 0.95
DECAY_AGE_DAYS = 30
DECAY_FACTOR = 0.8
ARCHIVE_IMPORTANCE_THRESHOLD = 0.5


class MemoryGarbageCollector:
    """Periodic garbage collector for episodic memory health.

    Performs three passes:
    1. Deduplication — merge near-identical memories (cosine > 0.95).
    2. Decay — reduce importance of stale, unaccessed memories.
    3. Archival — remove memories whose importance falls below threshold.
    """

    def __init__(self, episodic):
        """Initialize with a reference to the EpisodicMemory instance.

        Args:
            episodic: An EpisodicMemory instance whose table will be cleaned.
        """
        self.episodic = episodic

    def run(self) -> dict:
        """Execute a full garbage collection cycle.

        Returns:
            Dict with stats: duplicates_removed, memories_decayed,
            memories_archived, and total_remaining.
        """
        logger.info("[GC] Starting memory garbage collection...")

        stats = {
            "duplicates_removed": 0,
            "memories_decayed": 0,
            "memories_archived": 0,
            "total_before": 0,
            "total_after": 0,
        }

        try:
            all_rows = self.episodic.table.search().limit(10000).to_pandas()
        except Exception as e:
            logger.warning(f"[GC] Failed to read memories: {e}")
            return stats

        # Filter out init records
        all_rows = all_rows[~all_rows["id"].str.startswith("_init")]
        stats["total_before"] = len(all_rows)

        if all_rows.empty:
            logger.info("[GC] No memories to process.")
            return stats

        # Phase 1: Deduplication
        dups = self._find_duplicates(all_rows)
        stats["duplicates_removed"] = dups

        # Phase 2: Decay
        decayed = self._decay_stale_memories()
        stats["memories_decayed"] = decayed

        # Phase 3: Archive
        archived = self._archive_low_importance()
        stats["memories_archived"] = archived

        stats["total_after"] = self.episodic.count()

        logger.info(
            f"[GC] Complete — removed {dups} duplicates, "
            f"decayed {decayed} memories, archived {archived} memories. "
            f"Total: {stats['total_before']} -> {stats['total_after']}"
        )
        return stats

    def _find_duplicates(self, all_rows) -> int:
        """Phase 1: Remove near-duplicate memories (cosine similarity > 0.95).

        For each duplicate pair, keeps the most recent memory and deletes
        the older one.

        Returns:
            Number of duplicate memories removed.
        """
        if len(all_rows) < 2:
            return 0

        removed_ids = set()
        ids = list(all_rows["id"])

        for idx, row in all_rows.iterrows():
            mem_id = row["id"]
            if mem_id in removed_ids:
                continue

            try:
                vector = row["vector"]
                # Search for similar memories
                candidates = (
                    self.episodic.table.search(vector)
                    .limit(10)
                    .to_pandas()
                )
            except Exception:
                continue

            for _, cand in candidates.iterrows():
                cand_id = cand["id"]
                if cand_id == mem_id or cand_id in removed_ids:
                    continue
                if cand_id.startswith("_init"):
                    continue

                # LanceDB _distance is L2 squared; convert to cosine similarity
                dist = float(cand.get("_distance", 2.0))
                cosine_sim = max(0.0, 1.0 - dist / 2.0)

                if cosine_sim >= DEDUP_COSINE_THRESHOLD:
                    # Keep the more recent memory
                    row_ts = row.get("timestamp", "")
                    cand_ts = cand.get("timestamp", "")
                    delete_id = cand_id if cand_ts <= row_ts else mem_id

                    try:
                        self.episodic.table.delete(f"id = '{delete_id}'")
                        removed_ids.add(delete_id)
                        logger.debug(
                            f"[GC] Removed duplicate {delete_id} "
                            f"(cosine={cosine_sim:.3f})"
                        )
                    except Exception as e:
                        logger.warning(f"[GC] Failed to delete {delete_id}: {e}")

                    # If we deleted the current row, stop checking its neighbors
                    if delete_id == mem_id:
                        break

        return len(removed_ids)

    def _decay_stale_memories(self) -> int:
        """Phase 2: Decay importance of unaccessed memories older than 30 days.

        Multiplies importance by DECAY_FACTOR (0.8) for memories that are
        older than DECAY_AGE_DAYS and have not been accessed recently.

        Returns:
            Number of memories whose importance was decayed.
        """
        cutoff_ts = time.time() - (DECAY_AGE_DAYS * 86400)
        cutoff_str = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(cutoff_ts)
        )

        try:
            old_memories = (
                self.episodic.table.search()
                .where(f"timestamp < '{cutoff_str}'")
                .limit(10000)
                .to_pandas()
            )
        except Exception:
            return 0

        if old_memories.empty:
            return 0

        decayed_count = 0
        for _, row in old_memories.iterrows():
            mem_id = row["id"]
            if mem_id.startswith("_init"):
                continue

            # Skip if accessed recently (within the decay window)
            last_accessed = row.get("last_accessed", "")
            if last_accessed and last_accessed > cutoff_str:
                continue

            current_importance = float(row.get("importance", 5))
            new_importance = round(current_importance * DECAY_FACTOR, 2)

            # Floor at 0 to avoid negative importance
            new_importance = max(new_importance, 0.0)

            try:
                self.episodic.table.update(
                    where=f"id = '{mem_id}'",
                    values={"importance": new_importance},
                )
                decayed_count += 1
            except Exception as e:
                logger.warning(f"[GC] Failed to decay {mem_id}: {e}")

        return decayed_count

    def _archive_low_importance(self) -> int:
        """Phase 3: Archive (delete) memories below the importance threshold.

        Removes memories whose importance has fallen below
        ARCHIVE_IMPORTANCE_THRESHOLD (0.5), typically after repeated decay
        cycles.

        Returns:
            Number of memories archived (deleted).
        """
        try:
            all_rows = self.episodic.table.search().limit(10000).to_pandas()
        except Exception:
            return 0

        if all_rows.empty:
            return 0

        archived_count = 0
        for _, row in all_rows.iterrows():
            mem_id = row["id"]
            if mem_id.startswith("_init"):
                continue

            importance = float(row.get("importance", 5))
            if importance < ARCHIVE_IMPORTANCE_THRESHOLD:
                try:
                    self.episodic.table.delete(f"id = '{mem_id}'")
                    archived_count += 1
                    logger.debug(
                        f"[GC] Archived {mem_id} (importance={importance:.2f})"
                    )
                except Exception as e:
                    logger.warning(f"[GC] Failed to archive {mem_id}: {e}")

        return archived_count
