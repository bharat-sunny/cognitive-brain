"""Hybrid Retrieval — combines episodic, semantic, and procedural memory search.

Implements multi-source retrieval with Reciprocal Rank Fusion (RRF)
for merging results from different memory stores.

Based on:
- Agentic RAG (2024) — agent decides what/when to retrieve
- GraphRAG (Microsoft 2024) — graph traversal + vector search
- Self-RAG (Asai et al. 2023) — model decides when retrieval is needed
- CRAG (Yan et al. 2024) — Corrective RAG with retrieval validation
"""
import logging

import ollama

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)

# CRAG validation threshold: memories scoring below this are filtered out
CRAG_RELEVANCE_THRESHOLD = 4


class HybridRetrieval:
    """Unified retrieval across all memory types with rank fusion."""

    def __init__(self, episodic, semantic, procedural):
        self.episodic = episodic
        self.semantic = semantic
        self.procedural = procedural

    def search_all(self, query: str, limit: int = 5) -> dict:
        """Search across all memory types and return unified results.

        Returns a dict with categorized results from each memory store.
        """
        # Episodic: vector similarity with recency/importance scoring
        episodic_results = self.episodic.search(query, limit=limit)

        # Semantic: knowledge graph traversal
        keywords = [w for w in query.split() if len(w) > 3][:5]
        semantic_results = []
        for keyword in keywords:
            result = self.semantic.query(keyword, depth=2)
            if result["found"]:
                semantic_results.extend(result["facts"])
        # Deduplicate semantic facts
        seen = set()
        unique_semantic = []
        for f in semantic_results:
            key = (f["subject"], f["predicate"], f["object"])
            if key not in seen:
                seen.add(key)
                unique_semantic.append(f)

        # Procedural: skill matching
        procedural_results = self.procedural.search(query, limit=3)

        return {
            "episodic": episodic_results,
            "semantic": unique_semantic[:limit * 2],
            "procedural": procedural_results,
            "query": query,
        }

    def search_with_graph_expansion(self, query: str, limit: int = 5) -> dict:
        """Graph-aware retrieval — follows wikilinks for richer context.

        1. Vector search for initial matches
        2. For each match, check knowledge graph for connected entities
        3. Pull linked context for expanded results
        """
        # Step 1: Primary vector search
        primary = self.episodic.search(query, limit=limit)

        # Step 2: Extract entities from results and expand via graph
        expanded_facts = []
        for mem in primary:
            # Extract potential entity names from memory content
            words = mem["content"].split()
            # Look for multi-word entities (simple heuristic: capitalized sequences)
            entities = []
            current_entity = []
            for word in words:
                cleaned = word.strip(".,;:!?()[]{}\"'")
                if cleaned and (cleaned[0].isupper() or cleaned.startswith("#")):
                    current_entity.append(cleaned)
                else:
                    if current_entity:
                        entities.append(" ".join(current_entity))
                        current_entity = []
            if current_entity:
                entities.append(" ".join(current_entity))

            # Query graph for each entity
            for entity in entities[:3]:
                result = self.semantic.query(entity, depth=1)
                if result["found"]:
                    expanded_facts.extend(result["facts"])

        # Deduplicate
        seen = set()
        unique_expanded = []
        for f in expanded_facts:
            key = (f["subject"], f["predicate"], f["object"])
            if key not in seen:
                seen.add(key)
                unique_expanded.append(f)

        return {
            "primary": primary,
            "expanded_facts": unique_expanded[:limit * 2],
            "query": query,
        }

    def _rate_relevance(self, query: str, memory_content: str) -> int:
        """Use the LLM to rate a memory's relevance to the query (1-10).

        Implements the CRAG (Corrective RAG) evaluation step: before using
        a retrieved memory, ask the LLM whether it actually answers the query.

        Args:
            query: The user's search query.
            memory_content: The text content of the retrieved memory.

        Returns:
            Integer score 1-10 (10 = perfectly relevant). Returns 1 on error.
        """
        prompt = (
            "Rate how relevant the following MEMORY is to the QUERY.\n"
            "Respond with ONLY a single integer from 1 to 10.\n"
            "1 = completely irrelevant, 10 = directly answers the query.\n\n"
            f"QUERY: {query}\n\n"
            f"MEMORY: {memory_content[:1500]}\n\n"
            "RELEVANCE SCORE:"
        )
        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            raw = response.get("response", "").strip()
            # Extract the first integer found in the response
            for token in raw.split():
                cleaned = token.strip(".,;:!?()[]")
                if cleaned.isdigit():
                    score = int(cleaned)
                    return max(1, min(score, 10))
            logger.warning(f"[CRAG] Could not parse relevance score from: {raw!r}")
            return 1
        except Exception as e:
            logger.warning(f"[CRAG] Relevance rating failed: {e}")
            return 1

    def validated_search(
        self,
        query: str,
        limit: int = 5,
        threshold: int = CRAG_RELEVANCE_THRESHOLD,
    ) -> dict:
        """CRAG-pattern search: retrieve, validate, and filter memories.

        Performs a standard search_all, then uses the LLM to score each
        episodic memory's relevance to the query. Memories scoring below
        the threshold are filtered out, preventing irrelevant context from
        poisoning downstream responses.

        Args:
            query: The search query.
            limit: Maximum number of results per memory type.
            threshold: Minimum LLM-rated relevance score (1-10) to keep
                       a memory. Defaults to CRAG_RELEVANCE_THRESHOLD (4).

        Returns:
            Same structure as search_all, but with an extra
            'relevance_score' field on each episodic memory and
            low-scoring memories removed. Also includes a
            'filtered_count' key showing how many were dropped.
        """
        # Step 1: Standard multi-source retrieval
        raw_results = self.search_all(query, limit=limit)

        # Step 2: Validate each episodic memory with LLM
        validated = []
        filtered_count = 0

        for mem in raw_results.get("episodic", []):
            relevance_score = self._rate_relevance(query, mem["content"])
            if relevance_score >= threshold:
                mem["relevance_score"] = relevance_score
                validated.append(mem)
            else:
                filtered_count += 1
                logger.info(
                    f"[CRAG] Filtered memory {mem.get('id', '?')} "
                    f"(relevance={relevance_score} < {threshold}): "
                    f"{mem['content'][:60]}..."
                )

        # Re-sort validated memories by relevance score (descending)
        validated.sort(key=lambda m: m.get("relevance_score", 0), reverse=True)

        raw_results["episodic"] = validated
        raw_results["filtered_count"] = filtered_count
        logger.info(
            f"[CRAG] Validated search: kept {len(validated)}, "
            f"filtered {filtered_count} episodic memories"
        )
        return raw_results

    def format_context(self, results: dict, max_tokens: int = 3000) -> str:
        """Format retrieval results into a context string for the LLM."""
        parts = []
        char_budget = max_tokens * 4  # rough tokens→chars

        # Episodic memories
        if results.get("episodic"):
            lines = []
            for m in results["episodic"]:
                lines.append(
                    f"- [{m['timestamp']}] (score={m['score']:.2f}) {m['content']}"
                )
            section = "**Past Experiences:**\n" + "\n".join(lines)
            parts.append(section)

        # Semantic facts
        facts = results.get("semantic", []) or results.get("expanded_facts", [])
        if facts:
            lines = [
                f"- {f['subject']} ──[{f['predicate']}]──► {f['object']}"
                for f in facts[:10]
            ]
            section = "**Known Facts:**\n" + "\n".join(lines)
            parts.append(section)

        # Procedural skills
        if results.get("procedural"):
            lines = []
            for p in results["procedural"]:
                lines.append(
                    f"- When: {p['trigger']}\n  Do: {p['strategy']}"
                    f"\n  (success: {p['success_rate']:.0%})"
                )
            section = "**Known Procedures:**\n" + "\n".join(lines)
            parts.append(section)

        combined = "\n\n".join(parts)

        # Truncate if over budget
        if len(combined) > char_budget:
            combined = combined[:char_budget] + "\n...(truncated)"

        return combined
