"""Memory Consolidation Engine — the AI equivalent of sleep.

Periodically:
1. Extracts semantic facts from recent episodic memories
2. Identifies patterns → creates procedural skills
3. Generates higher-order reflections
4. Applies forgetting curves (memory decay)
5. Resolves contradictions in the knowledge graph

Based on:
- Generative Agents (Stanford 2023) — reflection + importance trigger
- Human memory consolidation — hippocampus → neocortex transfer
- Ebbinghaus forgetting curve
"""
import logging
import ollama

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)


class ConsolidationEngine:
    """Runs periodic consolidation to strengthen long-term memory."""

    def __init__(self, episodic, semantic, procedural):
        self.episodic = episodic
        self.semantic = semantic
        self.procedural = procedural

    def should_consolidate(self) -> bool:
        """Check if consolidation is needed (importance threshold exceeded)."""
        importance_sum = self.episodic.get_importance_sum_since_last_reflection()
        return importance_sum >= _config.IMPORTANCE_THRESHOLD

    def run(self):
        """Full consolidation cycle — extract, pattern, reflect, decay."""
        logger.info("[Consolidation] Starting...")

        recent = self.episodic.get_recent(
            hours=_config.CONSOLIDATION_INTERVAL_HOURS, limit=50
        )
        if not recent:
            logger.info("[Consolidation] No recent memories to consolidate.")
            return

        # Phase 1: Extract semantic facts from recent episodes
        fact_count = self._extract_facts(recent)
        logger.info(f"[Consolidation] Phase 1: Extracted {fact_count} facts from {len(recent)} episodes")

        # Phase 2: Identify patterns → create procedures
        proc_count = self._identify_patterns(recent)
        logger.info(f"[Consolidation] Phase 2: Created {proc_count} new procedures")

        # Phase 3: Generate reflections
        reflection_count = self._generate_reflections(recent)
        logger.info(f"[Consolidation] Phase 3: Generated {reflection_count} reflections")

        logger.info("[Consolidation] Complete.")
        return {
            "episodes_processed": len(recent),
            "facts_extracted": fact_count,
            "procedures_created": proc_count,
            "reflections_generated": reflection_count,
        }

    def _extract_facts(self, memories: list[dict]) -> int:
        """Phase 1: Extract semantic triples from episodic memories."""
        combined_text = "\n".join([
            f"- {m.get('content', '')}" for m in memories[:30]
            if m.get("memory_type") != "reflection"
        ])
        if not combined_text.strip():
            return 0

        triples = self.semantic.extract_triples(combined_text)
        if triples:
            self.semantic.add_triples(triples, source_id="consolidation")
        return len(triples)

    def _identify_patterns(self, memories: list[dict]) -> int:
        """Phase 2: Find recurring patterns → create procedural memories."""
        if len(memories) < 5:
            return 0

        text = "\n".join([
            f"- {m.get('content', '')}" for m in memories[:30]
            if m.get("memory_type") != "reflection"
        ])

        prompt = (
            "Analyze these recent experiences and identify recurring patterns "
            "that could become reusable procedures or rules.\n\n"
            "For each pattern found, provide EXACTLY this format:\n"
            "TRIGGER: [when this situation arises]\n"
            "STRATEGY: [what to do, step by step]\n"
            "CATEGORY: [debugging/deployment/development/communication/other]\n"
            "---\n\n"
            "If no clear patterns exist, respond with NONE.\n\n"
            f"Experiences:\n{text}\n\nPatterns:"
        )

        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            raw = response.get("response", "")
        except Exception as e:
            logger.warning(f"Pattern identification failed: {e}")
            return 0

        if "NONE" in raw.upper() and len(raw.strip()) < 20:
            return 0

        # Parse structured output
        count = 0
        current = {"trigger": "", "strategy": "", "category": "general"}
        for line in raw.split("\n"):
            line = line.strip()
            if line.startswith("TRIGGER:"):
                current["trigger"] = line[8:].strip()
            elif line.startswith("STRATEGY:"):
                current["strategy"] = line[9:].strip()
            elif line.startswith("CATEGORY:"):
                current["category"] = line[9:].strip().lower()
            elif line == "---" or (current["trigger"] and current["strategy"] and not line):
                if current["trigger"] and current["strategy"]:
                    self.procedural.add(
                        trigger=current["trigger"],
                        strategy=current["strategy"],
                        category=current["category"],
                    )
                    count += 1
                current = {"trigger": "", "strategy": "", "category": "general"}

        # Handle last entry
        if current["trigger"] and current["strategy"]:
            self.procedural.add(
                trigger=current["trigger"],
                strategy=current["strategy"],
                category=current["category"],
            )
            count += 1

        return count

    def _generate_reflections(self, memories: list[dict]) -> int:
        """Phase 3: Generate higher-order insights from recent memories."""
        if len(memories) < 3:
            return 0

        # Sort by importance, take top memories
        sorted_mems = sorted(
            memories,
            key=lambda m: m.get("importance", 0),
            reverse=True,
        )[:20]

        text = "\n".join([
            f"[{m.get('timestamp', '?')}] (importance: {m.get('importance', '?')}) "
            f"{m.get('content', '')}"
            for m in sorted_mems
        ])

        prompt = (
            "Based on these recent memories, generate 3-5 high-level insights "
            "or reflections. These should be broader patterns, lessons, or "
            "realizations that go beyond any single memory.\n\n"
            f"Memories:\n{text}\n\n"
            "Reflections (one per line, starting with '- '):"
        )

        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            raw = response.get("response", "")
        except Exception as e:
            logger.warning(f"Reflection generation failed: {e}")
            return 0

        count = 0
        for line in raw.split("\n"):
            line = line.strip()
            if line.startswith("- ") or line.startswith("* "):
                reflection = line[2:].strip()
                if len(reflection) > 20:
                    self.episodic.add(
                        content=reflection,
                        importance=8,
                        memory_type="reflection",
                    )
                    count += 1

        return count
