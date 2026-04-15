"""ReAct Reasoning Engine — interleaved thinking and tool use.

Based on:
- ReAct (Yao et al., Princeton 2022) — Reasoning + Acting
- Reflexion (Shinn et al., 2023) — self-reflection after failure
- Tree-of-Thought (Yao et al., 2023) — branching reasoning paths
"""
import logging
import ollama

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)


class ReActEngine:
    """Reasoning engine that combines memory retrieval with multi-step thinking."""

    def __init__(self, episodic, semantic, procedural):
        self.episodic = episodic
        self.semantic = semantic
        self.procedural = procedural

    def think_deeply(
        self,
        problem: str,
        approach: str = "analyze",
        strategy_modules: list = None,
    ) -> str:
        """System 2 reasoning — deliberate, multi-step analysis.

        Pulls context from all three memory types, then reasons.
        """
        # 1. Gather context from all memory types
        episodic_ctx = self.episodic.search(problem, limit=3)
        procedural_ctx = self.procedural.search(problem, limit=2)

        # Simple keyword extraction for graph lookup
        keywords = [w for w in problem.split() if len(w) > 3][:5]
        semantic_ctx = []
        for keyword in keywords:
            result = self.semantic.query(keyword, depth=1)
            if result["found"]:
                semantic_ctx.extend(result["facts"])

        # 2. Build rich context
        context_parts = []

        if episodic_ctx:
            ep_text = "\n".join([
                f"- [{m['timestamp']}] {m['content']}" for m in episodic_ctx
            ])
            context_parts.append(f"**Past experiences:**\n{ep_text}")

        if semantic_ctx:
            # Deduplicate
            seen = set()
            unique = []
            for f in semantic_ctx:
                key = (f["subject"], f["predicate"], f["object"])
                if key not in seen:
                    seen.add(key)
                    unique.append(f)
            kg_text = "\n".join([
                f"- {f['subject']} ──[{f['predicate']}]──► {f['object']}"
                for f in unique[:10]
            ])
            context_parts.append(f"**Known facts (knowledge graph):**\n{kg_text}")

        if procedural_ctx:
            proc_text = "\n".join([
                f"- When: {p['trigger']}\n  Do: {p['strategy']}\n  "
                f"(success rate: {p['success_rate']:.0%}, used {p['times_used']}x)"
                for p in procedural_ctx
            ])
            context_parts.append(f"**Known procedures:**\n{proc_text}")

        context = "\n\n".join(context_parts) if context_parts else "No relevant memories found."

        # 3. Build reasoning prompt based on approach
        approach_instructions = {
            "analyze": "Analyze this problem thoroughly. Break it down, identify root causes, and explain your reasoning.",
            "compare": "Compare the alternatives. List pros/cons of each option and recommend the best approach.",
            "plan": "Create a step-by-step plan. Consider dependencies, risks, and fallback options.",
            "debug": "Debug this systematically. Form hypotheses, identify what to check, and narrow down the cause.",
            "design": "Design a solution. Consider requirements, constraints, trade-offs, and architecture.",
        }
        instruction = approach_instructions.get(approach, approach_instructions["analyze"])

        # 4. Include reasoning modules if provided
        module_text = ""
        if strategy_modules:
            module_text = f"\n\nApply these reasoning strategies: {', '.join(strategy_modules)}"

        prompt = (
            f"You are a reasoning engine with access to memory. "
            f"Think carefully and systematically.\n\n"
            f"**Approach:** {approach}\n"
            f"**Task:** {instruction}\n"
            f"**Problem:** {problem}\n\n"
            f"**Retrieved context from memory:**\n{context}"
            f"{module_text}\n\n"
            f"Think step by step. What do you know? What's missing? "
            f"What are the options? What's the best path forward?\n\n"
            f"Reasoning:"
        )

        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            reasoning = response.get("response", "Unable to generate reasoning.")
        except Exception as e:
            logger.warning(f"Reasoning failed: {e}")
            reasoning = f"Reasoning engine error: {e}"

        return reasoning

    def reflect_on_action(self, action: str, outcome: str, success: bool) -> str:
        """Reflexion — learn from an action's outcome.

        Generates a verbal reflection that gets stored as episodic memory.
        """
        prompt = (
            "Reflect on this action and its outcome. What went well? "
            "What could be improved? What should be remembered for next time?\n\n"
            f"Action taken: {action}\n"
            f"Outcome: {outcome}\n"
            f"Success: {'Yes' if success else 'No'}\n\n"
            "Reflection (2-3 sentences, focus on lessons learned):"
        )

        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            reflection = response.get("response", "").strip()
        except Exception as e:
            reflection = f"Reflection failed: {e}"

        # Store as episodic memory
        self.episodic.add(
            content=f"Reflection: {reflection}\n(Action: {action}, Outcome: {outcome})",
            importance=7 if not success else 5,
            memory_type="reflection",
        )

        return reflection
