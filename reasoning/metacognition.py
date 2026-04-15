"""Meta-Cognition — System 1/2 routing and confidence monitoring.

Based on:
- Kahneman's Thinking Fast & Slow → System 1 (fast) vs System 2 (deliberate)
- Self-Discover (Google DeepMind 2024) → LLM selects reasoning modules
"""
import logging
import ollama

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)


class MetaCognition:
    """Routes between fast/slow reasoning and monitors confidence."""

    def assess_complexity(self, query: str, context: str = "") -> dict:
        """Decide whether to use System 1 (fast) or System 2 (slow) thinking."""
        prompt = (
            "Assess this query's complexity for an AI assistant.\n\n"
            f"Query: {query}\n"
            f"Context: {context[:500] if context else 'None'}\n\n"
            "Rate each dimension 1-10:\n"
            "NOVELTY: (1=routine, 10=never seen before)\n"
            "COMPLEXITY: (1=single fact, 10=many interconnected parts)\n"
            "STAKES: (1=casual, 10=critical/irreversible)\n"
            "CONFIDENCE: (1=no idea, 10=certain)\n\n"
            "Then decide:\n"
            "SYSTEM: 1 (fast/direct) or 2 (slow/deliberate)\n"
            "REASON: one sentence why\n\n"
            "Respond in EXACTLY the format above."
        )

        result = {
            "system": 1,
            "reason": "default fast path",
            "novelty": 3,
            "complexity": 3,
            "stakes": 3,
            "confidence": 7,
        }

        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            raw = response.get("response", "")

            for line in raw.split("\n"):
                line = line.strip()
                if line.startswith("SYSTEM:"):
                    result["system"] = 2 if "2" in line[7:] else 1
                elif line.startswith("REASON:"):
                    result["reason"] = line[7:].strip()
                elif ":" in line:
                    key, val = line.split(":", 1)
                    key = key.strip().lower()
                    if key in ("novelty", "complexity", "stakes", "confidence"):
                        try:
                            result[key] = int(
                                "".join(c for c in val.strip()[:3] if c.isdigit()) or "5"
                            )
                        except ValueError:
                            pass
        except Exception as e:
            logger.warning(f"Complexity assessment failed: {e}")

        return result

    def select_reasoning_strategy(self, problem: str) -> dict:
        """Self-Discover: select reasoning modules for the problem."""
        prompt = (
            "You are selecting the best reasoning strategy for a problem.\n\n"
            "Available reasoning modules:\n"
            "1. DECOMPOSE — Break into subtasks\n"
            "2. ANALOGIZE — Find similar past problems\n"
            "3. CONSTRAIN — Identify constraints and requirements\n"
            "4. EDGE_CASES — Think about what could go wrong\n"
            "5. VERIFY — Check with examples\n"
            "6. COMPARE — Evaluate alternatives\n"
            "7. REVERSE — Work backwards from the goal\n"
            "8. FIRST_PRINCIPLES — Reason from fundamentals\n\n"
            f"Problem: {problem}\n\n"
            "Select 2-4 most relevant modules (comma-separated numbers):\n"
            "SELECTED: \n"
            "PLAN: (one sentence on how to apply them)"
        )

        result = {"modules": ["DECOMPOSE", "VERIFY"], "plan": ""}

        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            raw = response.get("response", "")

            module_map = {
                "1": "DECOMPOSE", "2": "ANALOGIZE", "3": "CONSTRAIN",
                "4": "EDGE_CASES", "5": "VERIFY", "6": "COMPARE",
                "7": "REVERSE", "8": "FIRST_PRINCIPLES",
            }

            for line in raw.split("\n"):
                line = line.strip()
                if line.startswith("SELECTED:"):
                    nums = [n.strip() for n in line[9:].split(",")]
                    result["modules"] = [
                        module_map.get(n, n) for n in nums if n in module_map
                    ] or ["DECOMPOSE", "VERIFY"]
                elif line.startswith("PLAN:"):
                    result["plan"] = line[5:].strip()
        except Exception as e:
            logger.warning(f"Strategy selection failed: {e}")

        return result
