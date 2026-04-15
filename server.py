"""Cognitive Brain MCP Server — exposes memory + reasoning to Claude Code.

Tools exposed:
  Memory:     remember, recall, learn_facts, query_knowledge
  Procedural: find_procedure, learn_procedure
  Reasoning:  think_deeply, reflect
  Vault:      search_vault, ingest_vault
  Meta:       brain_stats
"""
import asyncio
import logging
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from memory.episodic import EpisodicMemory
from memory.semantic import SemanticMemory
from memory.procedural import ProceduralMemory
from memory.consolidation import ConsolidationEngine
from reasoning.metacognition import MetaCognition
from reasoning.react_engine import ReActEngine
from retrieval.hybrid_search import HybridRetrieval
from config import VAULT_PATH, DB_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("cognitive-brain")

# --- Initialize all components ---
logger.info("Initializing Cognitive Brain...")
episodic = EpisodicMemory()
semantic = SemanticMemory()
procedural = ProceduralMemory()
consolidation = ConsolidationEngine(episodic, semantic, procedural)
metacognition = MetaCognition()
react_engine = ReActEngine(episodic, semantic, procedural)
retrieval = HybridRetrieval(episodic, semantic, procedural)
logger.info("All components initialized.")

app = Server("cognitive-brain")


# ============================================================
# TOOL DEFINITIONS
# ============================================================

@app.list_tools()
async def list_tools():
    return [
        # --- Memory ---
        Tool(
            name="remember",
            description=(
                "Store a new memory. Use when the user shares important "
                "information, experiences, decisions, or preferences that "
                "should be remembered across sessions. Also extracts facts "
                "into the knowledge graph automatically."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "What to remember",
                    },
                    "importance": {
                        "type": "integer",
                        "description": "1-10 importance (default 5)",
                        "default": 5,
                    },
                    "memory_type": {
                        "type": "string",
                        "enum": [
                            "observation", "decision", "preference",
                            "lesson", "plan",
                        ],
                        "default": "observation",
                    },
                },
                "required": ["content"],
            },
        ),
        Tool(
            name="recall",
            description=(
                "Search memories by semantic similarity. Returns memories "
                "scored by recency, importance, and relevance (Generative "
                "Agents formula). Use when you need context from past "
                "conversations or experiences."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for",
                    },
                    "limit": {"type": "integer", "default": 5},
                    "memory_type": {
                        "type": "string",
                        "enum": [
                            "observation", "reflection", "decision",
                            "preference", "lesson", "plan",
                        ],
                        "description": "Optional: filter by type",
                    },
                },
                "required": ["query"],
            },
        ),

        # --- Knowledge Graph ---
        Tool(
            name="learn_facts",
            description=(
                "Extract factual relationships from text and store in the "
                "knowledge graph as (subject, predicate, object) triples. "
                "Use when the user shares factual information."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text containing facts to extract",
                    },
                },
                "required": ["text"],
            },
        ),
        Tool(
            name="query_knowledge",
            description=(
                "Query the knowledge graph for facts about an entity. "
                "Traverses relationships for multi-hop reasoning. "
                "Use for questions like 'what connects X to Y?'"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "entity": {
                        "type": "string",
                        "description": "Entity to look up",
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Hops to traverse (1-3)",
                        "default": 2,
                    },
                },
                "required": ["entity"],
            },
        ),

        # --- Procedural ---
        Tool(
            name="find_procedure",
            description=(
                "Search for known procedures or strategies for the current "
                "situation. Returns previously learned approaches with "
                "success rates."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "situation": {
                        "type": "string",
                        "description": "Current situation or problem",
                    },
                    "limit": {"type": "integer", "default": 3},
                },
                "required": ["situation"],
            },
        ),
        Tool(
            name="learn_procedure",
            description=(
                "Store a new procedure that worked. Use after successfully "
                "solving a problem to remember the approach for next time."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "trigger": {
                        "type": "string",
                        "description": "When to use this procedure",
                    },
                    "strategy": {
                        "type": "string",
                        "description": "Step-by-step approach",
                    },
                    "category": {
                        "type": "string",
                        "default": "general",
                    },
                },
                "required": ["trigger", "strategy"],
            },
        ),

        # --- Reasoning ---
        Tool(
            name="think_deeply",
            description=(
                "Engage System 2 (slow, deliberate) reasoning. Pulls from "
                "all memory types to inform multi-step analysis. Use for "
                "complex problems that need careful thinking."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "problem": {
                        "type": "string",
                        "description": "Problem to reason about",
                    },
                    "approach": {
                        "type": "string",
                        "enum": [
                            "analyze", "compare", "plan", "debug", "design",
                        ],
                        "default": "analyze",
                    },
                },
                "required": ["problem"],
            },
        ),
        Tool(
            name="reflect",
            description=(
                "Trigger a consolidation/reflection cycle. Reviews recent "
                "memories, extracts patterns, generates higher-order insights. "
                "Like the brain's sleep process."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),

        # --- Vault Search ---
        Tool(
            name="search_vault",
            description=(
                "Search the indexed vault notes by semantic similarity. "
                "Use when you need content from the user's knowledge base "
                "or Obsidian vault."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query",
                    },
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="ingest_vault",
            description=(
                "Index or re-index the Obsidian vault into the brain. "
                "Run this when the vault has new notes that need indexing."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "vault_path": {
                        "type": "string",
                        "description": "Path to vault (uses default if omitted)",
                    },
                },
            },
        ),

        # --- Meta ---
        Tool(
            name="brain_stats",
            description="Get statistics about the cognitive brain state.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


# ============================================================
# TOOL HANDLERS
# ============================================================

@app.call_tool()
async def call_tool(name: str, arguments: dict):
    try:
        return await _handle_tool(name, arguments)
    except Exception as e:
        logger.error(f"Tool '{name}' failed: {e}", exc_info=True)
        return [TextContent(type="text", text=f"Error in {name}: {e}")]


async def _handle_tool(name: str, arguments: dict):

    # ----- REMEMBER -----
    if name == "remember":
        content = arguments["content"]
        importance = arguments.get("importance", 5)
        memory_type = arguments.get("memory_type", "observation")

        mem_id = episodic.add(
            content=content,
            importance=importance,
            memory_type=memory_type,
        )

        # Extract KG facts in background (non-blocking for fast response)
        try:
            import threading
            def _extract_bg():
                try:
                    triples = semantic.extract_triples(content)
                    if triples:
                        semantic.add_triples(triples, source_id=mem_id)
                except Exception as e:
                    logger.warning(f"Background KG extraction failed: {e}")
            threading.Thread(target=_extract_bg, daemon=True).start()
        except Exception:
            pass

        return [TextContent(
            type="text",
            text=(
                f"Stored memory `{mem_id}` (type={memory_type}, "
                f"importance={importance}). "
                f"Knowledge graph extraction running in background."
            ),
        )]

    # ----- RECALL -----
    elif name == "recall":
        memories = episodic.search(
            query=arguments["query"],
            limit=arguments.get("limit", 5),
            memory_type=arguments.get("memory_type"),
        )
        if not memories:
            return [TextContent(type="text", text="No relevant memories found.")]

        lines = []
        for m in memories:
            lines.append(
                f"**[{m['memory_type']}]** {m['timestamp']} "
                f"(score={m['score']}, importance={m['importance']})\n"
                f"{m['content']}"
            )
        return [TextContent(type="text", text="\n\n---\n\n".join(lines))]

    # ----- LEARN FACTS -----
    elif name == "learn_facts":
        triples = semantic.extract_triples(arguments["text"])
        if not triples:
            return [TextContent(type="text", text="No clear facts extracted.")]

        semantic.add_triples(triples)
        facts_str = "\n".join(
            f"  {s} → {p} → {o}" for s, p, o in triples
        )
        return [TextContent(
            type="text",
            text=f"Learned {len(triples)} facts:\n{facts_str}",
        )]

    # ----- QUERY KNOWLEDGE -----
    elif name == "query_knowledge":
        result = semantic.query(
            arguments["entity"],
            depth=arguments.get("depth", 2),
        )
        if not result["found"]:
            return [TextContent(
                type="text",
                text=f"No knowledge about '{arguments['entity']}' in the graph.",
            )]

        lines = [
            f"  {f['subject']} ──[{f['predicate']}]──► {f['object']}"
            for f in result["facts"]
        ]
        return [TextContent(
            type="text",
            text=f"Knowledge about **{arguments['entity']}**:\n" + "\n".join(lines),
        )]

    # ----- FIND PROCEDURE -----
    elif name == "find_procedure":
        procedures = procedural.search(
            arguments["situation"],
            limit=arguments.get("limit", 3),
        )
        if not procedures:
            return [TextContent(
                type="text",
                text="No known procedures for this situation.",
            )]

        lines = []
        for p in procedures:
            lines.append(
                f"**Trigger:** {p['trigger']}\n"
                f"**Strategy:** {p['strategy']}\n"
                f"**Success rate:** {p['success_rate']:.0%} "
                f"({p['times_used']} uses)"
            )
        return [TextContent(type="text", text="\n\n---\n\n".join(lines))]

    # ----- LEARN PROCEDURE -----
    elif name == "learn_procedure":
        proc_id = procedural.add(
            trigger=arguments["trigger"],
            strategy=arguments["strategy"],
            category=arguments.get("category", "general"),
        )
        return [TextContent(
            type="text",
            text=f"Stored procedure `{proc_id}`",
        )]

    # ----- THINK DEEPLY -----
    elif name == "think_deeply":
        problem = arguments["problem"]
        approach = arguments.get("approach", "analyze")

        # Use metacognition to select strategy
        strategy = metacognition.select_reasoning_strategy(problem)
        logger.info(
            f"Reasoning: approach={approach}, "
            f"modules={strategy['modules']}, plan={strategy['plan']}"
        )

        # Execute reasoning with memory context
        result = react_engine.think_deeply(
            problem=problem,
            approach=approach,
            strategy_modules=strategy["modules"],
        )

        # Store the reasoning as an episodic memory
        episodic.add(
            content=f"Reasoned about: {problem[:100]}...\nConclusion: {result[:200]}...",
            importance=6,
            memory_type="observation",
        )

        return [TextContent(
            type="text",
            text=(
                f"**Strategy:** {', '.join(strategy['modules'])}\n"
                f"**Plan:** {strategy['plan']}\n\n"
                f"---\n\n{result}"
            ),
        )]

    # ----- REFLECT -----
    elif name == "reflect":
        if consolidation.should_consolidate():
            result = consolidation.run()
            return [TextContent(
                type="text",
                text=(
                    "Reflection/consolidation complete:\n"
                    f"- Episodes processed: {result['episodes_processed']}\n"
                    f"- Facts extracted: {result['facts_extracted']}\n"
                    f"- Procedures created: {result['procedures_created']}\n"
                    f"- Reflections generated: {result['reflections_generated']}"
                ),
            )]
        else:
            # Force a lighter reflection anyway
            recent = episodic.get_recent(hours=48, limit=20)
            if recent:
                consolidation._generate_reflections(recent)
                return [TextContent(
                    type="text",
                    text="Generated reflections from recent memories.",
                )]
            return [TextContent(
                type="text",
                text="Not enough memories to generate reflections yet.",
            )]

    # ----- SEARCH VAULT -----
    elif name == "search_vault":
        import lancedb
        db = lancedb.connect(str(DB_PATH))
        try:
            table = db.open_table("vault_notes")
        except Exception:
            return [TextContent(
                type="text",
                text="Vault not indexed yet. Use `ingest_vault` first.",
            )]

        import ollama as _ollama
        from config import EMBED_MODEL
        query = arguments["query"]
        limit = arguments.get("limit", 5)

        try:
            resp = _ollama.embed(model=EMBED_MODEL, input=query)
            query_vec = resp["embeddings"][0]
            results = table.search(query_vec).limit(limit).to_pandas()
        except Exception as e:
            return [TextContent(type="text", text=f"Search failed: {e}")]

        if results.empty:
            return [TextContent(type="text", text="No matching notes found.")]

        lines = []
        for _, row in results.iterrows():
            lines.append(
                f"## {row['note_title']}"
                + (f" > {row['heading_path']}" if row.get('heading_path') else "")
                + f"\n**Path:** {row['note_path']}"
                + f" | **Tags:** {row.get('tags_json', '')}\n\n"
                + row["text"]
            )
        return [TextContent(type="text", text="\n\n---\n\n".join(lines))]

    # ----- INGEST VAULT -----
    elif name == "ingest_vault":
        from ingestion.ingest import ingest_vault as do_ingest
        vault = arguments.get("vault_path", str(VAULT_PATH))
        result = do_ingest(vault_path=vault, rebuild=True)
        return [TextContent(
            type="text",
            text=(
                f"Vault ingestion complete:\n"
                f"- Files: {result.get('files', 0)}\n"
                f"- Chunks indexed: {result.get('chunks', 0)}\n"
                + (f"- Error: {result['error']}" if "error" in result else "")
            ),
        )]

    # ----- BRAIN STATS -----
    elif name == "brain_stats":
        kg_stats = semantic.stats()
        ep_count = episodic.count()
        proc_count = procedural.count()
        needs_consolidation = consolidation.should_consolidate()

        # Check vault index
        vault_chunks = 0
        try:
            import lancedb
            db = lancedb.connect(str(DB_PATH))
            vt = db.open_table("vault_notes")
            vault_chunks = vt.count_rows()
        except Exception:
            pass

        return [TextContent(
            type="text",
            text=(
                "**Cognitive Brain Status:**\n"
                f"- Episodic memories: {ep_count}\n"
                f"- Knowledge graph: {kg_stats['nodes']} entities, "
                f"{kg_stats['edges']} relationships, "
                f"{kg_stats['communities']} topic clusters\n"
                f"- Procedural skills: {proc_count}\n"
                f"- Vault chunks indexed: {vault_chunks}\n"
                f"- Consolidation needed: {needs_consolidation}\n"
                f"- DB path: {DB_PATH}\n"
                f"- Vault path: {VAULT_PATH}"
            ),
        )]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


# ============================================================
# MAIN
# ============================================================

async def main():
    logger.info("Starting Cognitive Brain MCP Server...")

    # Check if consolidation needed at startup
    if consolidation.should_consolidate():
        logger.info("Running startup consolidation...")
        consolidation.run()

    # Start vault file watcher if vault exists
    if VAULT_PATH.exists():
        try:
            from ingestion.watcher import start_watcher
            start_watcher(str(VAULT_PATH))
            logger.info(f"File watcher active on {VAULT_PATH}")
        except Exception as e:
            logger.warning(f"Could not start file watcher: {e}")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
