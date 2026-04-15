# Cognitive Brain

** Long-term memory + autonomous reasoning for AI agents.**

A local-first MCP server that gives Claude Code (or any MCP-compatible AI) persistent memory that works like a human brain — it remembers experiences, learns facts, builds skills, and gets smarter over time.

```
You: "How did we fix the MQTT issue last month?"

Claude (with Cognitive Brain):
  recall("MQTT issue fix") →
    [2026-03-08] "Root cause: expired TLS certificate. Fixed by renewing cert
     and adding 60-day rotation cron job."
  find_procedure("MQTT connection failure") →
    "1. Check cert expiry  2. Renew with certbot  3. Restart edge agent"
    Success rate: 83% (5/6 uses)
  query_knowledge("MQTT") →
    MQTT ──[uses]──> TLS mutual auth
    Edge Agent ──[connects_via]──> MQTT
    TLS Certificate ──[expires_every]──> 90 days
```

---

## Why This Exists

Every AI conversation starts from zero. Claude doesn't remember what you discussed yesterday, what bugs you fixed, or what your preferences are. Current solutions are either:

- **Too simple** — ChatGPT Memory stores flat facts ("user likes Python"), can't do multi-hop reasoning
- **Cloud-only** — Mem0, Zep require sending your data to external servers
- **Single memory type** — Most systems only have vector search, no knowledge graph or skill library

Cognitive Brain solves all three with a **triple memory architecture** that runs entirely on your machine.

## Architecture

```
              Human Brain                    Cognitive Brain
              ───────────                    ───────────────

              Episodic Memory                Episodic Memory (LanceDB)
              "what happened"                Vector store with decay scoring
                                             Surprise-based importance

              Semantic Memory                Semantic Memory (NetworkX)
              "what I know"                  Knowledge graph with temporal validity
                                             Multi-hop reasoning

              Procedural Memory              Procedural Memory (LanceDB)
              "how to do things"             Skill library with success rates

              Sleep Consolidation            Consolidation Engine
              compress + organize            Deduplicate, extract patterns,
                                             generate reflections, decay old memories

              Metacognition                  Reasoning Engine
              "should I think harder?"       System 1/2 routing, strategy selection
```

## Features

### Triple Memory System
- **Episodic Memory** — stores experiences with timestamps, scored by recency x importance x relevance ([Generative Agents](https://arxiv.org/abs/2304.03442) formula)
- **Semantic Memory** — knowledge graph with entities and relationships, supports multi-hop traversal ("what connects X to Y?")
- **Procedural Memory** — learned strategies with trigger/response patterns and success rate tracking

### Novel Techniques (Not Found in Competitors)
- **Surprise-Based Importance** — novel information gets stronger encoding, redundant info gets reduced (inspired by [Google Titans/MIRAS](https://arxiv.org/abs/2501.00663))
- **CRAG Retrieval Validation** — LLM validates each retrieved memory's relevance before injection, filtering irrelevant context ([Corrective RAG](https://arxiv.org/abs/2401.15884))
- **Temporal Validity** — knowledge graph edges carry `valid_from`/`valid_to` timestamps; when facts change, old edges get marked superseded (inspired by [Zep/Graphiti](https://github.com/getzep/graphiti))
- **Memory Consolidation** — periodic "sleep" process that deduplicates, extracts patterns into procedural skills, generates reflections, and applies Ebbinghaus forgetting curves

### Production Features
- **11 MCP Tools** — `remember`, `recall`, `learn_facts`, `query_knowledge`, `find_procedure`, `learn_procedure`, `think_deeply`, `reflect`, `search_vault`, `ingest_vault`, `brain_stats`
- **Garbage Collection** — deduplication (cosine > 0.95), decay, archival
- **Vault Ingestion** — index Markdown notes (Obsidian-compatible) with heading-based chunking
- **File Watcher** — auto re-indexes notes on save
- **100% Local** — runs entirely on your machine, no cloud, no API keys required

## Quick Start

### Prerequisites

```bash
# Install Ollama
brew install ollama   # macOS
# or: curl -fsSL https://ollama.com/install.sh | sh   # Linux

# Pull models
ollama pull nomic-embed-text   # embeddings (274MB)
ollama pull llama3.1           # reasoning (4.7GB, optional — for think_deeply, learn_facts, reflect)
```

### Install

```bash
git clone https://github.com/tankalabharat/cognitive-brain.git
cd cognitive-brain

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Test

```bash
source venv/bin/activate
python tests/test_brain.py
```

### Connect to Claude Code

Add to `~/.claude.json`:

```json
{
  "mcpServers": {
    "cognitive-brain": {
      "type": "stdio",
      "command": "/absolute/path/to/cognitive-brain/venv/bin/python",
      "args": ["/absolute/path/to/cognitive-brain/server.py"],
      "env": {
        "VAULT_PATH": "/path/to/your/obsidian/vault",
        "LANCE_DB_PATH": "/path/to/brain-db",
        "EMBEDDING_MODEL": "nomic-embed-text",
        "REASONING_MODEL": "llama3.1"
      }
    }
  }
}
```

Then start Claude Code — the brain connects automatically.

## MCP Tools Reference

| Tool | Description | Speed |
|------|-------------|-------|
| `remember` | Store a memory with surprise-based importance scoring | ~300ms |
| `recall` | Search memories by semantic similarity (recency x importance x relevance) | ~200ms |
| `learn_facts` | Extract knowledge graph triples from text (LLM) | ~30-60s |
| `query_knowledge` | Multi-hop knowledge graph traversal | ~10ms |
| `find_procedure` | Find known strategies for a situation | ~200ms |
| `learn_procedure` | Store a new procedure with trigger/strategy | ~300ms |
| `think_deeply` | System 2 reasoning with full memory context (LLM) | ~30-60s |
| `reflect` | Trigger consolidation — extract patterns, generate insights (LLM) | ~30-60s |
| `search_vault` | Search indexed Obsidian/Markdown notes | ~200ms |
| `ingest_vault` | Index a vault of Markdown notes | varies |
| `brain_stats` | Memory counts, KG stats, consolidation status | ~10ms |

Tools marked (LLM) require `llama3.1` or another Ollama model for generation. All other tools use only embeddings and are fast.

## Project Structure

```
cognitive-brain/
├── server.py                 # MCP server — entry point
├── config.py                 # Configuration (paths, models, thresholds)
├── requirements.txt          # Python dependencies
├── memory/
│   ├── episodic.py           # Vector store with surprise scoring
│   ├── semantic.py           # Knowledge graph with temporal validity
│   ├── procedural.py         # Skill library with success tracking
│   ├── consolidation.py      # "Sleep" — patterns, reflections, decay
│   └── gc.py                 # Garbage collection — dedup, decay, archive
├── reasoning/
│   ├── metacognition.py      # System 1/2 routing, strategy selection
│   └── react_engine.py       # Deep reasoning with memory context
├── retrieval/
│   └── hybrid_search.py      # Unified search + CRAG validation
├── ingestion/
│   ├── chunker.py            # Markdown heading-based chunking
│   ├── ingest.py             # Vault indexer
│   └── watcher.py            # File watcher for auto re-index
└── tests/
    ├── test_brain.py          # Core tests
    └── test_full_system.py    # Full system tests (all 11 tools)
```

## How It Compares

| Feature | Cognitive Brain | Mem0 ($24M) | Letta ($10M) | Zep ($2.3M) | ChatGPT Memory | Claude Memory |
|---------|:-:|:-:|:-:|:-:|:-:|:-:|
| Triple memory (E+S+P) | **Yes** | No | No | No | No | No |
| Knowledge graph | **Yes** | Paid | No | **Yes** | No | No |
| Temporal validity | **Yes** | No | No | **Yes** | No | No |
| Surprise-based importance | **Yes** | No | No | No | No | No |
| CRAG retrieval validation | **Yes** | No | No | No | No | No |
| Consolidation ("sleep") | **Yes** | No | No | No | No | No |
| MCP server | **Yes** | No | Partial | **Yes** | No | No |
| Local-first | **Yes** | No | No | No | No | No |
| Open source | **MIT** | Partial | Yes | Partial | No | No |

## Research Foundation

This system is built on peer-reviewed research:

| Paper | Contribution to This System |
|-------|---------------------------|
| [Generative Agents](https://arxiv.org/abs/2304.03442) (Stanford, 2023) | Memory stream, recency x importance x relevance scoring, reflection |
| [CoALA](https://arxiv.org/abs/2309.02427) (Princeton, 2023) | Cognitive architecture: episodic + semantic + procedural memory |
| [Titans/MIRAS](https://arxiv.org/abs/2501.00663) (Google, 2025) | Surprise-based importance for memory encoding |
| [CRAG](https://arxiv.org/abs/2401.15884) (ICLR, 2025) | Corrective retrieval — validate before using |
| [GraphRAG](https://arxiv.org/abs/2404.16130) (Microsoft, 2024) | Knowledge graph + community summaries |
| [RAPTOR](https://arxiv.org/abs/2401.18059) (Stanford, 2024) | Hierarchical chunking for multi-scale retrieval |
| [Buffer of Thoughts](https://arxiv.org/abs/2406.04271) (2024) | Reusable thought templates (procedural reasoning) |
| [A-Mem](https://arxiv.org/abs/2502.12110) (NeurIPS, 2025) | Agentic memory self-organization (Zettelkasten) |

## Configuration

All settings are in `config.py` or via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `VAULT_PATH` | `~/obsidian-vault` | Path to your Markdown notes |
| `LANCE_DB_PATH` | `~/cognitive-brain-db` | Where memory data is stored |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama model for embeddings |
| `REASONING_MODEL` | `llama3.1` | Ollama model for reasoning/extraction |
| `MEMORY_DECAY_RATE` | `0.995` | Exponential decay rate per hour |
| `IMPORTANCE_THRESHOLD` | `150` | Trigger consolidation when importance sum exceeds this |

## License

MIT License. See [LICENSE](LICENSE).

## Contributing

Contributions welcome. Please open an issue to discuss before submitting a PR.
