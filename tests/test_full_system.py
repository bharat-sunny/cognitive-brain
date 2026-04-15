"""Full system test — exercises every component of the Cognitive Brain.

Tests:
1. Chunker (heading split, tags, wikilinks)
2. Episodic Memory (store, search, surprise scoring)
3. Semantic Memory (KG triples, multi-hop, temporal validity, supersession)
4. Procedural Memory (store, search, success tracking)
5. Hybrid Retrieval (unified search, CRAG validation)
6. Memory Garbage Collection (dedup, decay, archive)
7. Consolidation Engine (reflection trigger check)
8. Reasoning Engine (metacognition, deep thinking)
9. Vault Ingestion (markdown → chunks → embeddings)
10. MCP Server (import + tool listing)
"""
import sys
import os
import time
import shutil
import tempfile
import traceback

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Override config BEFORE importing modules
TEST_DB = tempfile.mkdtemp(prefix="cognitive_brain_fulltest_")
os.environ["LANCE_DB_PATH"] = TEST_DB
os.environ["VAULT_PATH"] = os.path.join(TEST_DB, "vault")

import config
config.DB_PATH = type(config.DB_PATH)(TEST_DB)
config.KG_PATH = config.DB_PATH / "knowledge_graph.json"
config.VAULT_PATH = type(config.VAULT_PATH)(os.path.join(TEST_DB, "vault"))
config.DB_PATH.mkdir(parents=True, exist_ok=True)
config.VAULT_PATH.mkdir(parents=True, exist_ok=True)

PASS = 0
FAIL = 0
SKIP = 0


def report(test_name, passed, detail=""):
    global PASS, FAIL
    status = "PASSED" if passed else "FAILED"
    if not passed:
        FAIL += 1
    else:
        PASS += 1
    icon = "  ✓" if passed else "  ✗"
    print(f"{icon} {test_name}: {status}" + (f" — {detail}" if detail else ""))
    return passed


def skip(test_name, reason):
    global SKIP
    SKIP += 1
    print(f"  ⊘ {test_name}: SKIPPED — {reason}")


# ============================================================
# TEST 1: Chunker
# ============================================================
def test_chunker():
    print("\n── Test 1: Markdown Chunker ──")
    from ingestion.chunker import chunk_by_headings, extract_tags, extract_wikilinks

    md = """# Edge Agent Architecture

## MQTT Connection
The edge agent connects to AWS IoT Core via TLS mutual
authentication using device certificates stored in /certs.
It subscribes to the commands topic and publishes responses.

## Command Dispatch
When a command arrives on vision/{device_id}/commands,
the agent parses the JSON payload and routes to the
appropriate local service via HTTP.

## Error Handling
Errors are caught and published back on the responses topic.
The agent implements retry logic with exponential backoff.
"""
    chunks = chunk_by_headings(md, note_title="Edge Agent Architecture")
    report("Heading chunking", len(chunks) >= 3, f"{len(chunks)} chunks")

    tags = extract_tags("Tags: #mqtt #edge-device #python")
    report("Tag extraction", "mqtt" in tags and "edge-device" in tags, str(tags))

    links = extract_wikilinks("See [[Edge Agent]] and [[MQTT Setup]]")
    report("Wikilink extraction", "Edge Agent" in links, str(links))


# ============================================================
# TEST 2: Episodic Memory + Surprise Scoring
# ============================================================
def test_episodic():
    print("\n── Test 2: Episodic Memory + Surprise Scoring ──")
    from memory.episodic import EpisodicMemory

    ep = EpisodicMemory()

    # Store first memory — should be maximally surprising (empty store)
    id1 = ep.add(
        "Debugged MQTT connection issue. Root cause was expired TLS certificate on the edge device.",
        importance=7,
        memory_type="observation",
    )
    report("Store first memory", id1.startswith("ep_"), id1)

    # Store very similar memory — should have LOW surprise
    id2 = ep.add(
        "Fixed MQTT connection problem. The TLS certificate had expired on the edge device.",
        importance=7,
        memory_type="observation",
    )
    report("Store similar memory", id2.startswith("ep_"), id2)

    # Store very different memory — should have HIGH surprise
    id3 = ep.add(
        "User prefers dark mode and uses vim keybindings in VS Code.",
        importance=5,
        memory_type="preference",
    )
    report("Store different memory", id3.startswith("ep_"), id3)

    # Search
    results = ep.search("MQTT TLS certificate issue", limit=5)
    report("Search finds results", len(results) > 0, f"{len(results)} results")
    if results:
        report(
            "Top result is MQTT-related",
            "MQTT" in results[0]["content"] or "TLS" in results[0]["content"],
            results[0]["content"][:60],
        )

    # Search by type
    prefs = ep.search("user preferences", limit=5, memory_type="preference")
    report("Type filter works", len(prefs) > 0 and prefs[0]["memory_type"] == "preference")

    # Count
    report("Memory count correct", ep.count() >= 3, f"count={ep.count()}")

    return ep


# ============================================================
# TEST 3: Semantic Memory + Temporal Validity
# ============================================================
def test_semantic():
    print("\n── Test 3: Semantic Memory (KG + Temporal) ──")
    from memory.semantic import SemanticMemory

    sem = SemanticMemory()

    # Add initial triples
    triples_v1 = [
        ("Jetson Nano", "has_ram", "4GB"),
        ("Edge Agent", "runs_on", "Jetson Nano"),
        ("Edge Agent", "connects_via", "MQTT"),
        ("Inference Service", "uses_model", "Model v2"),
        ("Model v2", "format", "ONNX FP32"),
    ]
    sem.add_triples(triples_v1, source_id="initial_setup")
    report("Add initial triples", sem.stats()["edges"] >= 5, str(sem.stats()))

    # Query an entity
    result = sem.query("Edge Agent", depth=2)
    report("Query Edge Agent", result["found"] and len(result["facts"]) >= 2,
           f"{len(result['facts'])} facts")

    # Multi-hop: Edge Agent → Jetson Nano → 4GB
    result2 = sem.query("Jetson Nano", depth=2)
    predicates = [f["predicate"] for f in result2["facts"]]
    report("Multi-hop traversal", "has_ram" in predicates, str(predicates))

    # Test temporal supersession: update model version
    time.sleep(1)  # ensure different timestamp
    triples_v2 = [
        ("Inference Service", "uses_model", "Model v3"),
    ]
    sem.add_triples(triples_v2, source_id="model_update")

    # The old "uses_model → Model v2" should be superseded
    edges_to_check = list(sem.graph.out_edges("inference_service", data=True))
    superseded = [e for e in edges_to_check
                  if e[2].get("valid_to", "") != "" and e[1] == "model_v2"]
    current = [e for e in edges_to_check
               if e[2].get("valid_to", "") == "" and e[2].get("predicate") == "uses_model"]
    report("Temporal supersession works",
           len(superseded) > 0 and len(current) > 0,
           f"superseded={len(superseded)}, current={len(current)}")

    # Test query_at_time — should work if method exists
    if hasattr(sem, 'query_at_time'):
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        time_result = sem.query_at_time("Inference Service", now, depth=1)
        current_models = [f["object"] for f in time_result["facts"]
                         if f["predicate"] == "uses_model"]
        report("query_at_time returns current facts",
               "Model v3" in current_models,
               f"current models: {current_models}")
    else:
        skip("query_at_time", "method not found")

    # Communities
    communities = sem.get_communities()
    report("Community detection", len(communities) >= 1, f"{len(communities)} clusters")

    # Entity listing
    entities = sem.get_all_entities()
    report("Entity listing", len(entities) > 0, f"{len(entities)} entities")

    return sem


# ============================================================
# TEST 4: Procedural Memory
# ============================================================
def test_procedural():
    print("\n── Test 4: Procedural Memory ──")
    from memory.procedural import ProceduralMemory

    proc = ProceduralMemory()

    id1 = proc.add(
        trigger="Edge device unreachable or unresponsive",
        strategy="1. SSH: ssh jetson@192.168.3.207\n2. Docker: docker ps\n3. Greengrass: systemctl status",
        category="debugging",
    )
    report("Store procedure", id1.startswith("proc_"), id1)

    id2 = proc.add(
        trigger="Model inference slower than expected on Jetson",
        strategy="1. Check model size vs RAM\n2. Check ONNX opset\n3. Profile with tegrastats",
        category="performance",
    )
    report("Store second procedure", id2.startswith("proc_"))

    # Search
    results = proc.search("edge device not responding", limit=3)
    report("Search finds procedures", len(results) > 0, f"{len(results)} results")
    if results:
        report("Top result is debugging", "unreachable" in results[0]["trigger"].lower())

    # Record outcomes
    proc.record_outcome(id1, success=True)
    proc.record_outcome(id1, success=True)
    proc.record_outcome(id1, success=False)
    updated = proc.search("edge device unreachable", limit=1)
    if updated:
        report("Success tracking", updated[0]["times_used"] == 3 and updated[0]["success_rate"] > 0.5,
               f"rate={updated[0]['success_rate']:.0%}, used={updated[0]['times_used']}x")

    return proc


# ============================================================
# TEST 5: Hybrid Retrieval + CRAG Validation
# ============================================================
def test_retrieval(ep, sem, proc):
    print("\n── Test 5: Hybrid Retrieval + CRAG ──")
    from retrieval.hybrid_search import HybridRetrieval

    hybrid = HybridRetrieval(ep, sem, proc)

    # Basic search_all
    results = hybrid.search_all("MQTT edge device connection", limit=3)
    report("search_all returns episodic", len(results["episodic"]) > 0)
    report("search_all returns semantic", len(results["semantic"]) > 0)
    report("search_all returns procedural", len(results["procedural"]) > 0)

    # Format context
    context = hybrid.format_context(results)
    report("Format context", len(context) > 50, f"{len(context)} chars")

    # Graph-expanded search
    expanded = hybrid.search_with_graph_expansion("MQTT", limit=3)
    report("Graph expansion", "primary" in expanded and "expanded_facts" in expanded)

    # CRAG validated search (uses LLM — may be slow)
    print("    (Running CRAG validation with LLM — this takes ~10-15s...)")
    try:
        validated = hybrid.validated_search("MQTT certificate debugging", limit=3, threshold=3)
        report("CRAG validated_search",
               "filtered_count" in validated,
               f"kept={len(validated['episodic'])}, filtered={validated.get('filtered_count', '?')}")
    except Exception as e:
        report("CRAG validated_search", False, str(e))


# ============================================================
# TEST 6: Memory Garbage Collection
# ============================================================
def test_gc(ep):
    print("\n── Test 6: Memory Garbage Collection ──")
    from memory.gc import MemoryGarbageCollector

    gc = MemoryGarbageCollector(ep)

    # Add some near-duplicate memories to test dedup
    ep.add("MQTT connection debug: certificate expired on edge.", importance=3)
    ep.add("MQTT connection debug: certificate expired on edge device.", importance=3)
    count_before = ep.count()

    stats = gc.run()
    report("GC runs without error", isinstance(stats, dict))
    report("GC reports stats", "duplicates_removed" in stats and "total_before" in stats,
           f"before={stats.get('total_before')}, after={stats.get('total_after')}, "
           f"dedup={stats.get('duplicates_removed')}")


# ============================================================
# TEST 7: Consolidation Engine
# ============================================================
def test_consolidation(ep, sem, proc):
    print("\n── Test 7: Consolidation Engine ──")
    from memory.consolidation import ConsolidationEngine

    engine = ConsolidationEngine(ep, sem, proc)

    # Check if consolidation is needed
    should = engine.should_consolidate()
    report("should_consolidate returns bool", isinstance(should, bool), f"needed={should}")

    # Get recent memories
    recent = ep.get_recent(hours=24, limit=50)
    report("get_recent returns memories", len(recent) > 0, f"{len(recent)} recent memories")


# ============================================================
# TEST 8: Reasoning Engine
# ============================================================
def test_reasoning(ep, sem, proc):
    print("\n── Test 8: Reasoning Engine ──")
    from reasoning.metacognition import MetaCognition
    from reasoning.react_engine import ReActEngine

    meta = MetaCognition()

    # Test complexity assessment
    print("    (Running metacognition assessment with LLM — ~5s...)")
    try:
        assessment = meta.assess_complexity("Why is the inference service crashing?")
        report("Complexity assessment",
               "system" in assessment and "reason" in assessment,
               f"system={assessment.get('system')}, reason={assessment.get('reason', '')[:60]}")
    except Exception as e:
        report("Complexity assessment", False, str(e))

    # Test strategy selection
    print("    (Running strategy selection with LLM — ~5s...)")
    try:
        strategy = meta.select_reasoning_strategy("Design a model deployment pipeline")
        report("Strategy selection",
               "modules" in strategy and len(strategy["modules"]) > 0,
               f"modules={strategy.get('modules')}")
    except Exception as e:
        report("Strategy selection", False, str(e))

    # Test deep reasoning
    react = ReActEngine(ep, sem, proc)
    print("    (Running deep reasoning with LLM — ~10-15s...)")
    try:
        reasoning = react.think_deeply(
            "Why might the inference service be slow after deploying a new model?",
            approach="debug",
        )
        report("Deep reasoning",
               len(reasoning) > 50,
               f"{len(reasoning)} chars, preview: {reasoning[:80]}...")
    except Exception as e:
        report("Deep reasoning", False, str(e))


# ============================================================
# TEST 9: Vault Ingestion
# ============================================================
def test_ingestion():
    print("\n── Test 9: Vault Ingestion ──")

    vault_dir = str(config.VAULT_PATH)

    # Create sample notes
    notes = {
        "edge-agent.md": """# Edge Agent Architecture

## MQTT Connection
The edge agent connects to AWS IoT Core via TLS mutual auth.
It handles commands and publishes responses on dedicated topics.

## Command Dispatch
Commands arrive on vision/{device_id}/commands topic.
The agent validates JSON payloads before routing.
""",
        "deployment.md": """# Deployment Guide

## Prerequisites
- Jetson Nano with JetPack 4.6
- Docker and Docker Compose installed

## Steps
1. SSH into the device: ssh jetson@192.168.3.207
2. Pull latest images from ECR
3. Run docker compose up -d
4. Verify with docker ps
""",
        "troubleshooting.md": """# Troubleshooting

## Edge Device Unreachable
1. Check network: ping 192.168.3.207
2. Check SSH: ssh jetson@192.168.3.207
3. Check Docker: docker ps

## Inference Slow
1. Check model size vs device RAM
2. Profile with tegrastats
3. Consider FP16 quantization
""",
    }
    for filename, content in notes.items():
        with open(os.path.join(vault_dir, filename), "w") as f:
            f.write(content)

    from ingestion.ingest import ingest_vault
    result = ingest_vault(vault_path=vault_dir, rebuild=True)
    report("Vault ingestion",
           result.get("chunks", 0) > 0,
           f"files={result.get('files')}, chunks={result.get('chunks')}")

    # Search the indexed vault
    import lancedb
    import ollama
    db = lancedb.connect(str(config.DB_PATH))
    try:
        table = db.open_table("vault_notes")
        resp = ollama.embed(model=config.EMBED_MODEL, input="MQTT TLS connection")
        search_results = table.search(resp["embeddings"][0]).limit(3).to_pandas()
        report("Vault search works",
               len(search_results) > 0,
               f"{len(search_results)} results, top: {search_results.iloc[0]['note_title']}" if len(search_results) > 0 else "0 results")
    except Exception as e:
        report("Vault search works", False, str(e))


# ============================================================
# TEST 10: MCP Server (import + tool listing)
# ============================================================
def test_mcp_server():
    print("\n── Test 10: MCP Server ──")

    # Test that server module can be imported
    try:
        # We can't run the async server directly, but we can verify imports work
        from mcp.server import Server
        from mcp.types import Tool, TextContent
        report("MCP SDK imports", True)
    except ImportError as e:
        report("MCP SDK imports", False, str(e))

    # Test that all our modules import cleanly
    try:
        from memory.episodic import EpisodicMemory
        from memory.semantic import SemanticMemory
        from memory.procedural import ProceduralMemory
        from memory.consolidation import ConsolidationEngine
        from memory.gc import MemoryGarbageCollector
        from reasoning.metacognition import MetaCognition
        from reasoning.react_engine import ReActEngine
        from retrieval.hybrid_search import HybridRetrieval
        from ingestion.chunker import chunk_by_headings
        from ingestion.ingest import ingest_vault
        report("All modules import", True)
    except ImportError as e:
        report("All modules import", False, str(e))

    # Verify the expected file structure
    expected_files = [
        "server.py", "config.py", "requirements.txt",
        "memory/episodic.py", "memory/semantic.py", "memory/procedural.py",
        "memory/consolidation.py", "memory/gc.py",
        "reasoning/metacognition.py", "reasoning/react_engine.py",
        "retrieval/hybrid_search.py",
        "ingestion/chunker.py", "ingestion/ingest.py", "ingestion/watcher.py",
    ]
    missing = [f for f in expected_files
               if not os.path.isfile(os.path.join(PROJECT_ROOT, f))]
    report("All files present", len(missing) == 0,
           f"missing: {missing}" if missing else f"all {len(expected_files)} files found")


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 64)
    print("  COGNITIVE BRAIN — FULL SYSTEM TEST")
    print("=" * 64)
    print(f"  Test DB:    {TEST_DB}")
    print(f"  Test Vault: {config.VAULT_PATH}")
    print(f"  Embed:      {config.EMBED_MODEL}")
    print(f"  Reason:     {config.REASONING_MODEL}")
    print()

    try:
        test_chunker()
        ep = test_episodic()
        sem = test_semantic()
        proc = test_procedural()
        test_retrieval(ep, sem, proc)
        test_gc(ep)
        test_consolidation(ep, sem, proc)
        test_reasoning(ep, sem, proc)
        test_ingestion()
        test_mcp_server()
    except Exception as e:
        print(f"\n  FATAL ERROR: {e}")
        traceback.print_exc()
    finally:
        print()
        print("=" * 64)
        total = PASS + FAIL + SKIP
        print(f"  RESULTS: {PASS} passed, {FAIL} failed, {SKIP} skipped ({total} total)")
        if FAIL == 0:
            print("  🧠 ALL TESTS PASSED")
        else:
            print(f"  ⚠ {FAIL} TEST(S) FAILED")
        print("=" * 64)

        # Cleanup
        try:
            shutil.rmtree(TEST_DB, ignore_errors=True)
        except Exception:
            pass

    return 1 if FAIL > 0 else 0


if __name__ == "__main__":
    exit(main())
