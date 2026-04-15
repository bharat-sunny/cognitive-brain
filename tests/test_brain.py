"""End-to-end test of the Cognitive Brain system."""
import sys
import os
import time
import shutil
import tempfile

# Setup paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Override config BEFORE importing modules
TEST_DB = tempfile.mkdtemp(prefix="cognitive_brain_test_")
os.environ["LANCE_DB_PATH"] = TEST_DB
os.environ["VAULT_PATH"] = os.path.join(TEST_DB, "vault")

# Now import
import config
config.DB_PATH = type(config.DB_PATH)(TEST_DB)
config.KG_PATH = config.DB_PATH / "knowledge_graph.json"
config.VAULT_PATH = type(config.VAULT_PATH)(os.path.join(TEST_DB, "vault"))
config.DB_PATH.mkdir(parents=True, exist_ok=True)
config.VAULT_PATH.mkdir(parents=True, exist_ok=True)


def test_chunker():
    """Test markdown chunking."""
    print("\n=== Test 1: Chunker ===")
    from ingestion.chunker import chunk_by_headings, extract_tags, extract_wikilinks

    markdown = """# Edge Agent Architecture

## MQTT Connection
The edge agent connects to AWS IoT Core via TLS mutual
authentication using device certificates stored in /certs.

## Command Dispatch
When a command arrives on vision/{device_id}/commands,
the agent parses the JSON payload and routes to the
appropriate local service.

## Error Handling
Errors are caught and published back on the responses topic.
The agent implements retry logic with exponential backoff.
"""
    chunks = chunk_by_headings(markdown, note_title="Edge Agent Architecture")
    print(f"  Chunks created: {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"  [{i}] heading='{c['heading_path']}' words={c['word_count']}")
    assert len(chunks) >= 2, "Should create multiple chunks"

    tags = extract_tags("This has #mqtt and #edge-device tags")
    assert "mqtt" in tags
    assert "edge-device" in tags
    print(f"  Tags extracted: {tags}")

    links = extract_wikilinks("Links to [[Edge Agent]] and [[MQTT Setup]]")
    assert "Edge Agent" in links
    print(f"  Wikilinks extracted: {links}")

    print("  PASSED")


def test_episodic_memory():
    """Test episodic memory store and search."""
    print("\n=== Test 2: Episodic Memory ===")
    from memory.episodic import EpisodicMemory

    ep = EpisodicMemory()

    # Store memories
    id1 = ep.add(
        "Debugged MQTT connection. Root cause was expired TLS certificate.",
        importance=8,
        memory_type="observation",
    )
    print(f"  Stored memory 1: {id1}")

    id2 = ep.add(
        "Deployed model v3 to Jetson Nano. Inference latency: 45ms.",
        importance=6,
        memory_type="observation",
    )
    print(f"  Stored memory 2: {id2}")

    id3 = ep.add(
        "User prefers SSH debugging over CloudWatch.",
        importance=7,
        memory_type="preference",
    )
    print(f"  Stored memory 3: {id3}")

    # Search
    results = ep.search("MQTT TLS certificate issue", limit=3)
    print(f"  Search 'MQTT TLS': {len(results)} results")
    for r in results:
        print(f"    score={r['score']} type={r['memory_type']}: {r['content'][:60]}...")
    assert len(results) > 0, "Should find at least one memory"
    assert results[0]["content"].startswith("Debugged"), "MQTT memory should rank first"

    # Search by type
    prefs = ep.search("debugging", limit=5, memory_type="preference")
    print(f"  Search by type 'preference': {len(prefs)} results")

    print(f"  Total memories: {ep.count()}")
    print("  PASSED")
    return ep


def test_semantic_memory():
    """Test knowledge graph operations."""
    print("\n=== Test 3: Semantic Memory (Knowledge Graph) ===")
    from memory.semantic import SemanticMemory

    sem = SemanticMemory()

    # Add triples directly (skip LLM extraction for speed)
    triples = [
        ("Jetson Nano", "has_ram", "4GB"),
        ("Edge Agent", "runs_on", "Jetson Nano"),
        ("Edge Agent", "connects_via", "MQTT"),
        ("MQTT", "uses", "TLS mutual auth"),
        ("Inference Service", "runs_on", "Jetson Nano"),
        ("Inference Service", "uses", "ONNX Runtime"),
        ("Model v3", "format", "ONNX FP32"),
        ("Model v3", "size", "2.1GB"),
    ]
    sem.add_triples(triples, source_id="test")
    print(f"  Added {len(triples)} triples")

    # Query single entity
    result = sem.query("Edge Agent", depth=2)
    print(f"  Query 'Edge Agent': found={result['found']}, facts={len(result['facts'])}")
    for f in result["facts"]:
        print(f"    {f['subject']} ──[{f['predicate']}]──► {f['object']}")
    assert result["found"], "Should find Edge Agent"
    assert len(result["facts"]) >= 2, "Should have multiple facts"

    # Multi-hop: Edge Agent → Jetson Nano → 4GB RAM
    result2 = sem.query("Jetson Nano", depth=2)
    predicates = [f["predicate"] for f in result2["facts"]]
    assert "has_ram" in predicates, "Should find RAM fact"
    print(f"  Multi-hop via Jetson Nano: {len(result2['facts'])} facts")

    # Communities
    communities = sem.get_communities()
    print(f"  Topic clusters: {len(communities)}")

    # Stats
    stats = sem.stats()
    print(f"  Graph stats: {stats}")
    assert stats["nodes"] > 0
    assert stats["edges"] > 0

    print("  PASSED")
    return sem


def test_procedural_memory():
    """Test procedural skill store and search."""
    print("\n=== Test 4: Procedural Memory ===")
    from memory.procedural import ProceduralMemory

    proc = ProceduralMemory()

    # Store procedures
    id1 = proc.add(
        trigger="Edge device unreachable or unresponsive",
        strategy=(
            "1. Check SSH: ssh jetson@192.168.3.207\n"
            "2. Check Docker: docker ps\n"
            "3. Check Greengrass: sudo systemctl status greengrass\n"
            "4. Check disk: df -h"
        ),
        category="debugging",
    )
    print(f"  Stored procedure 1: {id1}")

    id2 = proc.add(
        trigger="Model inference slower than expected",
        strategy=(
            "1. Check model size vs device RAM\n"
            "2. Check ONNX opset version (Jetson optimizes ≤17)\n"
            "3. Profile with tegrastats\n"
            "4. Consider FP16 quantization"
        ),
        category="deployment",
    )
    print(f"  Stored procedure 2: {id2}")

    # Search
    results = proc.search("edge device is not responding", limit=2)
    print(f"  Search 'edge device not responding': {len(results)} results")
    for p in results:
        print(f"    trigger: {p['trigger'][:60]}")
        print(f"    success_rate: {p['success_rate']:.0%}")
    assert len(results) > 0, "Should find at least one procedure"

    # Record outcome
    proc.record_outcome(id1, success=True)
    proc.record_outcome(id1, success=True)
    proc.record_outcome(id1, success=False)

    updated = proc.search("edge device unreachable", limit=1)
    if updated:
        print(f"  After outcomes: success_rate={updated[0]['success_rate']:.0%}, used={updated[0]['times_used']}x")

    print("  PASSED")
    return proc


def test_hybrid_retrieval(ep, sem, proc):
    """Test unified search across all memory types."""
    print("\n=== Test 5: Hybrid Retrieval ===")
    from retrieval.hybrid_search import HybridRetrieval

    hybrid = HybridRetrieval(ep, sem, proc)

    results = hybrid.search_all("MQTT edge device connection", limit=3)
    print(f"  Episodic results: {len(results['episodic'])}")
    print(f"  Semantic facts: {len(results['semantic'])}")
    print(f"  Procedural matches: {len(results['procedural'])}")

    # Format as context
    context = hybrid.format_context(results)
    print(f"  Formatted context length: {len(context)} chars")
    assert len(context) > 50, "Should produce meaningful context"
    print(f"  Context preview:\n{context[:300]}...")

    print("  PASSED")


def test_vault_ingestion():
    """Test vault note ingestion."""
    print("\n=== Test 6: Vault Ingestion ===")

    # Create test vault with sample notes
    vault_dir = str(config.VAULT_PATH)

    note1 = """# Edge Agent Architecture

## MQTT Connection
The edge agent connects to AWS IoT Core via TLS mutual auth.

## Command Dispatch
Commands arrive on vision/{device_id}/commands topic.
"""
    note2 = """# Deployment Guide

## Prerequisites
- Jetson Nano with JetPack 4.6
- Docker and Docker Compose

## Steps
1. SSH into the device
2. Pull latest images
3. Run docker compose up
"""
    with open(os.path.join(vault_dir, "edge-agent.md"), "w") as f:
        f.write(note1)
    with open(os.path.join(vault_dir, "deployment.md"), "w") as f:
        f.write(note2)

    from ingestion.ingest import ingest_vault
    result = ingest_vault(vault_path=vault_dir, rebuild=True)
    print(f"  Files: {result.get('files', 0)}")
    print(f"  Chunks: {result.get('chunks', 0)}")
    assert result.get("chunks", 0) > 0, "Should index some chunks"

    # Search the indexed vault
    import lancedb
    import ollama
    db = lancedb.connect(str(config.DB_PATH))
    table = db.open_table("vault_notes")
    resp = ollama.embed(model=config.EMBED_MODEL, input="MQTT connection")
    search_results = table.search(resp["embeddings"][0]).limit(3).to_pandas()
    print(f"  Vault search results: {len(search_results)}")
    if not search_results.empty:
        print(f"  Top match: {search_results.iloc[0]['note_title']}")

    print("  PASSED")


def main():
    print("=" * 60)
    print("COGNITIVE BRAIN — END-TO-END TEST")
    print("=" * 60)
    print(f"Test DB: {TEST_DB}")
    print(f"Test Vault: {config.VAULT_PATH}")

    try:
        test_chunker()
        ep = test_episodic_memory()
        sem = test_semantic_memory()
        proc = test_procedural_memory()
        test_hybrid_retrieval(ep, sem, proc)
        test_vault_ingestion()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)

    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        # Cleanup
        try:
            shutil.rmtree(TEST_DB, ignore_errors=True)
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    exit(main())
