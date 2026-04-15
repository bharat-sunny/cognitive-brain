"""Semantic Memory — knowledge graph of facts, concepts, relationships.

Based on:
- GraphRAG (Microsoft 2024) — community summaries + graph structure
- Mem0 (2024) — graph memory with triple extraction
- ACT-R (Anderson) — spreading activation retrieval
"""
import json
import time
import logging

import networkx as nx
import ollama

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as _config

logger = logging.getLogger(__name__)


class SemanticMemory:
    """Knowledge graph backed by NetworkX with LLM-based triple extraction."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self._load()

    def _load(self):
        """Load graph from disk."""
        if _config.KG_PATH.exists():
            try:
                data = json.loads(_config.KG_PATH.read_text())
                for node in data.get("nodes", []):
                    self.graph.add_node(node["id"], **node.get("attrs", {}))
                for edge in data.get("edges", []):
                    self.graph.add_edge(
                        edge["source"], edge["target"], **edge.get("attrs", {})
                    )
                logger.info(
                    f"Loaded knowledge graph: {self.graph.number_of_nodes()} nodes, "
                    f"{self.graph.number_of_edges()} edges"
                )
            except Exception as e:
                logger.warning(f"Failed to load knowledge graph: {e}")

    def save(self):
        """Persist graph to disk."""
        _config.KG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [
                {"id": n, "attrs": {k: str(v) for k, v in d.items()}}
                for n, d in self.graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": u,
                    "target": v,
                    "attrs": {k: str(val) for k, val in d.items()},
                }
                for u, v, d in self.graph.edges(data=True)
            ],
        }
        _config.KG_PATH.write_text(json.dumps(data, indent=2))

    def extract_triples(self, text: str) -> list[tuple]:
        """Use LLM to extract (subject, predicate, object) triples from text."""
        if not text or len(text.strip()) < 10:
            return []

        prompt = (
            "Extract all factual relationships from this text.\n"
            "Return each as: subject | predicate | object (one per line).\n"
            "Only extract clear, factual relationships. Skip opinions.\n"
            "If there are no clear facts, return NONE.\n\n"
            f"Text:\n{text[:2000]}\n\nTriples:"
        )
        try:
            response = ollama.generate(model=_config.REASONING_MODEL, prompt=prompt)
            raw = response.get("response", "")
        except Exception as e:
            logger.warning(f"Triple extraction failed: {e}")
            return []

        if "NONE" in raw.upper() and len(raw.strip()) < 20:
            return []

        triples = []
        for line in raw.strip().split("\n"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) == 3 and all(len(p) > 0 for p in parts):
                triples.append(tuple(parts))
        return triples

    def _make_edge_id(self, subj_id: str, pred: str, obj_id: str) -> str:
        """Generate a stable edge identifier for supersession tracking."""
        return f"{subj_id}|{pred.lower().strip()}|{obj_id}"

    def add_triples(self, triples: list[tuple], source_id: str = None):
        """Add extracted triples to the knowledge graph.

        Each edge carries temporal validity fields:
        - valid_from: when this fact became known
        - valid_to: when it was superseded (empty = still current)
        - superseded_by: edge_id of the replacement fact (empty = none)
        - confidence: 0.0-1.0 confidence score (default 1.0)

        When a new triple shares the same subject + predicate as an existing
        *current* edge (valid_to == ""), the old edge is marked superseded.
        """
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        for subj, pred, obj in triples:
            subj_id = subj.lower().strip().replace(" ", "_")
            obj_id = obj.lower().strip().replace(" ", "_")

            # Add / update nodes
            for node_id, label in [(subj_id, subj), (obj_id, obj)]:
                if node_id not in self.graph:
                    self.graph.add_node(
                        node_id, label=label, created=now, access_count=0
                    )
                self.graph.nodes[node_id]["last_updated"] = now

            new_edge_id = self._make_edge_id(subj_id, pred, obj_id)

            # Supersede existing edges with same subject + predicate
            for _, existing_target, data in list(
                self.graph.out_edges(subj_id, data=True)
            ):
                if (
                    data.get("predicate", "").lower().strip()
                    == pred.lower().strip()
                    and data.get("valid_to", "") == ""
                    and existing_target != obj_id
                ):
                    # Mark old edge as superseded
                    self.graph.edges[subj_id, existing_target]["valid_to"] = now
                    self.graph.edges[subj_id, existing_target][
                        "superseded_by"
                    ] = new_edge_id
                    logger.info(
                        f"Superseded edge {subj_id}--[{pred}]-->{existing_target} "
                        f"by new target {obj_id}"
                    )

            # Add / update edge with temporal fields
            self.graph.add_edge(
                subj_id,
                obj_id,
                predicate=pred,
                source_id=source_id or "",
                created=now,
                valid_from=now,
                valid_to="",
                superseded_by="",
                confidence=1.0,
                edge_id=new_edge_id,
            )

        if triples:
            self.save()
            logger.info(f"Added {len(triples)} triples to knowledge graph.")

    def query(self, entity: str, depth: int = 2) -> dict:
        """Get entity neighborhood via multi-hop graph traversal."""
        entity_id = entity.lower().strip().replace(" ", "_")

        # Try exact match first, then substring
        if entity_id not in self.graph:
            matches = [
                n for n in self.graph.nodes
                if entity_id in n or entity_id in self.graph.nodes[n].get("label", "").lower()
            ]
            if not matches:
                return {"entity": entity, "found": False, "facts": []}
            entity_id = matches[0]

        facts = []
        visited = set()

        def traverse(node, current_depth):
            if current_depth > depth or node in visited:
                return
            visited.add(node)

            # Outgoing edges
            for _, target, data in self.graph.out_edges(node, data=True):
                src_label = self.graph.nodes[node].get("label", node)
                tgt_label = self.graph.nodes[target].get("label", target)
                facts.append({
                    "subject": src_label,
                    "predicate": data.get("predicate", "related_to"),
                    "object": tgt_label,
                    "depth": current_depth,
                })
                if current_depth < depth:
                    traverse(target, current_depth + 1)

            # Incoming edges
            for source, _, data in self.graph.in_edges(node, data=True):
                src_label = self.graph.nodes[source].get("label", source)
                node_label = self.graph.nodes[node].get("label", node)
                facts.append({
                    "subject": src_label,
                    "predicate": data.get("predicate", "related_to"),
                    "object": node_label,
                    "depth": current_depth,
                })
                if current_depth < depth:
                    traverse(source, current_depth + 1)

        traverse(entity_id, 1)

        # Deduplicate facts
        seen = set()
        unique_facts = []
        for f in facts:
            key = (f["subject"], f["predicate"], f["object"])
            if key not in seen:
                seen.add(key)
                unique_facts.append(f)

        return {"entity": entity, "found": True, "facts": unique_facts}

    def query_at_time(self, entity: str, timestamp: str, depth: int = 2) -> dict:
        """Get entity neighborhood filtered to facts valid at a specific time.

        Only returns edges where valid_from <= timestamp and
        (valid_to == "" or valid_to > timestamp).

        Args:
            entity: The entity name or ID to query.
            timestamp: ISO 8601 timestamp (e.g. '2025-06-15T10:00:00Z').
            depth: Number of hops to traverse (default 2).

        Returns:
            Dict with entity, found flag, and list of temporally-valid facts.
        """
        entity_id = entity.lower().strip().replace(" ", "_")

        # Try exact match first, then substring
        if entity_id not in self.graph:
            matches = [
                n for n in self.graph.nodes
                if entity_id in n
                or entity_id in self.graph.nodes[n].get("label", "").lower()
            ]
            if not matches:
                return {"entity": entity, "found": False, "facts": [], "as_of": timestamp}
            entity_id = matches[0]

        def _edge_valid_at(data: dict, ts: str) -> bool:
            """Check whether an edge is valid at the given timestamp."""
            valid_from = data.get("valid_from", "")
            valid_to = data.get("valid_to", "")
            # Edges without temporal fields are treated as always-valid (legacy)
            if not valid_from:
                return True
            if valid_from > ts:
                return False
            if valid_to and valid_to <= ts:
                return False
            return True

        facts = []
        visited = set()

        def traverse(node, current_depth):
            if current_depth > depth or node in visited:
                return
            visited.add(node)

            # Outgoing edges
            for _, target, data in self.graph.out_edges(node, data=True):
                if not _edge_valid_at(data, timestamp):
                    continue
                src_label = self.graph.nodes[node].get("label", node)
                tgt_label = self.graph.nodes[target].get("label", target)
                facts.append({
                    "subject": src_label,
                    "predicate": data.get("predicate", "related_to"),
                    "object": tgt_label,
                    "depth": current_depth,
                    "valid_from": data.get("valid_from", ""),
                    "valid_to": data.get("valid_to", ""),
                    "confidence": float(data.get("confidence", 1.0)),
                })
                if current_depth < depth:
                    traverse(target, current_depth + 1)

            # Incoming edges
            for source, _, data in self.graph.in_edges(node, data=True):
                if not _edge_valid_at(data, timestamp):
                    continue
                src_label = self.graph.nodes[source].get("label", source)
                node_label = self.graph.nodes[node].get("label", node)
                facts.append({
                    "subject": src_label,
                    "predicate": data.get("predicate", "related_to"),
                    "object": node_label,
                    "depth": current_depth,
                    "valid_from": data.get("valid_from", ""),
                    "valid_to": data.get("valid_to", ""),
                    "confidence": float(data.get("confidence", 1.0)),
                })
                if current_depth < depth:
                    traverse(source, current_depth + 1)

        traverse(entity_id, 1)

        # Deduplicate
        seen = set()
        unique_facts = []
        for f in facts:
            key = (f["subject"], f["predicate"], f["object"])
            if key not in seen:
                seen.add(key)
                unique_facts.append(f)

        return {
            "entity": entity,
            "found": True,
            "facts": unique_facts,
            "as_of": timestamp,
        }

    def search_nodes(self, query: str, limit: int = 10) -> list[dict]:
        """Keyword search across graph nodes."""
        query_lower = query.lower()
        results = []
        for node, data in self.graph.nodes(data=True):
            label = data.get("label", node)
            if query_lower in label.lower() or query_lower in node:
                node_info = self.query(label, depth=1)
                results.append(node_info)
        return results[:limit]

    def get_communities(self) -> list[list[str]]:
        """Detect topic clusters using connected components."""
        if self.graph.number_of_nodes() == 0:
            return []
        undirected = self.graph.to_undirected()
        communities = list(nx.connected_components(undirected))
        return [
            [self.graph.nodes[n].get("label", n) for n in community]
            for community in sorted(communities, key=len, reverse=True)
        ]

    def get_all_entities(self, limit: int = 50) -> list[dict]:
        """List all entities in the knowledge graph."""
        entities = []
        for node, data in self.graph.nodes(data=True):
            out_deg = self.graph.out_degree(node)
            in_deg = self.graph.in_degree(node)
            entities.append({
                "id": node,
                "label": data.get("label", node),
                "connections": out_deg + in_deg,
                "created": data.get("created", ""),
            })
        entities.sort(key=lambda e: e["connections"], reverse=True)
        return entities[:limit]

    def stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "communities": len(self.get_communities()),
        }
