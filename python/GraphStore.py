"""In-memory graph database for the knowledge ontology.

Storage and query substrate for the self-learning GNN: adjacency indices
(out/in), typed multi-edges, property bags, BFS path search, degree
centrality, versioning and JSON round-trip. Built from a ``KnowledgeBase``
(facts -> typed edges, entities -> labeled nodes) or incrementally via
``add_fact`` / ``upsert_*``.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

ENTITY_LABELS = ("Module", "Function", "Class", "Exception", "Constant", "Name")


def entity_label(entity: str) -> str:
    """Label of an ontology entity: the ``Kind:`` prefix, or ``Literal``."""
    if ":" in entity:
        prefix = entity.split(":", 1)[0]
        if prefix in ENTITY_LABELS:
            return prefix
    return "Literal"


@dataclass
class GNode:
    id: str
    label: str = "Entity"
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GEdge:
    source: str
    target: str
    type: str
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.source, self.target, self.type)


class GraphStore:
    """A small in-memory graph database (nodes, typed multi-edges, indices)."""

    def __init__(self, name: str = "graph"):
        self.name = name
        self.nodes: Dict[str, GNode] = {}
        self.edges: List[GEdge] = []
        self._out: Dict[str, List[int]] = {}
        self._in: Dict[str, List[int]] = {}
        self._edges_by_type: Dict[str, List[int]] = {}
        self.version = 0

    # ------------------------------------------------------------- mutation

    def upsert_node(self, node_id: str, label: Optional[str] = None,
                    **properties: Any) -> GNode:
        node = self.nodes.get(node_id)
        if node is None:
            node = GNode(id=node_id, label=label or entity_label(node_id))
            self.nodes[node_id] = node
            self._out.setdefault(node_id, [])
            self._in.setdefault(node_id, [])
        else:
            if label is not None:
                node.label = label
        node.properties.update(properties)
        return node

    def upsert_edge(self, source: str, target: str, edge_type: str,
                    weight: float = 1.0, **properties: Any) -> GEdge:
        for edge in self.edges:
            if edge.key == (source, target, edge_type):
                edge.weight = max(edge.weight, weight)
                edge.properties.update(properties)
                return edge
        self.upsert_node(source)
        self.upsert_node(target)
        edge = GEdge(source=source, target=target, type=edge_type,
                     weight=float(weight), properties=properties)
        self.edges.append(edge)
        index = len(self.edges) - 1
        self._out[source].append(index)
        self._in[target].append(index)
        self._edges_by_type.setdefault(edge_type, []).append(index)
        self.version += 1
        return edge

    def add_fact(self, fact: Dict[str, Any]) -> GEdge:
        """Admit one knowledge fact: register endpoints, add a typed edge."""
        return self.upsert_edge(
            str(fact["subject"]), str(fact["object"]), str(fact["predicate"]),
            weight=float(fact.get("confidence", 1.0)),
            source=str(fact.get("source") or ""),
            phase=str(fact.get("phase") or ""),
            fact_id=str(fact.get("id") or ""),
        )

    def remove_edge(self, source: str, target: str, edge_type: str) -> bool:
        for index, edge in enumerate(self.edges):
            if edge.key == (source, target, edge_type):
                self.edges.pop(index)
                for bucket in (self._out, self._in, self._edges_by_type):
                    for key, indices in list(bucket.items()):
                        if index in indices:
                            indices.remove(index)
                self.version += 1
                return True
        return False

    # --------------------------------------------------------------- queries

    def get_node(self, node_id: str) -> Optional[GNode]:
        return self.nodes.get(node_id)

    def get_nodes(self, label: Optional[str] = None) -> List[GNode]:
        if label is None:
            return [self.nodes[node_id] for node_id in sorted(self.nodes)]
        return [self.nodes[node_id] for node_id in sorted(self.nodes)
                if self.nodes[node_id].label == label]

    def get_edges(self, types: Optional[Iterable[str]] = None,
                  source: Optional[str] = None,
                  target: Optional[str] = None) -> List[GEdge]:
        wanted = set(types) if types is not None else None
        result: List[GEdge] = []
        for edge in self.edges:
            if wanted is not None and edge.type not in wanted:
                continue
            if source is not None and edge.source != source:
                continue
            if target is not None and edge.target != target:
                continue
            result.append(edge)
        return result

    def neighbors(self, node_id: str, types: Optional[Iterable[str]] = None,
                  direction: str = "out") -> List[str]:
        if direction not in ("out", "in", "both"):
            raise ValueError(f"bad direction '{direction}'")
        wanted = set(types) if types is not None else None
        found: Set[str] = set()
        buckets = (self._out, self._in) if direction == "both" \
            else (self._out, self._in)[0:1] if direction == "out" else (self._in,)
        for bucket in buckets:
            for index in bucket.get(node_id, ()):
                edge = self.edges[index]
                if wanted is not None and edge.type not in wanted:
                    continue
                found.add(edge.target if direction != "in" else edge.source)
        return sorted(found)

    def has_edge(self, source: str, target: str,
                 edge_type: Optional[str] = None) -> bool:
        for edge in self._out.get(source, ()):
            g = self.edges[edge]
            if g.target == target and (edge_type is None or g.type == edge_type):
                return True
        return False

    def out_degree(self, node_id: str) -> int:
        return len(self._out.get(node_id, ()))

    def in_degree(self, node_id: str) -> int:
        return len(self._in.get(node_id, ()))

    def degree(self, node_id: str) -> int:
        return self.out_degree(node_id) + self.in_degree(node_id)

    def path_between(self, source: str, target: str,
                     max_hops: int = 8) -> Optional[List[str]]:
        if source not in self.nodes or target not in self.nodes:
            return None
        if source == target:
            return [source]
        parent: Dict[str, str] = {}
        queue = deque([(source, 0)])
        while queue:
            node_id, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for index in self._out.get(node_id, ()):
                nxt = self.edges[index].target
                if nxt not in self._out:
                    continue
                if nxt in parent:
                    continue
                parent[nxt] = node_id
                if nxt == target:
                    path = [target]
                    while path[-1] != source:
                        path.append(parent[path[-1]])
                    return list(reversed(path))
                queue.append((nxt, depth + 1))
        return None

    # ------------------------------------------------------------ properties

    def labels(self) -> List[str]:
        return sorted({node.label for node in self.nodes.values()})

    def edge_types(self) -> List[str]:
        return sorted(self._edges_by_type)

    def stats(self) -> Dict[str, Any]:
        n = len(self.nodes)
        m = len(self.edges)
        return {
            "name": self.name,
            "nodes": n,
            "edges": m,
            "labels": self.labels(),
            "edge_types": self.edge_types(),
            "edges_by_type": {t: len(self._edges_by_type.get(t, ()))
                              for t in self.edge_types()},
            "avg_degree": round(2.0 * m / n, 4) if n else 0.0,
            "version": self.version,
        }

    # -------------------------------------------------------------- features

    def node_order(self) -> List[str]:
        return sorted(self.nodes)

    def feature_matrix(self) -> Tuple[List[str], List[str], List[List[float]]]:
        """Node features: label one-hot + normalized degrees + confidence.

        Returns (node_ids, label_list, features) where features[i] aligns
        with node_ids[i] and label one-hots use ``label_list`` ordering.
        """
        label_list = self.labels()
        label_index = {label: i for i, label in enumerate(label_list)}
        features: List[List[float]] = []
        node_ids = self.node_order()
        for node_id in node_ids:
            node = self.nodes[node_id]
            vector = [0.0] * len(label_list)
            vector[label_index[node.label]] = 1.0
            out_deg = self.out_degree(node_id)
            in_deg = self.in_degree(node_id)
            total = out_deg + in_deg
            vector.append(out_deg / total if total else 0.0)
            vector.append(in_deg / total if total else 0.0)
            in_conf = [self.edges[i].weight for i in self._in.get(node_id, ())]
            vector.append(sum(in_conf) / len(in_conf) if in_conf else 0.0)
            features.append(vector)
        return node_ids, label_list, features

    def adjacency(self) -> List[List[Tuple[int, int]]]:
        """Symmetric (with self-loops) adjacency as (row, [(col, weight), ...])."""
        order = self.node_order()
        index_of = {node_id: i for i, node_id in enumerate(order)}
        rows: List[List[Tuple[int, int]]] = [
            [(i, 1)] for i in range(len(order))
        ]
        for edge in self.edges:
            i, j = index_of[edge.source], index_of[edge.target]
            if i != j:
                rows[i].append((j, 1))
                rows[j].append((i, 1))
        return rows

    # ----------------------------------------------------------- serialization

    def dump(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "nodes": [
                {"id": node.id, "label": node.label,
                 "properties": dict(node.properties)}
                for node in (self.nodes[node_id] for node_id in sorted(self.nodes))
            ],
            "edges": [
                {"source": edge.source, "target": edge.target,
                 "type": edge.type, "weight": edge.weight,
                 "properties": dict(edge.properties)}
                for edge in self.edges
            ],
            "stats": self.stats(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GraphStore":
        store = cls(data.get("name", "graph"))
        for node in data.get("nodes", []):
            store.upsert_node(node["id"], label=node.get("label"),
                              **dict(node.get("properties") or {}))
        for edge in data.get("edges", []):
            store.upsert_edge(edge["source"], edge["target"], edge["type"],
                              weight=edge.get("weight", 1.0),
                              **dict(edge.get("properties") or {}))
        store.version = data.get("version", store.version)
        return store

    # ------------------------------------------------------------ construction

    @classmethod
    def from_knowledge_base(cls, kb, name: Optional[str] = None) -> "GraphStore":
        """Build the store from a KnowledgeBase (entities -> nodes, facts -> edges)."""
        store = cls(name or getattr(kb, "name", "knowledge-base"))
        for entity in sorted(getattr(kb, "entities", set())):
            store.upsert_node(entity)
        for fact in getattr(kb, "facts", []):
            store.add_fact(fact)
        return store
