from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Tuple
import networkx as nx


@dataclass(frozen=True)
class KnowledgeTriple:
    subject: str
    relation: str
    obj: str
    source: str = "verified_episode"
    surprise: float = 1.0


class HippoRagMemory:
    """
    Hippocampal Associative Indexing via Knowledge Graph + Personalized PageRank (HippoRAG pattern).

    Stores offloaded entity facts, project invariants, and verified empirical findings outside
    the cortical weights, retrieving multi-hop relational neighborhoods in milliseconds.
    """

    def __init__(self, damping: float = 0.85, top_k: int = 8) -> None:
        self.damping = damping
        self.top_k = top_k
        self.graph = nx.MultiDiGraph()
        self.triples: List[KnowledgeTriple] = []

    @staticmethod
    def _norm(entity: str) -> str:
        return re.sub(r"\s+", " ", entity.strip().lower())

    def ingest_triple(self, triple: KnowledgeTriple) -> None:
        s = self._norm(triple.subject)
        o = self._norm(triple.obj)
        if not s or not o:
            return
        self.graph.add_node(s, label=triple.subject)
        self.graph.add_node(o, label=triple.obj)
        weight = max(0.1, float(triple.surprise))
        # Bidirectional associative links (forward causal + weaker backward cue recall)
        self.graph.add_edge(s, o, relation=triple.relation, weight=weight, source=triple.source)
        self.graph.add_edge(o, s, relation=f"inv:{triple.relation}", weight=weight * 0.6, source=triple.source)
        self.triples.append(triple)

    def retrieve(self, query: str) -> List[Tuple[str, float]]:
        if self.graph.number_of_nodes() == 0:
            return []

        q_norm = self._norm(query)
        q_tokens = set(re.findall(r"[a-z0-9_\.]+", q_norm))

        personalization: Dict[str, float] = {}
        for node in self.graph.nodes:
            node_tokens = set(re.findall(r"[a-z0-9_\.]+", node))
            overlap = len(q_tokens & node_tokens)
            if node in q_norm:
                overlap += 2
            if overlap > 0:
                personalization[node] = float(overlap)

        if not personalization:
            return []

        total = sum(personalization.values())
        personalization = {k: v / total for k, v in personalization.items()}
        scores = nx.pagerank(self.graph, alpha=self.damping, personalization=personalization, weight="weight")
        top_nodes = set(n for n, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: self.top_k])

        # Collect factual statements anchored on the top Personalized PageRank nodes
        results: List[Tuple[str, float]] = []
        for t in self.triples:
            s_n, o_n = self._norm(t.subject), self._norm(t.obj)
            if s_n in top_nodes or o_n in top_nodes:
                fact_score = scores.get(s_n, 0.0) + scores.get(o_n, 0.0)
                fact_str = f"{t.subject} --[{t.relation}]--> {t.obj} (src={t.source})"
                results.append((fact_str, fact_score))

        results.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        deduped = []
        for text, sc in results:
            if text not in seen:
                seen.add(text)
                deduped.append((text, sc))
        return deduped[: self.top_k]
