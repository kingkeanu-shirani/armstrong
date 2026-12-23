from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import tempfile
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
    the cortical weights, retrieving multi-hop relational neighborhoods in milliseconds
    with atomic JSONL persistence across sessions.
    """

    def __init__(self, damping: float = 0.85, top_k: int = 8) -> None:
        self.damping = damping
        self.top_k = top_k
        self.graph = nx.MultiDiGraph()
        self.triples: List[KnowledgeTriple] = []
        self._seen_keys: set[Tuple[str, str, str]] = set()

    @staticmethod
    def _norm(entity: str) -> str:
        return re.sub(r"\s+", " ", entity.strip().lower())

    def ingest_triple(self, triple: KnowledgeTriple) -> bool:
        s = self._norm(triple.subject)
        r = self._norm(triple.relation)
        o = self._norm(triple.obj)
        if not s or not o:
            return False
        dedup_key = (s, r, o)
        if dedup_key in self._seen_keys:
            return False
        self._seen_keys.add(dedup_key)

        self.graph.add_node(s, label=triple.subject)
        self.graph.add_node(o, label=triple.obj)
        weight = max(0.1, float(triple.surprise))
        self.graph.add_edge(s, o, relation=triple.relation, weight=weight, source=triple.source)
        self.graph.add_edge(o, s, relation=f"inv:{triple.relation}", weight=weight * 0.6, source=triple.source)
        self.triples.append(triple)
        return True

    def save_jsonl(self, path: str | Path) -> int:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for t in self.triples:
                    fh.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return len(self.triples)

    def load_jsonl(self, path: str | Path) -> int:
        in_path = Path(path)
        if not in_path.exists():
            return 0
        loaded = 0
        for line in in_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            triple = KnowledgeTriple(
                subject=str(raw["subject"]),
                relation=str(raw["relation"]),
                obj=str(raw["obj"]),
                source=str(raw.get("source", "verified_episode")),
                surprise=float(raw.get("surprise", 1.0)),
            )
            if self.ingest_triple(triple):
                loaded += 1
        return loaded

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
