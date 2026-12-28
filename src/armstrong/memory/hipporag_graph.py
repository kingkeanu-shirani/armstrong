from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import networkx as nx


DEFAULT_FUNCTIONAL_RELATIONS = frozenset({
    "capital_of",
    "is_capital_of",
    "has_capital",
    "ceo_of",
    "has_ceo",
    "president_of",
    "leader_of",
    "current_leader",
    "current_status",
    "current_version",
    "version",
    "born_in",
    "located_in",
    "headquartered_in",
    "has_value",
    "equals",
    "assigned_to",
    "owner_of",
    "status",
    "population",
})


@dataclass(frozen=True)
class KnowledgeTriple:
    subject: str
    relation: str
    obj: str
    source: str = "verified_episode"
    surprise: float = 1.0
    passage: Optional[str] = None
    passage_id: Optional[str] = None


@dataclass
class HippoConsolidationReport:
    contradictions_pruned: int
    shortcuts_added: int
    pruned_triples: List[KnowledgeTriple]
    shortcut_edges: List[Tuple[str, str, str]]
    remaining_triples: int


class PersonalizedPageRankTripleStore:
    """
    NetworkX Personalized PageRank Triple & Passage Store (Issue 7.7 honest rename).

    Stores structured ``(subject, relation, object)`` triples and passage nodes in a local
    ``networkx.MultiDiGraph`` and ranks candidates with char-trigram/optional-embedding
    seeding + Personalized PageRank (lightweight lexical/dense PPR triple store).
    ``HippoRagMemory`` is retained strictly as a backward-compatible alias.
    """

    def __init__(
        self,
        damping: float = 0.85,
        top_k: int = 8,
        passage_node_weight: float = 0.5,
        dense_weight: float = 0.6,
        embed_fn: Optional[Callable[[str], Sequence[float]]] = None,
    ) -> None:
        self.damping = damping
        self.top_k = top_k
        self.passage_node_weight = passage_node_weight
        self.dense_weight = dense_weight
        self.embed_fn = embed_fn
        self.graph = nx.MultiDiGraph()
        self.triples: List[KnowledgeTriple] = []
        self.passages: Dict[str, str] = {}
        self._seen_keys: set[Tuple[str, str, str]] = set()
        self._triple_index: Dict[Tuple[str, str, str], int] = {}
        self._triple_seq: Dict[Tuple[str, str, str], int] = {}
        self._next_seq: int = 0
        self._seen_passage_links: set[Tuple[str, str]] = set()
        self._embedding_cache: Dict[str, Tuple[float, ...]] = {}
        self._shortcut_keys: set[Tuple[str, str]] = set()
        self._recent_queries: List[str] = []

    @staticmethod
    def _norm(entity: str) -> str:
        return re.sub(r"\s+", " ", entity.strip().lower())

    @classmethod
    def _tokenize(cls, text: str) -> List[str]:
        return re.findall(r"[a-z0-9_\.]+", cls._norm(text))

    @classmethod
    def _char_trigrams(cls, text: str) -> Counter[str]:
        norm = cls._norm(text)
        if not norm:
            return Counter()
        padded = f" {norm} "
        if len(padded) < 3:
            return Counter([padded])
        return Counter(padded[i : i + 3] for i in range(len(padded) - 2))

    @staticmethod
    def _cosine_counters(a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(val * b[k] for k, val in a.items() if k in b)
        if dot <= 0:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _cosine_dense(a: Sequence[float], b: Sequence[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return max(0.0, dot / (norm_a * norm_b))

    def _get_embedding(self, text: str) -> Tuple[float, ...]:
        assert self.embed_fn is not None
        cached = self._embedding_cache.get(text)
        if cached is None:
            cached = tuple(float(v) for v in self.embed_fn(text))
            self._embedding_cache[text] = cached
        return cached

    def _canonical_passage_id(
        self, passage: Optional[str], passage_id: Optional[str]
    ) -> Optional[str]:
        if passage_id is not None and passage_id.strip():
            pid = self._norm(passage_id)
            return pid if pid.startswith("passage:") else f"passage:{pid}"
        if passage is not None and passage.strip():
            digest = hashlib.sha256(self._norm(passage).encode("utf-8")).hexdigest()[:12]
            return f"passage:{digest}"
        return None

    def _ensure_passage_node(
        self,
        passage_text: str,
        passage_id: Optional[str] = None,
        source: str = "verified_episode",
    ) -> Tuple[str, bool]:
        cleaned = passage_text.strip()
        if not cleaned:
            raise ValueError("Passage text must be non-empty.")
        pid = self._canonical_passage_id(cleaned, passage_id)
        assert pid is not None
        is_new = pid not in self.passages
        if is_new or not self.passages[pid]:
            self.passages[pid] = cleaned
        self.graph.add_node(
            pid,
            node_type="passage",
            label=pid,
            passage_id=pid,
            text=self.passages[pid],
            source=source,
        )
        return pid, is_new

    def _link_passage_to_phrase(
        self,
        passage_node: str,
        phrase_node: str,
        weight: float,
        source: str,
    ) -> None:
        link_key = (passage_node, phrase_node)
        if link_key in self._seen_passage_links:
            return
        self._seen_passage_links.add(link_key)
        link_weight = max(0.1, float(weight)) * 0.8
        self.graph.add_edge(
            passage_node,
            phrase_node,
            relation="contains",
            edge_type="contains",
            weight=link_weight,
            source=source,
        )
        self.graph.add_edge(
            phrase_node,
            passage_node,
            relation="inv:contains",
            edge_type="contains_inv",
            weight=link_weight,
            source=source,
        )

    def get_passage(self, passage_id: str) -> Optional[str]:
        pid = self._canonical_passage_id(None, passage_id)
        if pid is None:
            return None
        return self.passages.get(pid)

    def ingest_triple(
        self,
        triple: KnowledgeTriple,
        passage: Optional[str] = None,
        passage_id: Optional[str] = None,
    ) -> bool:
        s = self._norm(triple.subject)
        r = self._norm(triple.relation)
        o = self._norm(triple.obj)
        if not s or not o:
            return False

        eff_passage_raw = passage if passage is not None else triple.passage
        eff_passage = eff_passage_raw.strip() if isinstance(eff_passage_raw, str) and eff_passage_raw.strip() else None
        eff_pid_raw = passage_id if passage_id is not None else triple.passage_id
        canon_pid = self._canonical_passage_id(eff_passage, eff_pid_raw)
        if eff_passage is None and canon_pid is not None and canon_pid in self.passages:
            eff_passage = self.passages[canon_pid]

        weight = max(0.1, float(triple.surprise))
        dedup_key = (s, r, o)
        if dedup_key in self._seen_keys:
            if eff_passage is not None:
                pid, _ = self._ensure_passage_node(eff_passage, passage_id=canon_pid, source=triple.source)
                self._link_passage_to_phrase(pid, s, weight, triple.source)
                self._link_passage_to_phrase(pid, o, weight, triple.source)
                idx = self._triple_index[dedup_key]
                existing = self.triples[idx]
                if existing.passage is None:
                    self.triples[idx] = KnowledgeTriple(
                        subject=existing.subject,
                        relation=existing.relation,
                        obj=existing.obj,
                        source=existing.source,
                        surprise=existing.surprise,
                        passage=self.passages[pid],
                        passage_id=pid,
                    )
            return False

        self._seen_keys.add(dedup_key)
        self.graph.add_node(s, node_type="phrase", label=triple.subject)
        self.graph.add_node(o, node_type="phrase", label=triple.obj)
        self.graph.add_edge(
            s, o, relation=triple.relation, edge_type="triple", weight=weight, source=triple.source
        )
        self.graph.add_edge(
            o, s, relation=f"inv:{triple.relation}", edge_type="triple_inv", weight=weight * 0.6, source=triple.source
        )

        stored_passage: Optional[str] = None
        stored_pid: Optional[str] = canon_pid
        if eff_passage is not None:
            pid, _ = self._ensure_passage_node(eff_passage, passage_id=canon_pid, source=triple.source)
            self._link_passage_to_phrase(pid, s, weight, triple.source)
            self._link_passage_to_phrase(pid, o, weight, triple.source)
            stored_passage = self.passages[pid]
            stored_pid = pid

        stored_triple = KnowledgeTriple(
            subject=triple.subject,
            relation=triple.relation,
            obj=triple.obj,
            source=triple.source,
            surprise=triple.surprise,
            passage=stored_passage,
            passage_id=stored_pid,
        )
        self._triple_index[dedup_key] = len(self.triples)
        self._triple_seq[dedup_key] = self._next_seq
        self._next_seq += 1
        self.triples.append(stored_triple)
        return True

    def ingest_passage(
        self,
        passage: str,
        triples: Optional[Sequence[KnowledgeTriple]] = None,
        passage_id: Optional[str] = None,
        source: str = "verified_episode",
    ) -> Tuple[str, int]:
        """
        Ingests a context passage node and links all extracted triples to it via `contains` edges.
        Returns `(canonical_passage_id, num_new_triples_added)`.
        """
        pid, _ = self._ensure_passage_node(passage, passage_id=passage_id, source=source)
        added = 0
        for triple in triples or ():
            if self.ingest_triple(triple, passage=self.passages[pid], passage_id=pid):
                added += 1
        return pid, added

    def save_jsonl(self, path: str | Path) -> int:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        written = 0
        saved_passage_ids: set[str] = set()
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                for t in self.triples:
                    rec = asdict(t)
                    if rec.get("passage") is None:
                        rec.pop("passage", None)
                    if rec.get("passage_id") is None:
                        rec.pop("passage_id", None)
                    else:
                        saved_passage_ids.add(str(rec["passage_id"]))
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1

                for pid, text in self.passages.items():
                    if pid in saved_passage_ids:
                        continue
                    node_data = self.graph.nodes.get(pid, {})
                    linked_phrases = sorted(
                        phrase for p_node, phrase in self._seen_passage_links if p_node == pid
                    )
                    p_rec: Dict[str, object] = {
                        "record_type": "passage",
                        "passage_id": pid,
                        "passage": text,
                        "source": str(node_data.get("source", "verified_episode")),
                    }
                    if linked_phrases:
                        p_rec["phrases"] = linked_phrases
                    fh.write(json.dumps(p_rec, ensure_ascii=False) + "\n")
                    written += 1

                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return written

    def load_jsonl(self, path: str | Path) -> int:
        in_path = Path(path)
        if not in_path.exists():
            return 0
        loaded = 0
        with in_path.open("r", encoding="utf-8", newline="\n") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                raw = json.loads(line)
                if raw.get("record_type") == "passage":
                    passage_text = str(raw.get("passage", "")).strip()
                    if passage_text:
                        src = str(raw.get("source", "verified_episode"))
                        pid, is_new = self._ensure_passage_node(
                            passage_text,
                            passage_id=raw.get("passage_id"),
                            source=src,
                        )
                        for phrase in raw.get("phrases", []) or []:
                            p_norm = self._norm(str(phrase))
                            if p_norm:
                                if not self.graph.has_node(p_norm):
                                    self.graph.add_node(p_norm, node_type="phrase", label=str(phrase))
                                self._link_passage_to_phrase(pid, p_norm, 1.0, src)
                        if is_new:
                            loaded += 1
                    continue

                triple = KnowledgeTriple(
                    subject=str(raw["subject"]),
                    relation=str(raw["relation"]),
                    obj=str(raw["obj"]),
                    source=str(raw.get("source", "verified_episode")),
                    surprise=float(raw.get("surprise", 1.0)),
                    passage=raw.get("passage"),
                    passage_id=raw.get("passage_id"),
                )
                if self.ingest_triple(triple):
                    loaded += 1
        return loaded

    def _compute_ppr_scores(self, query: str) -> Dict[str, float]:
        if self.graph.number_of_nodes() == 0:
            return {}

        q_norm = self._norm(query)
        if not q_norm:
            return {}
        q_tokens = set(self._tokenize(q_norm))

        node_texts: Dict[str, str] = {}
        node_token_sets: Dict[str, set[str]] = {}
        doc_freq: Counter[str] = Counter()

        for node, data in self.graph.nodes(data=True):
            node_type = data.get("node_type", "phrase")
            text = self._norm(str(data.get("text", ""))) if node_type == "passage" else str(node)
            toks = set(self._tokenize(text))
            node_texts[node] = text
            node_token_sets[node] = toks
            for tok in toks:
                doc_freq[tok] += 1

        total_nodes = max(len(node_texts), 1)
        q_vec = self._get_embedding(q_norm) if self.embed_fn is not None else None
        q_trigrams = self._char_trigrams(q_norm) if self.embed_fn is None else Counter()

        personalization: Dict[str, float] = {}
        for node, data in self.graph.nodes(data=True):
            node_type = data.get("node_type", "phrase")
            node_text = node_texts[node]
            node_tokens = node_token_sets[node]

            shared = q_tokens & node_tokens
            sparse_score = sum(
                math.log((total_nodes + 1.0) / (doc_freq[tok] + 1.0)) + 1.0
                for tok in shared
            )
            if node_type == "phrase" and len(node_text) >= 2 and node_text in q_norm:
                sparse_score += 2.0 * (1.0 + math.log(max(len(node_tokens), 1) + 1.0))
            elif node_type == "passage" and len(q_norm) >= 3 and q_norm in node_text:
                sparse_score += 2.0

            if self.embed_fn is not None and q_vec is not None:
                cos = self._cosine_dense(q_vec, self._get_embedding(node_text))
                dense_score = cos if cos > 0.15 else 0.0
            else:
                cos = self._cosine_counters(q_trigrams, self._char_trigrams(node_text))
                dense_score = cos if cos >= 0.25 else 0.0

            if sparse_score > 0.0 or dense_score > 0.0:
                seed = sparse_score + (self.dense_weight * dense_score * 3.0)
                if node_type == "passage":
                    seed *= self.passage_node_weight
                if seed > 0.0:
                    personalization[node] = seed

        if not personalization:
            return {}

        total = sum(personalization.values())
        personalization = {k: v / total for k, v in personalization.items()}
        return nx.pagerank(self.graph, alpha=self.damping, personalization=personalization, weight="weight")

    def retrieve_passages(self, query: str) -> List[Tuple[str, str, float]]:
        """Returns `(passage_id, passage_text, ppr_score)` ranked by Personalized PageRank score."""
        scores = self._compute_ppr_scores(query)
        if not scores:
            return []
        ranked: List[Tuple[str, str, float]] = []
        for pid, text in self.passages.items():
            sc = scores.get(pid, 0.0)
            if sc > 0.0:
                ranked.append((pid, text, sc))
        ranked.sort(key=lambda item: item[2], reverse=True)
        return ranked[: self.top_k]

    def retrieve(self, query: str, include_passages: bool = True) -> List[Tuple[str, float]]:
        if query and query.strip():
            self._recent_queries.append(query.strip())
            if len(self._recent_queries) > 64:
                self._recent_queries = self._recent_queries[-64:]
        scores = self._compute_ppr_scores(query)
        if not scores:
            return []

        top_nodes = {
            n for n, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: self.top_k]
        }

        results: List[Tuple[str, float]] = []
        surfaced_passages: set[str] = set()
        for t in self.triples:
            s_n, o_n = self._norm(t.subject), self._norm(t.obj)
            p_node = t.passage_id if (t.passage_id and t.passage_id in scores) else None
            if s_n in top_nodes or o_n in top_nodes or (p_node is not None and p_node in top_nodes):
                fact_score = scores.get(s_n, 0.0) + scores.get(o_n, 0.0)
                if p_node is not None:
                    fact_score += scores.get(p_node, 0.0)
                if include_passages and t.passage:
                    fact_str = f"{t.subject} --[{t.relation}]--> {t.obj} (src={t.source} | passage={t.passage})"
                    if p_node is not None:
                        surfaced_passages.add(p_node)
                else:
                    fact_str = f"{t.subject} --[{t.relation}]--> {t.obj} (src={t.source})"
                results.append((fact_str, fact_score))

        if include_passages:
            for node in top_nodes:
                if (
                    node in self.passages
                    and node not in surfaced_passages
                    and self.graph.nodes[node].get("node_type") == "passage"
                ):
                    results.append((f"[{node}] {self.passages[node]}", scores[node]))

        results.sort(key=lambda x: x[1], reverse=True)
        seen: set[str] = set()
        deduped: List[Tuple[str, float]] = []
        for text, sc in results:
            if text not in seen:
                seen.add(text)
                deduped.append((text, sc))
        return deduped[: self.top_k]

    def query(self, query: str, include_passages: bool = True) -> List[Tuple[str, float]]:
        """Alias for `retrieve(...)` providing dense-sparse Personalized PageRank query access."""
        return self.retrieve(query, include_passages=include_passages)

    def _remove_triple_edges(self, s_norm: str, r_raw: str, o_norm: str) -> None:
        r_norm = self._norm(r_raw)
        if self.graph.has_edge(s_norm, o_norm):
            keys_to_del = [
                k
                for k, data in self.graph.get_edge_data(s_norm, o_norm).items()
                if data.get("edge_type") == "triple" and self._norm(str(data.get("relation", ""))) == r_norm
            ]
            for k in keys_to_del:
                self.graph.remove_edge(s_norm, o_norm, key=k)
        inv_r_norm = f"inv:{r_norm}"
        if self.graph.has_edge(o_norm, s_norm):
            keys_to_del = [
                k
                for k, data in self.graph.get_edge_data(o_norm, s_norm).items()
                if data.get("edge_type") == "triple_inv" and self._norm(str(data.get("relation", ""))) == inv_r_norm
            ]
            for k in keys_to_del:
                self.graph.remove_edge(o_norm, s_norm, key=k)

    def _is_functional_relation(
        self,
        rel_norm: str,
        functional_set: Optional[set[str]],
    ) -> bool:
        if functional_set is not None:
            return rel_norm in functional_set
        return (
            rel_norm in DEFAULT_FUNCTIONAL_RELATIONS
            or rel_norm.startswith("current_")
            or rel_norm.startswith("latest_")
            or rel_norm.startswith("has_single_")
        )

    def consolidate_and_prune_contradictions(
        self,
        *,
        functional_relations: Optional[Iterable[str]] = None,
        verified_queries: Optional[Sequence[str]] = None,
        min_ppr_co_score: float = 0.05,
        max_shortcuts: int = 32,
        shortcut_weight_scale: float = 0.75,
        prefer_higher_surprise_then_recency: bool = True,
    ) -> HippoConsolidationReport:
        """
        Offline Sleep consolidation over PersonalizedPageRankTripleStore:
          1. Prunes older / lower-surprise contradicting triples sharing `(subject, functional_relation)`
             so factual updates stay purely in the hippocampal graph without polluting cortical FFN weights.
          2. Merges high-PPR 2-hop verified co-retrieval paths (`u -> v -> w`) into direct shortcut edges
             (`u -> w`) to accelerate multi-hop associative recall on subsequent sessions.
        """
        func_set: Optional[set[str]] = (
            {self._norm(r) for r in functional_relations if str(r).strip()}
            if functional_relations is not None
            else None
        )

        # Phase 1: Prune contradicting triples sharing (subject, functional_relation)
        groups: Dict[Tuple[str, str], List[int]] = {}
        for idx, triple in enumerate(self.triples):
            s_n = self._norm(triple.subject)
            r_n = self._norm(triple.relation)
            if self._is_functional_relation(r_n, func_set):
                groups.setdefault((s_n, r_n), []).append(idx)

        drop_indices: set[int] = set()
        pruned_triples: List[KnowledgeTriple] = []
        for (_s_n, _r_n), indices in groups.items():
            if len(indices) <= 1:
                continue

            def _rank_key(i: int) -> Tuple[float, float]:
                t = self.triples[i]
                key = (self._norm(t.subject), self._norm(t.relation), self._norm(t.obj))
                seq = float(self._triple_seq.get(key, i))
                surp = float(t.surprise)
                if prefer_higher_surprise_then_recency:
                    return (surp, seq)
                return (seq, surp)

            winner_idx = max(indices, key=_rank_key)
            for idx in indices:
                if idx != winner_idx:
                    drop_indices.add(idx)

        if drop_indices:
            surviving: List[KnowledgeTriple] = []
            for idx, triple in enumerate(self.triples):
                key = (self._norm(triple.subject), self._norm(triple.relation), self._norm(triple.obj))
                if idx in drop_indices:
                    pruned_triples.append(triple)
                    self._seen_keys.discard(key)
                    self._triple_seq.pop(key, None)
                    self._remove_triple_edges(key[0], triple.relation, key[2])
                else:
                    surviving.append(triple)
            self.triples = surviving
            self._triple_index = {
                (self._norm(t.subject), self._norm(t.relation), self._norm(t.obj)): i
                for i, t in enumerate(self.triples)
            }

        # Phase 2: Merge high-PPR 2-hop verified co-retrieval shortcut edges
        queries_to_scan: List[str] = []
        if verified_queries is not None:
            queries_to_scan.extend(str(q).strip() for q in verified_queries if str(q).strip())
        elif self._recent_queries:
            queries_to_scan.extend(self._recent_queries)
        else:
            # Synthesize seed queries from active phrase subjects with outgoing triple edges
            seen_seeds: set[str] = set()
            for t in self.triples:
                s_n = self._norm(t.subject)
                if s_n not in seen_seeds:
                    seen_seeds.add(s_n)
                    queries_to_scan.append(t.subject)
                if len(queries_to_scan) >= 16:
                    break

        shortcut_candidates: Dict[Tuple[str, str], Tuple[float, str, float]] = {}
        for q in queries_to_scan:
            scores = self._compute_ppr_scores(q)
            if not scores:
                continue
            high_phrases = [
                n
                for n, sc in scores.items()
                if sc >= min_ppr_co_score and self.graph.nodes.get(n, {}).get("node_type", "phrase") == "phrase"
            ]
            high_set = set(high_phrases)
            for u in high_phrases:
                for _, v, e1 in self.graph.out_edges(u, data=True):
                    if e1.get("edge_type") != "triple" or v not in high_set:
                        continue
                    r1 = str(e1.get("relation", "rel"))
                    w1 = float(e1.get("weight", 1.0))
                    for _, w, e2 in self.graph.out_edges(v, data=True):
                        if e2.get("edge_type") != "triple" or w == u or w not in high_set:
                            continue
                        if (u, w) in self._shortcut_keys:
                            continue
                        # Skip if a direct triple or shortcut edge u -> w already exists
                        if self.graph.has_edge(u, w):
                            has_direct = any(
                                d.get("edge_type") in ("triple", "shortcut")
                                for d in self.graph.get_edge_data(u, w).values()
                            )
                            if has_direct:
                                continue
                        r2 = str(e2.get("relation", "rel"))
                        w2 = float(e2.get("weight", 1.0))
                        co_score = scores[u] + scores[v] + scores[w]
                        rel_label = f"shortcut:{r1}->{r2}"
                        edge_w = max(0.1, min(w1, w2) * float(shortcut_weight_scale))
                        prev = shortcut_candidates.get((u, w))
                        if prev is None or co_score > prev[0]:
                            shortcut_candidates[(u, w)] = (co_score, rel_label, edge_w)

        ranked_shortcuts = sorted(
            shortcut_candidates.items(), key=lambda kv: kv[1][0], reverse=True
        )[: max(0, int(max_shortcuts))]

        shortcut_edges: List[Tuple[str, str, str]] = []
        for (u, w), (_co_score, rel_label, edge_w) in ranked_shortcuts:
            self.graph.add_edge(
                u,
                w,
                relation=rel_label,
                edge_type="shortcut",
                weight=edge_w,
                source="sleep_ppr_shortcut",
            )
            self.graph.add_edge(
                w,
                u,
                relation=f"inv:{rel_label}",
                edge_type="shortcut_inv",
                weight=edge_w * 0.6,
                source="sleep_ppr_shortcut",
            )
            self._shortcut_keys.add((u, w))
            shortcut_edges.append((u, rel_label, w))

        return HippoConsolidationReport(
            contradictions_pruned=len(pruned_triples),
            shortcuts_added=len(shortcut_edges),
            pruned_triples=pruned_triples,
            shortcut_edges=shortcut_edges,
            remaining_triples=len(self.triples),
        )


# Backward-compatible alias (Issue 7.7: honest primary name is PersonalizedPageRankTripleStore)
HippoRagMemory = PersonalizedPageRankTripleStore
