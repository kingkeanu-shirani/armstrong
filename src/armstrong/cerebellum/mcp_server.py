from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple


def create_armstrong_mcp_server(
    memory_jsonl: str | Path = "artifacts/hipporag_memory.jsonl",
    *,
    enable_open_book_tools: bool = False,
    workspace_index=None,
    repo_graph=None,
):
    """Exposes Armstrong's Subcortical & Cerebellar Registry as an official FastMCP/MCPServer server."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
    except ModuleNotFoundError:
        from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore

    mem_path = Path(memory_jsonl)
    hippo = HippoRagMemory()
    hippo.load_jsonl(mem_path)
    registry = McpHotToolRegistry(
        hipporag=hippo,
        enable_open_book_tools=enable_open_book_tools,
        workspace_index=workspace_index,
        repo_graph=repo_graph,
    )

    mcp = FastMCP("Armstrong-Cerebellum")

    @mcp.tool()
    def sympy_calc(expression: str, solve_for: Optional[str] = None) -> str:
        """Exact symbolic algebra, calculus, modular arithmetic, and high-precision evaluator."""
        return str(registry.call("sympy_calc", expression=expression, solve_for=solve_for))

    @mcp.tool()
    def python_sandbox(code: str) -> str:
        """Process-isolated Python verification sandbox with strict CPU, RAM, and timeout limits."""
        return str(registry.call("python_sandbox", code=code))

    @mcp.tool()
    def z3_solve(smt2_or_equations: str, variables: Optional[List[str]] = None) -> str:
        """Formal Z3 SMT-LIB2 or integer algebraic constraint satisfiability solver."""
        return str(registry.call("z3_solve", smt2_or_equations=smt2_or_equations, variables=variables))

    @mcp.tool()
    def hipporag_query(query: str) -> str:
        """Personalized PageRank associative factual recall over verified HippoRAG triples."""
        return str(registry.call("hipporag_query", query=query))

    @mcp.tool()
    def hipporag_store(
        subject: str,
        relation: str,
        obj: str,
        surprise: float = 1.0,
        passage: Optional[str] = None,
        passage_id: Optional[str] = None,
    ) -> str:
        """Persists a verified factual triple (and optional PPR graph passage context) into JSONL storage."""
        added = hippo.ingest_triple(
            KnowledgeTriple(
                subject=subject,
                relation=relation,
                obj=obj,
                surprise=surprise,
                passage=passage,
                passage_id=passage_id,
            )
        )
        total = hippo.save_jsonl(mem_path)
        return f"stored={added} | total_triples={total}"

    return mcp


def main() -> None:
    memory_jsonl = os.environ.get("ARMSTRONG_HIPPORAG_JSONL", "artifacts/hipporag_memory.jsonl")
    create_armstrong_mcp_server(memory_jsonl=memory_jsonl).run()


if __name__ == "__main__":
    main()
