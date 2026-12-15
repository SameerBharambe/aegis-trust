"""AST-aware Python symbol indexer and unified diff patch verifier."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CodeSymbol:
    name: str
    kind: str  # "function", "async_function", "class"
    start_line: int
    end_line: int
    signature: str
    docstring: str


def extract_ast_symbols(source: str) -> List[CodeSymbol]:
    """Extracts structural AST symbols so agents retrieve whole functions instead of naive chunks."""
    tree = ast.parse(source)
    symbols: List[CodeSymbol] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            prefix = "async def" if kind == "async_function" else "def"
            symbols.append(
                CodeSymbol(
                    name=node.name,
                    kind=kind,
                    start_line=node.lineno,
                    end_line=getattr(node, "end_lineno", node.lineno),
                    signature=f"{prefix} {node.name}({', '.join(args)})",
                    docstring=ast.get_docstring(node) or "",
                )
            )
        elif isinstance(node, ast.ClassDef):
            symbols.append(
                CodeSymbol(
                    name=node.name,
                    kind="class",
                    start_line=node.lineno,
                    end_line=getattr(node, "end_lineno", node.lineno),
                    signature=f"class {node.name}",
                    docstring=ast.get_docstring(node) or "",
                )
            )
    symbols.sort(key=lambda s: s.start_line)
    return symbols
