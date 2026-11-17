"""The shared workspace: a typed-object blackboard, not a shared string buffer.

The blackboard is where the three subsystems put things they want the others to
see without routing a message: a formal TERM (an s-expression), a GRAPH (nodes
and edges), a CODE object (a klambda unit). Each object is validated against its
TYPE on append, so the blackboard cannot become the untyped side channel the bus
exists to prevent.

Two things the workspace deliberately is NOT:

* it is not a write path into the running system -- a CODE object on the
  blackboard is stored, never installed; installation is the insertion guard's
  (the Lean-compiled ``guard-check`` binary) and nothing here calls it;
* it is not ordered by wall clock -- append order is the only order, and
  ``snapshot()`` is sorted, so a dump of the blackboard is a deterministic value
  a gate can hash.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Iterable

from ..bus.envelope import SExprError, parse_sexpr, require_sexpr

__all__ = [
    "ObjType",
    "Workspace",
    "WorkspaceError",
    "WsObject",
]


class WorkspaceError(ValueError):
    """An object that does not satisfy its declared type."""


class ObjType(StrEnum):
    TERM = "term"
    GRAPH = "graph"
    CODE = "code"
    NOTE = "note"


def _validate_term(body: Any) -> Any:
    if not isinstance(body, str):
        raise WorkspaceError(f"a term is an s-expression string, got {type(body).__name__}")
    try:
        require_sexpr(body, ground=False, what="workspace term")
    except ValueError as exc:
        raise WorkspaceError(str(exc)) from exc
    return body


def _validate_graph(body: Any) -> Any:
    if not isinstance(body, dict):
        raise WorkspaceError(f"a graph is a mapping with nodes/edges, got {type(body).__name__}")
    extra = set(body) - {"nodes", "edges"}
    if extra:
        raise WorkspaceError(f"a graph carries nodes and edges only, got extra keys {sorted(extra)}")
    nodes, edges = body.get("nodes"), body.get("edges", [])
    if not isinstance(nodes, (list, tuple)) or not all(isinstance(n, str) for n in nodes):
        raise WorkspaceError("a graph's nodes are a list of strings")
    if not isinstance(edges, (list, tuple)):
        raise WorkspaceError("a graph's edges are a list")
    for edge in edges:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2
                and all(isinstance(end, str) for end in edge)):
            raise WorkspaceError(f"an edge is a (src, dst) pair of strings, got {edge!r}")
        if edge[0] not in nodes or edge[1] not in nodes:
            raise WorkspaceError(f"edge {edge!r} names a node that is not in the graph")
    return {"nodes": list(nodes), "edges": [list(edge) for edge in edges]}


def _validate_code(body: Any) -> Any:
    if not isinstance(body, dict):
        raise WorkspaceError(f"a code object is a klambda unit mapping, got {type(body).__name__}")
    if body.get("k") != "defun":
        raise WorkspaceError("a code object is a defun unit ({\"k\": \"defun\", ...})")
    if not isinstance(body.get("name"), str) or not body["name"]:
        raise WorkspaceError("a code object names its function")
    if "fn" not in body:
        raise WorkspaceError("a code object carries its function body under 'fn'")
    return body


def _validate_note(body: Any) -> Any:
    if not isinstance(body, str):
        raise WorkspaceError(f"a note is a string, got {type(body).__name__}")
    return body


_VALIDATORS = {
    ObjType.TERM: _validate_term,
    ObjType.GRAPH: _validate_graph,
    ObjType.CODE: _validate_code,
    ObjType.NOTE: _validate_note,
}


@dataclass(frozen=True)
class WsObject:
    """One typed object on the blackboard."""

    id: str
    kind: ObjType
    body: Any
    epoch: int
    provenance: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "body": self.body,
            "epoch": self.epoch,
            "provenance": list(self.provenance),
        }


@dataclass
class Workspace:
    """Append-only, typed, deterministic.  One object per id."""

    _objects: dict[str, WsObject] = field(default_factory=dict)
    _order: list[str] = field(default_factory=list)

    # -- writing --------------------------------------------------------- #
    def append(
        self,
        kind: ObjType,
        body: Any,
        *,
        id: str | None = None,
        epoch: int = 0,
        provenance: Iterable[str] = (),
    ) -> WsObject:
        """Validate against ``kind`` and store. A duplicate id is refused."""

        kind = ObjType(kind)
        validator = _VALIDATORS[kind]
        checked = validator(body)
        object_id = id if id is not None else f"{kind.value}-{len(self._order):05d}"
        if object_id in self._objects:
            raise WorkspaceError(
                f"the blackboard already holds {object_id!r}; append never overwrites "
                f"(an object's id is its identity, not its slot)"
            )
        obj = WsObject(
            id=object_id,
            kind=kind,
            body=checked,
            epoch=int(epoch),
            provenance=tuple(provenance),
        )
        self._objects[object_id] = obj
        self._order.append(object_id)
        return obj

    # -- reading --------------------------------------------------------- #
    def read(self, object_id: str) -> WsObject:
        try:
            return self._objects[object_id]
        except KeyError:
            raise WorkspaceError(
                f"no object {object_id!r} on the blackboard; it holds "
                f"{len(self._objects)} object(s)"
            ) from None

    def of_kind(self, kind: ObjType) -> list[WsObject]:
        kind = ObjType(kind)
        return [self._objects[i] for i in self._order if self._objects[i].kind is kind]

    def __len__(self) -> int:
        return len(self._objects)

    def __contains__(self, object_id: object) -> bool:
        return object_id in self._objects

    def ids(self) -> list[str]:
        return list(self._order)

    def snapshot(self) -> dict[str, Any]:
        """A deterministic dump (ids sorted, bodies as stored)."""

        return {
            "count": len(self._objects),
            "objects": [self._objects[i].as_dict() for i in sorted(self._objects)],
        }


def parse_workspace_term(obj: WsObject) -> Any:
    """The parsed form of a TERM object -- a convenience, not a second validator."""

    if obj.kind is not ObjType.TERM:
        raise WorkspaceError(f"{obj.id} is a {obj.kind.value}, not a term")
    try:
        return parse_sexpr(obj.body)
    except SExprError as exc:  # pragma: no cover - append already validated it
        raise WorkspaceError(str(exc)) from exc
