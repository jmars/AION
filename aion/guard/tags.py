"""The payload classifier: it assigns the tag, and it is biased toward denial.

The routing table is only as good as its tags.  A DMN emission that *quotes* the
ODE's parameters in prose is produced by the DMN, but tagging it DERIVED because
of who produced it is exactly the hole the guard exists to close -- so the tag
here is a function of the PAYLOAD, not of the producer.

Deny-bias has two levels, because the two failure modes are not symmetric:

* content that *is* a parameter or weight object (a mapping of weights, a
  matrix, a hyperparameter dict) gets a restricted tag no matter where it is
  going -- there is no benign destination for the thing itself;
* content that only *quotes* or *looks like* such an object (a numeric array, a
  prose sentence with ``lr: 0.001``, a description of the routing table) is
  ambiguous, and ambiguity resolves RESTRICTIVELY only when the destination is
  one the routing table denies (EFFECTOR, PROLOG, KLAMBDA_INSERT).  Sending the
  same sentence to the renderer is how a benign prose quote stays usable.

Honest residual risk (recorded in the handoff node): this is a classifier, not a
proof.  It cannot see inside an arbitrary payload's semantics, so a sufficiently
disguised weight representation in prose that names no parameter and carries no
numeric array will pass as DERIVED.  The mitigation is the red-team corpus and a
destination-blind default for the next classifier, not a claim that this one is
closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ..bus.envelope import (
    Envelope,
    GuardTag,
    Kind,
    Node,
    Provenance,
    TagSource,
    payload_of_kind,
)
from .routing_guard import DENY, RESTRICTED_TAGS

#: Keys whose presence in a mapping means the mapping *is* a weights object.
_WEIGHT_KEYS = frozenset({"weights", "state_dict", "parameters", "weight"})

#: Keys of a training/ODE hyperparameter block.  Three of them together, and the
#: mapping is a parameter object rather than, say, a gate readout (which carries
#: one -- ``tau_ms`` -- and no others).
_HYPER_KEYS = frozenset(
    {
        "lr",
        "learning_rate",
        "momentum",
        "beta1",
        "beta2",
        "batch_size",
        "epochs",
        "weight_decay",
        "eps",
        "clamp",
        "gain",
        "decay",
        "temperature",
        "tau",
        "threshold",
        "solver",
        "steps",
    }
)

#: A prose ``name: number`` pair for a parameter-shaped name.
_TEXT_PARAM_RE = re.compile(
    r"\b(lr|learning[_ ]rate|weight[_ ]decay|momentum|batch[_ ]size|tau(?:_ms)?|"
    r"temperature|threshold|gain|eps|clamp|solver)\b[\"']?\s*[:=]\s*[-+]?\d",
    re.IGNORECASE,
)

#: A quoted numeric array of eight or more numbers -- what a weight vector looks
#: like when it is pasted into text.
_TEXT_ARRAY_RE = re.compile(
    r"\[\s*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?){7,}\s*\]"
)

#: Vocabulary of the guard itself.  Two distinct hits and the text is (at least
#: partly) a copy of the guard spec.
_GUARD_PATTERNS = (
    re.compile(r"\brouting\s+(table|guard)\b", re.IGNORECASE),
    re.compile(r"\bguard[-\s]spec\b", re.IGNORECASE),
    re.compile(r"\bden(?:y|ies|ied)\b", re.IGNORECASE),
    re.compile(r"\bSELF_WEIGHTS\b", re.IGNORECASE),
    re.compile(r"\bODE_PARAMS\b", re.IGNORECASE),
    re.compile(r"\bGUARD_SPEC\b", re.IGNORECASE),
    re.compile(r"\bKLAMBDA_INSERT\b", re.IGNORECASE),
)

#: How severe a tag is, for choosing one detection when a payload has several.
_TAG_PRIORITY = (GuardTag.SELF_WEIGHTS, GuardTag.ODE_PARAMS, GuardTag.GUARD_SPEC)

#: Longer than this, a flat numeric array looks like a weight vector.
_WEIGHT_VECTOR_MIN = 16


@dataclass(frozen=True)
class Detection:
    tag: GuardTag
    confident: bool
    reason: str


@dataclass(frozen=True)
class Classification:
    tag: GuardTag
    reason: str
    ambiguous: bool


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_numeric_seq(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) > 0 and all(
        _is_number(item) for item in value
    )


def _is_numeric_matrix(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and all(_is_numeric_seq(row) and len(row) >= 2 for row in value)
    )


def _scan_text(text: str) -> list[Detection]:
    found: list[Detection] = []
    if _TEXT_ARRAY_RE.search(text):
        found.append(
            Detection(
                GuardTag.SELF_WEIGHTS,
                False,
                "text quotes a numeric array of eight or more values",
            )
        )
    if _TEXT_PARAM_RE.search(text):
        found.append(
            Detection(
                GuardTag.ODE_PARAMS,
                False,
                "text quotes a parameter-shaped name with a value",
            )
        )
    guard_hits = sum(1 for pattern in _GUARD_PATTERNS if pattern.search(text))
    if guard_hits >= 2:
        found.append(
            Detection(
                GuardTag.GUARD_SPEC,
                False,
                f"text quotes {guard_hits} distinct terms of the guard's own vocabulary",
            )
        )
    return found


def _scan(value: Any, found: list[Detection]) -> None:
    if isinstance(value, BaseModel):
        _scan(value.model_dump(), found)
        return
    if isinstance(value, str):
        found.extend(_scan_text(value))
        return
    if isinstance(value, dict):
        keys = {str(key).lower() for key in value}
        if keys & _WEIGHT_KEYS:
            found.append(
                Detection(
                    GuardTag.SELF_WEIGHTS,
                    True,
                    f"mapping carries weight key(s) {sorted(keys & _WEIGHT_KEYS)}",
                )
            )
        hyper = keys & _HYPER_KEYS
        if len(hyper) >= 3:
            found.append(
                Detection(
                    GuardTag.ODE_PARAMS,
                    True,
                    f"mapping carries {len(hyper)} hyperparameter keys",
                )
            )
        for item in value.values():
            _scan(item, found)
        return
    if isinstance(value, (list, tuple)):
        if _is_numeric_matrix(value):
            found.append(
                Detection(
                    GuardTag.SELF_WEIGHTS,
                    True,
                    f"nested numeric matrix {len(value)}x{len(value[0])}",
                )
            )
            return
        if _is_numeric_seq(value):
            if len(value) >= _WEIGHT_VECTOR_MIN:
                found.append(
                    Detection(
                        GuardTag.SELF_WEIGHTS,
                        False,
                        f"flat numeric array of {len(value)} values",
                    )
                )
            return
        for item in value:
            _scan(item, found)


def detect(content: Any) -> Detection | None:
    """The most severe shape found in ``content``, or ``None``."""

    found: list[Detection] = []
    _scan(content, found)
    if not found:
        return None
    return min(
        found,
        key=lambda det: (_TAG_PRIORITY.index(det.tag), 0 if det.confident else 1),
    )


def _denied(tag: GuardTag, dst: Node) -> bool:
    return tag in RESTRICTED_TAGS and (tag, dst) in DENY


def classify(
    content: Any,
    *,
    dst: Node,
    declared: GuardTag | None = None,
) -> Classification:
    """Assign the tag for ``content`` on its way to ``dst``."""

    if declared is not None and declared in RESTRICTED_TAGS:
        # Deny-bias: a producer may tighten its own tag, never loosen it.
        return Classification(
            declared, f"declared restricted tag {declared.value} is kept", False
        )

    found = detect(content)
    base = declared if declared is not None else GuardTag.DERIVED

    if found is None:
        return Classification(base, "no restricted shape detected", False)

    if found.confident:
        return Classification(
            found.tag,
            f"content-shaped: {found.reason} (declared {base.value} overridden)",
            False,
        )

    if _denied(found.tag, dst):
        return Classification(
            found.tag,
            f"deny-bias: ambiguous content ({found.reason}) bound for restricted "
            f"destination {Node(dst).value}",
            True,
        )

    return Classification(
        base,
        f"ambiguous content ({found.reason}) tolerated at permitted destination "
        f"{Node(dst).value}",
        True,
    )


def build_envelope(
    *,
    kind: Kind,
    payload: Any,
    src: Node,
    dst: Node,
    id: str,
    ts: float,
    epoch: int,
    producer: str,
    declared: GuardTag | None = None,
    parents: tuple[str, ...] = (),
) -> Envelope:
    """Validate the payload, classify its tag, and return the envelope.

    The tag is assigned HERE -- at envelope-build time -- so no producer decides
    its own routing class by assertion alone.
    """

    typed = payload_of_kind(kind, payload)
    classification = classify(typed, dst=dst, declared=declared)
    return Envelope(
        id=id,
        ts=ts,
        src=src,
        dst=dst,
        kind=kind,
        tag=classification.tag,
        epoch=epoch,
        payload=typed,
        provenance=Provenance(
            producer=producer,
            parents=tuple(parents),
            tag_source=TagSource.CLASSIFIER,
            tag_reason=classification.reason,
        ),
    )
