"""The effector: the whitelist, the three shapes, and the refusals that matter.

The claim this suite proves is the brief's: a Cmd is DATA, the executor is the
one interpreter, and the set of things it will interpret is exactly three shapes
-- parsed fail-closed, with the refusal path spelled out for every malformation
the envelope layer can still hand over.

WHAT IS *NOT* PROVEN HERE, on purpose:
  * no live fetch -- the http shape is exercised against an offline stub and the
    refuse path, because a gate that touches the network is not a gate;
  * no live model, no container, no GPU: seconds, CPU tier.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from aion.bus.bus import Bus, BusRefusal
from aion.bus.envelope import Envelope, GuardTag, Kind, Node, Provenance
from aion.effect.executor import (
    SHAPES,
    EffectRefused,
    Executor,
    ExecutorConfig,
    command_id,
    parse_command,
    require_read_only,
)
from aion.guard.tags import build_envelope
from aion.interface.workspace import ObjType
from aion.prolog import PrologServer


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #


def _cmd(sexpr: str, *, id: str = "env-1", epoch: int = 0,
         declared: GuardTag | None = None) -> Envelope:
    """A REAL CMD envelope of exactly the shape the stub world publishes."""

    return build_envelope(
        kind=Kind.CMD,
        payload={"sexpr": sexpr},
        src=Node.CEN,
        dst=Node.EFFECTOR,
        id=id,
        ts=0.0,
        epoch=epoch,
        producer="test-cen",
        declared=declared,
    )


def _forged(sexpr: object, *, id: str = "env-forged") -> Envelope:
    """An envelope built PAST validation: the payload gap the executor must refuse.

    ``model_construct`` skips every validator, so this is the shape a hand-built
    envelope would have. The bus refuses one of these (it re-checks the payload
    model); the executor is the layer that has to survive it if it ever gets one.
    """

    return Envelope.model_construct(
        id=id,
        ts=0.0,
        src=Node.CEN,
        dst=Node.EFFECTOR,
        kind=Kind.CMD,
        tag=GuardTag.DERIVED,
        epoch=0,
        payload=SimpleNamespace(sexpr=sexpr),
        provenance=Provenance(producer="test-cen"),
    )


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    (tmp_path / "notes.txt").write_text("the loop settled.\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.txt").write_text("deep text", encoding="utf-8")
    return tmp_path


@pytest.fixture()
def executor(root: Path) -> Executor:
    return Executor(ExecutorConfig(root=root))


# --------------------------------------------------------------------------- #
# The whitelist is exactly three shapes, and everything else is refused
# --------------------------------------------------------------------------- #


def test_the_whitelist_is_exactly_three_heads() -> None:
    assert SHAPES == ("read-file", "http-get", "prolog-query")


@pytest.mark.parametrize(
    "sexpr",
    [
        '(emit slot-7)',                 # the real loop's own CMD shape
        '(read-file notes.txt)',         # a bare atom where a string belongs
        '(read-file "a" "b")',           # wrong arity
        '(read-file)',                   # wrong arity
        '("read-file" "notes.txt")',     # a quoted head is not an atom
        '(http-get (list "x"))',         # a nested list argument
        '(prolog-query edge(a,X))',      # unquoted goal
        '(read-file "")',                # an empty argument
    ],
)
def test_malformations_are_refused_and_never_crash(executor: Executor, sexpr: str) -> None:
    assert executor.execute(_cmd(sexpr)) is None
    assert executor.executed == 0
    assert len(executor.workspace) == 0, "a refused command wrote to the blackboard"
    assert executor.refused == 1
    assert executor.reasons()[0], "a refusal carries no reason"


@pytest.mark.parametrize(
    "sexpr",
    [
        '(read-file "a") (read-file "b")',  # two s-exprs in one payload
        '(read-file "unclosed)',         # unterminated literal
        '(read-file "a"',                # unbalanced
        '(read-file "a"))',              # unbalanced, the other way
        '',                              # empty
        'notes.txt',                     # an atom, not a command
    ],
)
def test_unparsable_text_is_refused_though_the_envelope_layer_rejects_it_first(
    executor: Executor, sexpr: str
) -> None:
    """These never arrive typed -- CmdPayload refuses them at construction -- so the
    executor's own refusal is exercised through a forged payload of the same text."""

    assert executor.execute(_forged(sexpr)) is None
    assert executor.executed == 0
    assert len(executor.workspace) == 0
    assert executor.refused == 1


def test_the_envelope_layer_refuses_unparsable_cmd_text() -> None:
    """The fail-closed chain starts upstream: CmdPayload is the first refusal."""

    for sexpr in ('(read-file "a") (read-file "b")', "", "unbalanced ("):
        with pytest.raises(ValueError):
            _cmd(sexpr)


def test_a_payload_without_sexpr_text_is_refused_not_crashed(executor: Executor) -> None:
    """The envelope layer types the payload; the executor still refuses a gap."""

    assert executor.execute(_forged(12)) is None
    assert "s-expr text" in executor.reasons()[0]


def test_non_cmd_and_non_envelope_are_refused(executor: Executor) -> None:
    assert executor.execute({"sexpr": '(read-file "notes.txt")'}) is None
    invariant = build_envelope(
        kind=Kind.INVARIANT, payload={"sexpr": "(settled 1)"}, src=Node.CEN,
        dst=Node.DMN, id="inv-1", ts=0.0, epoch=0, producer="test-cen",
    )
    assert executor.execute(invariant) is None
    assert executor.refused == 2
    assert all("CMD" in r or "envelope" in r for r in executor.reasons())


def test_parse_command_is_shared_with_the_envelope_reader() -> None:
    assert parse_command('(read-file "a.txt")') == ("read-file", "a.txt")
    with pytest.raises(EffectRefused):
        parse_command('(http-get "u" ')
    assert command_id('(read-file "a.txt")') == command_id('(read-file "a.txt")')
    assert command_id('(read-file "a.txt")') != command_id('(read-file "b.txt")')


# --------------------------------------------------------------------------- #
# read-file: inside the root, and nowhere else
# --------------------------------------------------------------------------- #


def test_read_file_returns_the_text_with_provenance(executor: Executor, root: Path) -> None:
    envelope = _cmd('(read-file "notes.txt")', id="env-read")
    obj = executor.execute(envelope)
    assert obj is not None
    assert obj.kind is ObjType.NOTE
    assert obj.body == "the loop settled.\n"
    assert obj.provenance == (
        f"command={command_id('(read-file "notes.txt")')}",
        "envelope=env-read",
        "producer=test-cen",
        "outcome=executed",
    )
    assert executor.executed == 1
    assert len(executor.workspace) == 1


def test_read_file_reads_a_subdirectory(executor: Executor) -> None:
    obj = executor.execute(_cmd('(read-file "sub/deep.txt")'))
    assert obj is not None and obj.body == "deep text"


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "/etc/passwd",
        "sub/../../outside.txt",
        "",
        "sub",
        "missing.txt",
    ],
)
def test_read_file_refuses_traversal_absolute_and_non_files(
    executor: Executor, path: str
) -> None:
    assert executor.execute(_cmd(f'(read-file "{path}")')) is None
    assert executor.executed == 0
    assert executor.refused == 1


def test_read_file_refuses_a_symlink_that_escapes_the_root(
    executor: Executor, root: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside")
    secret = outside / "secret.txt"
    secret.write_text("not for the executor", encoding="utf-8")
    (root / "link.txt").symlink_to(secret)

    assert executor.execute(_cmd('(read-file "link.txt")')) is None
    assert "outside the workspace root" in executor.reasons()[0]


def test_read_file_refuses_a_dotdot_that_stays_inside_as_a_symlink_target(
    executor: Executor, root: Path
) -> None:
    """A link pointing WITHIN the root is inside: resolve() decides, not the text."""

    (root / "alias.txt").symlink_to(root / "notes.txt")
    obj = executor.execute(_cmd('(read-file "alias.txt")'))
    assert obj is not None and obj.body == "the loop settled.\n"


# --------------------------------------------------------------------------- #
# http-get: allowlist empty by default, and the gate never touches the network
# --------------------------------------------------------------------------- #


def test_http_get_is_refuse_all_out_of_the_box(root: Path) -> None:
    calls: list[str] = []

    def transport(url: str) -> str:  # pragma: no cover - must never be reached
        calls.append(url)
        return "should not happen"

    executor = Executor(ExecutorConfig(root=root), fetch=transport)
    assert executor.execute(_cmd('(http-get "https://example.test/fx")')) is None
    assert calls == [], "the transport ran while the allowlist was empty"
    assert "allowlist is empty" in executor.reasons()[0]


def test_http_get_runs_under_an_allowlisted_prefix_against_a_stub(root: Path) -> None:
    calls: list[str] = []

    def transport(url: str) -> str:
        calls.append(url)
        return f"body of {url}"

    executor = Executor(
        ExecutorConfig(root=root, allowlist=("https://example.test/fx",)),
        fetch=transport,
    )
    obj = executor.execute(_cmd('(http-get "https://example.test/fx/one")'))
    assert obj is not None
    assert obj.body == "body of https://example.test/fx/one"
    assert calls == ["https://example.test/fx/one"]
    assert obj.provenance[-1] == "outcome=executed"


@pytest.mark.parametrize(
    "url",
    [
        "https://elsewhere.test/fx/one",   # outside every prefix
        "https://example.test/fx/../x",    # prefix passes textually: the scheme check
        "file:///etc/passwd",              # not an http(s) URL
        "ftp://example.test/fx",           # not an http(s) URL
    ],
)
def test_http_get_refuses_urls_outside_the_allowlist(root: Path, url: str) -> None:
    calls: list[str] = []

    def transport(u: str) -> str:  # pragma: no cover - must never be reached
        calls.append(u)
        return "no"

    executor = Executor(
        ExecutorConfig(root=root, allowlist=("https://example.test/fx",)),
        fetch=transport,
    )
    assert executor.execute(_cmd(f'(http-get "{url}")')) is None
    assert calls == []
    assert executor.refused == 1


def test_http_get_transport_failure_is_a_refusal(root: Path) -> None:
    def transport(url: str) -> str:
        raise TimeoutError("no route")

    executor = Executor(
        ExecutorConfig(root=root, allowlist=("https://example.test/fx",)),
        fetch=transport,
    )
    assert executor.execute(_cmd('(http-get "https://example.test/fx/x")')) is None
    assert "transport error" in executor.reasons()[0]


# --------------------------------------------------------------------------- #
# prolog-query: read-only, and the write doors are not wired at all
# --------------------------------------------------------------------------- #


class _StrictEngine:
    """An engine stub that answers ``query`` and REFUSES every other attribute."""

    def __init__(self, result: SimpleNamespace | None = None) -> None:
        self.calls: list[str] = []
        self.result = result or SimpleNamespace(
            status="ok", bindings={"X": "b"}, error=None, inferences=7, wall_us=1
        )

    def query(self, goal: str) -> SimpleNamespace:
        self.calls.append(goal)
        return self.result

    def __getattr__(self, name: str) -> object:  # pragma: no cover - hit means a bug
        raise AssertionError(f"the executor reached engine.{name}, which is not read-only")


def test_prolog_query_renders_bindings_deterministically(root: Path) -> None:
    engine = _StrictEngine()
    executor = Executor(ExecutorConfig(root=root), prolog=engine)
    obj = executor.execute(_cmd('(prolog-query "edge(a, X)")'))
    assert obj is not None
    assert obj.body == (
        "prolog-query edge(a, X): status=ok inferences=7 bindings=[X=b]"
    )
    assert engine.calls == ["edge(a, X)"]
    assert obj.provenance[1] == "envelope=env-1"


@pytest.mark.parametrize(
    "goal",
    [
        "assert(foo(1))",
        "assertz(foo(1))",
        "retract(p(2))",
        "retractall(p(_))",
        "consult('core.pl')",
        ":- dynamic(p/1)",
        "edge(a,X). retract(p(2))",
        "abolish(p/1)",
        "set_prolog_flag(unknown, fail)",
        "use_module(library(lists))",
    ],
)
def test_prolog_write_shapes_are_refused_before_the_engine_sees_them(
    root: Path, goal: str
) -> None:
    engine = _StrictEngine()
    executor = Executor(ExecutorConfig(root=root), prolog=engine)
    assert executor.execute(_cmd(f'(prolog-query "{goal}")')) is None
    assert engine.calls == [], "a write-shaped goal reached the engine"
    assert executor.refused == 1


def test_prolog_query_without_an_engine_is_refused(root: Path) -> None:
    executor = Executor(ExecutorConfig(root=root))
    assert executor.execute(_cmd('(prolog-query "edge(a, X)")')) is None
    assert "no engine configured" in executor.reasons()[0]


def test_prolog_query_against_the_real_engine_is_read_only(root: Path) -> None:
    """The real engine on a fixture axiom set: a read works and nothing mutates."""

    server = PrologServer().start()
    try:
        server.consult(["parent(a, b).", "parent(b, c)."])
        executor = Executor(ExecutorConfig(root=root), prolog=server)

        obj = executor.execute(_cmd('(prolog-query "parent(a, X)")'))
        assert obj is not None
        assert "status=ok" in obj.body and "X=b" in obj.body

        # The write shapes never reach the engine, so the axiom set is unchanged.
        assert executor.execute(_cmd('(prolog-query "assert(parent(c, d))")')) is None
        after = server.query("parent(c, _)")
        assert after.status == "fail", "a refused prolog-query mutated the working set"
        # And the doors are not merely refused -- they are not referenced here.
        for door in ("assertz", "retract", "consult", "invalidate_all"):
            assert not hasattr(executor, door)
    finally:
        server.stop()


def test_require_read_only_accepts_a_read_and_reports_its_sentence() -> None:
    assert require_read_only("edge(a, X)") == "edge(a, X)"
    with pytest.raises(EffectRefused):
        require_read_only("")


# --------------------------------------------------------------------------- #
# The loop integration: a real bus, real envelopes, one consumer
# --------------------------------------------------------------------------- #


def test_the_real_bus_delivers_cmds_into_the_executor(root: Path) -> None:
    bus = Bus()
    executor = Executor(ExecutorConfig(root=root))
    subscription = executor.attach(bus)

    async def drive() -> None:
        # The two shapes a real loop emits: one on the whitelist, one not.
        await bus.publish("effector", _cmd('(read-file "notes.txt")', id="env-ok"))
        await bus.publish("effector", _cmd("(emit slot-7)", id="env-emit", epoch=1))

    asyncio.run(drive())

    assert bus.counts["effector"] == 2
    assert executor.executed == 1
    assert len(executor.workspace) == 1
    assert executor.refused == 1
    assert "unknown command head 'emit'" in executor.reasons()[0]
    assert executor.journal[0].envelope_id == "env-emit"
    # One consumer, on the effector channel only, and nothing published back:
    # results go to the blackboard, never into the loop as an envelope.
    assert bus.subscriber_count("effector") == 1
    assert all(bus.counts[name] == 0 for name in bus.channel_names if name != "effector")
    subscription.cancel()


def test_the_routing_guard_is_the_first_layer(root: Path) -> None:
    """A restricted tag never reaches the executor: the bus refuses it first."""

    bus = Bus()
    executor = Executor(ExecutorConfig(root=root))
    executor.attach(bus)

    restricted = _cmd('(read-file "notes.txt")', declared=GuardTag.SELF_WEIGHTS)

    async def drive() -> None:
        with pytest.raises(BusRefusal):
            await bus.publish("effector", restricted)

    asyncio.run(drive())
    assert executor.refused == 0, "the executor was the layer that refused it"
    assert len(executor.workspace) == 0
