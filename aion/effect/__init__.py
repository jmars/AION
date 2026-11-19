"""The effector: the one place a Cmd stops being data.

TEA law -- a Cmd is DATA, and the loop emits it.  Everything upstream of this
package (DMN, JEV, ODE, CEN) can describe an act and nothing else; this is the
host-side interpreter, and it is the only actuation surface in the system.
"""

from .executor import (
    EffectRefused,
    Executor,
    ExecutorConfig,
    Refusal,
)

__all__ = [
    "EffectRefused",
    "Executor",
    "ExecutorConfig",
    "Refusal",
]
