"""The interface layer: sensory in, prose out, a typed blackboard between.

Three modules, each with one structural rule the bus enforces rather than a
convention this package promises:

* :mod:`aion.interface.sensory` -- an embedder seam plus structured-payload
  passthrough; its only outbound edge is ``SENSORY -> ODE`` (there is no channel
  from sensory to DMN or CEN);
* :mod:`aion.interface.renderer` -- formal envelopes only, prose to the human,
  and no edge leaves ``RENDER`` at all;
* :mod:`aion.interface.workspace` -- a typed-object blackboard (terms, graphs,
  code) that is not a write path into the running system.
"""

from .renderer import FORMAL_KINDS, Renderer, RendererError, assert_no_return_channel
from .sensory import STIMULUS_DIM, SensoryEncoder, SensoryError, Stimulus, encode, text_of
from .workspace import ObjType, Workspace, WorkspaceError, WsObject

__all__ = [
    "FORMAL_KINDS",
    "ObjType",
    "Renderer",
    "RendererError",
    "STIMULUS_DIM",
    "SensoryEncoder",
    "SensoryError",
    "Stimulus",
    "Workspace",
    "WorkspaceError",
    "WsObject",
    "assert_no_return_channel",
    "encode",
    "text_of",
]
