"""
The one place NegPiP enters reForge's prompt encoding: `native_pipeline.conds`.

reForge's Krea 2 (and MOSS-Image, MiniMax H3, Ideogram 4) take the prompt on the
`literal` text route: the text goes to the encoder as typed, so `(word:-1.0)` is read with
its brackets, and prompt editing and `AND` are never scheduled.  The weighted route parses
the weights out, serialises each segment as `(text:weight)`, and schedules prompt editing
and `AND` the way A1111 does (`modules_forge/prompt_route.py`).  While NegPiP acts on a
batch, the family's route is `weighted` for the length of each `conds` call and only for
that, which is the only place reForge reads it (`prompt_route.route`, line 1 of `conds`).

What makes that safe is the restore.  The value the family had (`None`, `literal`, or
whatever another extension set) is saved, and put back in a `finally` around the call, so
it comes back on a normal return, on an exception, and on an interrupt or a skip, which
reForge raises inside the same call stack.  Sampling, where most failures happen, runs
after `conds` has returned.  A route that was somehow left switched (a teardown that could
not run, say a process killed between the switch and the `finally`) is put back by
`restore_pending` at the start of the next generation, which the script calls from
`process`.

Within the call the batch's `clip` is hooked (`text.py`), and the conditioning comes back
with the rows on it.  `prompt_route.serialize` keeps the part of a line the model reads as
data (a MOSS-Image layout) as it stands, and `prompt_route.encode_prompt` marks the
positive prompt for the log line; both are put back in the same `finally`.  Without NegPiP state on `p` the wrapper calls straight through.

Copyright (C) 2026 aoleg (Forge Neo port)

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

from dataclasses import dataclass
from functools import wraps
from typing import Any

from lib_krea2_negpip import WeightConfig
from lib_krea2_negpip.host import logger
from lib_krea2_negpip.reforge.text import Session, hooked

STATE_ATTR = "_krea2_negpip_reforge"
"""on `p`: the `State` of the batch NegPiP acts on, absent otherwise"""

INSTALLED_ATTR = "_krea2_negpip_conds"
"""on `modules_forge.native_pipeline`: the wrapper, once installed"""

WEIGHTED = "weighted"

_pending: list[tuple[Any, Any]] = []
"""`(family, saved route)` for every switch whose `finally` has not run yet"""


@dataclass(frozen=True)
class State:
    """What the script resolved for this batch."""

    adapter: Any
    config: WeightConfig
    rows: bool
    """whether the diffusion model is hooked, so whether the conditioning carries rows"""
    options: dict | None = None
    """the DiT options (`reforge.dit.make_wrapper`) when `rows`"""


def set_state(p, state: State | None):
    if state is None:
        if STATE_ATTR in vars(p):
            delattr(p, STATE_ATTR)
    else:
        setattr(p, STATE_ATTR, state)


def get_state(p) -> State | None:
    return vars(p).get(STATE_ATTR) if hasattr(p, "__dict__") else None


def restore_pending():
    """Put back any route a missed teardown left switched; the safety net of `process`."""
    while _pending:
        family, saved = _pending.pop()
        if getattr(family, "text_route", None) == WEIGHTED and saved != WEIGHTED:
            logger.warning(f"NegPiP: the text route of {getattr(family, 'name', 'the model')} was left switched by an earlier generation; putting back {saved!r}")
        family.text_route = saved


def _report(p, session: Session):
    for phase in ("Positive", "Negative"):
        count = session.counts.get(phase, 0)
        if count > 0:
            logger.info(f"NegPiP Enable ({phase}: {count})")

    if session.weighted and session.weighting is not None:
        #   reForge's own record of the setting lives in the A1111 text path, which the native
        #   route does not run; the weights are applied here, so it is recorded here
        p.extra_generation_params["Emphasis"] = session.weighting.name


def wrap_conds(original):
    """The `conds` wrapper; split out so the CPU checks can wrap a stand-in."""
    from modules_forge import prompt_route

    @wraps(original)
    def conds(p, clip, *args, **kwargs):
        state = get_state(p)
        family = getattr(getattr(p, "sd_model", None), "family", None)

        if state is None or family is None or _pending:
            #   no NegPiP on this batch, or a call inside a call already switched
            return original(p, clip, *args, **kwargs)

        session = Session(state.adapter, state.config, state.rows, phase="Negative")

        #   the positive prompt is encoded by `encode_prompt`, the negative by
        #   `encode_schedule` straight from `conds`; for the log line only
        encode_prompt = prompt_route.encode_prompt

        @wraps(encode_prompt)
        def positive(*a, **k):
            session.phase = "Positive"
            try:
                return encode_prompt(*a, **k)
            finally:
                session.phase = "Negative"

        #   the weighted route writes every segment back as `(text:weight)`; the part of a
        #   line the model reads as data (a MOSS-Image layout, whose `[...]` would come back
        #   as de-emphasis) goes through as it stands, the rest as the route writes it
        serialize = prompt_route.serialize
        adapter = state.adapter

        @wraps(serialize)
        def keep_verbatim(prompt):
            prefix, rest = adapter.split_verbatim(prompt)
            if prefix is None:
                return serialize(prompt)
            return prefix + (serialize(rest) if rest.strip() else rest)

        entry = (family, family.text_route)
        _pending.append(entry)
        try:
            family.text_route = WEIGHTED
            prompt_route.encode_prompt = positive
            prompt_route.serialize = keep_verbatim
            with hooked(session, clip):
                result = original(p, clip, *args, **kwargs)
        finally:
            prompt_route.serialize = serialize
            prompt_route.encode_prompt = encode_prompt
            family.text_route = entry[1]
            _pending.remove(entry)

        _report(p, session)
        return result

    conds._negpip = True
    return conds


def install():
    """Wrap `native_pipeline.conds` once per process; a pass-through without NegPiP state.

    `generate` and `hires` call `conds` by its module name, so the wrapper is what they
    call.  Never removed: with nothing on `p` it is one attribute lookup.
    """
    from modules_forge import native_pipeline

    if getattr(native_pipeline, INSTALLED_ATTR, None) is not None:
        return

    wrapper = wrap_conds(native_pipeline.conds)
    native_pipeline.conds = wrapper
    setattr(native_pipeline, INSTALLED_ATTR, wrapper)


__all__ = ["State", "get_state", "install", "restore_pending", "set_state", "wrap_conds"]
