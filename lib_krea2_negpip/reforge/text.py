"""
The text side on reForge: the weighted token stream, encoded by ComfyUI, with the rows
hung on the conditioning.

reForge encodes a prompt as `clip.encode_from_tokens_scheduled(clip.tokenize(text))`
(`modules_forge/prompt_route.py`, `encode`).  While one `native_pipeline.conds` call runs
for a batch NegPiP acts on (`route.py`), both methods of that batch's `clip` are wrapped on
the instance, and put back when the call ends however it ends:

* `tokenize(text)`: a line with no weight is ComfyUI's own tokenisation, untouched.  A
  weighted line is tokenised by the shared code (`lib_krea2_negpip/text.py`), so a claimed
  weight leaves the sentence exactly as the unweighted sentence would read, and comes
  back as ComfyUI token pairs with every weight `1.0`, in a `dict` that also carries the
  multipliers and the two rows.  A call with any other argument (reference images, a
  template of a recipe) is handed back to ComfyUI whole, with one warning, as on Forge
  Neo.
* `encode_from_tokens_scheduled(tokens)`: ComfyUI's own encode (loading, LoRA hooks, the
  template strip), with the weights this extension did not claim applied the way the
  model takes them (`ReforgeAdapter.encode_conds`), and the rows put in each
  conditioning's `model_conds`, which ComfyUI hands to the diffusion model as keyword
  arguments, batched with the conditioning.  Every conditioning of the call gets rows, a
  neutral one where the line has no weight, so cond and uncond carry the same keys and
  still batch together when their lengths match.

Copyright (C) 2025 hako-mikan (NegPiP)
Copyright (C) 2026 blue-pen5805 (ComfyUI-krea2-negpip)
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

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

import torch

from lib_krea2_negpip import NEGPIP_BIAS_KEY, NEGPIP_MASK_KEY, WeightConfig, host
from lib_krea2_negpip.host import logger
from lib_krea2_negpip.prompts import segments
from lib_krea2_negpip.text import _row, _tokenize_line

_warned_hand_back = False
_warned_aligned = False
_warned_pinned = False


class WeightedTokens(dict):
    """ComfyUI's token dict for one weighted line, with what this extension built over it."""

    tokens: list
    multipliers: list[float]
    factors: list[float]
    biases: list[float]


@dataclass
class Session:
    """One `native_pipeline.conds` call of a batch NegPiP acts on."""

    adapter: Any
    config: WeightConfig
    """the levers this batch's prompts need (`active` in the script)"""
    rows: bool
    """whether the diffusion model is hooked, and so whether the conditioning needs rows at all"""
    weighting: Any = None
    phase: str = "Positive"
    counts: dict = field(default_factory=lambda: {"Positive": 0, "Negative": 0})
    weighted: bool = False
    """whether any line of the call carried a weight, for the `Emphasis` infotext"""


def _tokenize(session: Session, original, text: str) -> dict:
    adapter = session.adapter
    emphasis_name = session.weighting.name

    if all(weight == 1.0 for _, weight in segments(adapter, text, emphasis_name)):
        #   ComfyUI's own stream, to the byte; the rows, if any, are neutral
        return original(text)

    session.weighted = True
    tokens, multipliers, factors, biases = _tokenize_line(adapter, text, session.config, emphasis_name)

    out = WeightedTokens(adapter.token_dict(tokens))
    out.tokens, out.multipliers, out.factors, out.biases = list(tokens), multipliers, factors, biases
    return out


def _with_rows(session: Session, conds: list, tokens: Any) -> list:
    """`conds` with the two rows in every entry's `model_conds`, as `CONDRegular`."""
    global _warned_aligned, _warned_pinned

    import comfy.conds

    config = session.config
    if not session.rows or not (config.uses_value or config.uses_bias):
        return conds

    weighted = isinstance(tokens, WeightedTokens)
    counted = False
    out = []

    for cond, extras in conds:
        seq = int(cond.shape[1])
        factors, biases = [1.0] * seq, [0.0] * seq

        if weighted:
            offset = session.adapter.conditioning_offset(tokens.tokens, len(tokens.tokens))

            #   the rows are indexed by token; an encoder that put more (or fewer)
            #   positions in the conditioning than tokens went in has no place for them
            if len(tokens.tokens) - offset == seq:
                factors = _row(tokens.factors[offset:], seq, 1.0)
                biases = _row(tokens.biases[offset:], seq, 0.0)

                #   a position the encoder overwrites (P-H3-Image's sink) carries no word any
                #   more; a weight there would act on the replacement, so it is dropped, and
                #   said once, since the infotext still records the weight
                pinned = min(session.adapter.pinned_positions(), seq)
                if pinned:
                    if any(f != 1.0 or b != 0.0 for f, b in zip(factors[:pinned], biases[:pinned])) and not _warned_pinned:
                        _warned_pinned = True
                        logger.warning(session.adapter.pinned_reason)
                    factors[:pinned] = [1.0] * pinned
                    biases[:pinned] = [0.0] * pinned
                if not counted:
                    #   a LoRA hook schedule encodes the line once per keyframe; it is one prompt
                    counted = True
                    session.counts[session.phase] += sum(1 for f, b in zip(factors, biases) if f != 1.0 or b != 0.0)
            elif not _warned_aligned:
                _warned_aligned = True
                logger.warning("NegPiP: the encoder's conditioning does not line up with the token stream, so the weights cannot be placed; leaving this prompt alone")

        model_conds = dict(extras.get("model_conds", {}))
        if config.uses_value:
            model_conds[NEGPIP_MASK_KEY] = comfy.conds.CONDRegular(torch.tensor(factors, dtype=torch.float32).reshape(1, seq, 1))
        if config.uses_bias:
            model_conds[NEGPIP_BIAS_KEY] = comfy.conds.CONDRegular(torch.tensor(biases, dtype=torch.float32).reshape(1, seq, 1))

        out.append([cond, {**extras, "model_conds": model_conds}])

    return out


@contextmanager
def hooked(session: Session, clip: Any):
    """`clip.tokenize` and `clip.encode_from_tokens_scheduled` wrapped for one `conds` call.

    Instance attributes on the batch's own `clip`, removed on the way out: the clip is the
    very object reForge encodes with, so everything it checks or loads stays as it is, and
    nothing is left on it after the call, which also ends in an exception.
    """
    global _warned_hand_back

    session.adapter.bind(clip)
    session.weighting = host.emphasis_option()

    saved = {name: vars(clip)[name] for name in ("tokenize", "encode_from_tokens_scheduled") if name in vars(clip)}
    tokenize, encode = clip.tokenize, clip.encode_from_tokens_scheduled

    @wraps(tokenize)
    def negpip_tokenize(text, return_word_ids=False, **kwargs):
        global _warned_hand_back

        #   `images=[]` is no image: MOSS-Image Edit's own recipe tokenises the prompt so for
        #   the edit format whose text encoder does not see the references
        given = {key: value for key, value in kwargs.items() if not (key == "images" and isinstance(value, (list, tuple)) and len(value) == 0)}

        if return_word_ids or not session.adapter.inert_kwargs(given) or not isinstance(text, str):
            if not _warned_hand_back and isinstance(text, str) and any(w != 1.0 for _, w in segments(session.adapter, text, session.weighting.name)):
                _warned_hand_back = True
                logger.warning(f"NegPiP: {session.adapter.name} text with images or template options goes to ComfyUI's own tokenizer; the weights of that text are not applied")
            return tokenize(text, return_word_ids, **kwargs)

        return _tokenize(session, tokenize, text)

    @wraps(encode)
    def negpip_encode(tokens, *args, **kwargs):
        if isinstance(tokens, WeightedTokens):
            conds = session.adapter.encode_conds(lambda t: encode(t, *args, **kwargs), tokens.tokens, tokens.multipliers, session.weighting)
        else:
            conds = encode(tokens, *args, **kwargs)
        return _with_rows(session, conds, tokens)

    clip.tokenize = negpip_tokenize
    clip.encode_from_tokens_scheduled = negpip_encode
    try:
        yield
    finally:
        for name in ("tokenize", "encode_from_tokens_scheduled"):
            if name in saved:
                setattr(clip, name, saved[name])
            else:
                vars(clip).pop(name, None)
        session.adapter.bind(None)


__all__ = ["Session", "WeightedTokens", "hooked"]
