"""
The model adapter: everything about a model that `text.py` and `dit.py` must not know.

NegPiP's two levers are the same on every single-stream DiT — scale a text token's value
vector, bias its attention logit — and so is the way the rows reach them, as per-token
conditioning alongside the prompt.  What differs between models is plumbing: where the
text engine hangs off the diffusion engine, how the prompt is templated, whether the
template is stripped from the conditioning, where the text sits in the joint sequence,
which `nn.Linear` carries the value projection, and how an additive mask gets into the
attention call.  One adapter per model answers those questions; the two modules above
ask them and nothing else.

`detect` picks the adapter for the loaded model, or `None` for a model nobody handles.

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

from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass(frozen=True)
class AttentionSite:
    """One place the value lever can act.

    * `module` — the module whose `forward` is wrapped to park the rows for the duration
      of one call and to get the logit bias into the attention; it is whatever receives
      `transformer_options` closest to the attention.  Krea 2's `Attention`, MOSS-Image's
      `Block` and `TextBlock`, MiniMax H3's and Ideogram 4's `Attention`.
    * `value` — the `nn.Linear` whose output carries the value vectors; a forward hook on
      it scales the rows the mask names.
    * `value_slice` — the output columns of `value` that *are* the values, for a fused
      q/k/v projection; `None` when the whole output is the values.
    """

    module: Any
    value: Any
    value_slice: slice | None
    role: str


class ModelAdapter:
    """Base class: the questions `text.py` and `dit.py` ask about a model.

    The defaults are what both known models share — a Hugging Face tokenizer under an
    `SDTokenizer` wrapper, a chat template with one `{}` placeholder, no verbatim lines —
    so an adapter only overrides what its model does differently.
    """

    name: str = ""
    """how the model is named in log lines"""

    text_first: bool = True
    """whether the text tokens lead the joint sequence (Krea 2, MiniMax H3, Ideogram 4) or trail it (MOSS-Image)"""

    split_encode: bool = True
    """whether `single_pass=False` has a meaning: Forge's old one-template-per-segment encode"""

    max_length: int | None = None
    """the engine's own truncation of the templated token stream, if it has one"""

    template: str = ""
    """the chat template the prompt is formatted into, with one `{}` placeholder"""

    strips: bool = True
    """whether the engine strips the prompt before templating it (ComfyUI's Krea 2 tokenizer does not)"""

    tokenizer_kwargs: dict = {}
    """passed to every call of the Hugging Face tokenizer, so the ids match the engine's own"""

    def __init__(self, model: Any):
        self.model = model

    # ---------------------------------------------------------------- text side -- #

    @property
    def engine(self) -> Any:
        raise NotImplementedError

    @property
    def hf_tokenizer(self) -> Any:
        """The Hugging Face tokenizer, which `21886f41` moved under an `SDTokenizer` wrapper."""
        return self.engine.tokenizer.tokenizer

    def engine_problem(self) -> str | None:
        """Why the text side cannot be hooked, or `None`; checked before anything is patched."""
        return None

    def hand_back(self, prompt) -> str | None:
        """A reason to hand this whole call back to the engine's own encode, or `None`."""
        return None

    def before_encode(self, prompt):
        """The bookkeeping the engine's `get_learned_conditioning` does before encoding."""

    def load_text_encoder(self):
        """Put the text encoder on the GPU the way the engine's own encode would."""
        from backend import memory_management

        memory_management.load_model_gpu(self.model.forge_objects.clip.patcher)

    def split_verbatim(self, line: str) -> tuple[str | None, str]:
        """`(verbatim prefix, the rest)`: the part of the line the model reads as data.

        The prefix never goes through the prompt parser and carries neutral rows; the rest
        is parsed like any other prompt text.  `(None, line)` when the whole line is prompt.
        """
        return None, line

    def is_verbatim(self, line: str) -> bool:
        """Whether the whole line must never go through the prompt parser."""
        prefix, rest = self.split_verbatim(line)
        return prefix is not None and not rest.strip()

    def plain_ids(self, line: str) -> list[int] | None:
        """The engine's own token ids for a line it would encode unchanged, or `None` to
        build them from the parsed segments like any other line."""
        return None

    def templated_ids(self, texts: list[str]) -> list[list[int]]:
        """Each text stripped (where the engine strips) and wrapped in the whole chat template, one token list per text."""
        ids = self.hf_tokenizer([self.template.format(text.strip() if self.strips else text) for text in texts], **self.tokenizer_kwargs)["input_ids"]
        if self.max_length is not None:
            ids = [stream[: self.max_length] for stream in ids]
        return ids

    def raw_ids(self, texts: list[str]) -> list[list[int]]:
        """Each text tokenised on its own, no template."""
        return self.hf_tokenizer(texts, **self.tokenizer_kwargs)["input_ids"]

    def reported_offsets(self, templated: str):
        """The tokenizer's own `(input_ids, offset_mapping)` for one templated prompt, or `None`."""
        try:
            encoded = self.hf_tokenizer([templated], return_offsets_mapping=True, **self.tokenizer_kwargs)
        except (NotImplementedError, TypeError, ValueError):
            return None

        offsets = encoded.get("offset_mapping") if hasattr(encoded, "get") else None
        if not offsets:
            return None

        return encoded["input_ids"][0], offsets[0]

    def template_end(self, tokens: list, seq_len: int) -> int:
        """How many leading positions the engine cuts off the conditioning."""
        return 0

    def pinned_positions(self) -> int:
        """How many leading positions of the conditioning no row may touch.

        Counted after `template_end`.  `0` everywhere but MiniMax H3 behind P-H3-Image's
        text encoder, whose connector replaces position 0 with a learned sink.
        """
        return 0

    pinned_reason: str = ""
    """logged once when a weight lands on a pinned position and is dropped there"""

    def segment_text_span(self, segment: list) -> tuple[int, int]:
        """`[start, end)` of the prompt fragment inside one templated segment (split encode only)."""
        return 0, len(segment)

    def encode(self, line: str, tokens: list, multipliers: list[float], weighting: Any) -> torch.Tensor:
        """One token stream -> the conditioning, token axis first, template *not* stripped.

        `multipliers` are the emphasis multipliers of the weights this extension did not
        claim; a claimed weight has already left `1.0` behind.
        """
        raise NotImplementedError

    # ----------------------------------------------------------------- DiT side -- #

    def dit_problem(self, dit: Any) -> str | None:
        """Why this diffusion model is not the one the adapter knows, or `None` if it is.

        Duck-typed on what the hooks actually touch, and nothing else.  Every attribute in
        the check is a thing the framework may move, so one that is not load-bearing is
        pure liability — and a wrong answer here is a silent stand-down, this extension's
        worst failure mode (§HOW-IT-WORKS, *Model detection*).
        """
        raise NotImplementedError

    def block_sites(self, dit: Any) -> list[AttentionSite]:
        """One site per main block, in block order."""
        raise NotImplementedError

    def refiner_sites(self, dit: Any) -> list[AttentionSite]:
        """The text-only refiner blocks one stage earlier, in order."""
        raise NotImplementedError

    def wrap_attention(self, site: AttentionSite, original: Callable) -> Callable:
        """The replacement `forward` for `site.module`.

        Must park the rows for the duration of the call through `dit.active`, and route
        the logit bias it yields into the attention the way this model allows.
        """
        raise NotImplementedError

    def rows_for_call(self, dit: Any, context: Any, kwargs: dict, row: torch.Tensor) -> torch.Tensor:
        """One `(B, T, 1)` row as it applies to this DiT call.

        The rows are 1:1 with the conditioning's token axis; a DiT that drops part of the
        context for some calls has them cut the same way here.  As they are by default;
        Ideogram 4 drops the assistant's header when the generation has reference images.
        """
        return row

    def hook_model(self, dit: Any, enable: bool):
        """Any wrapper of the adapter's own beyond the DiT forward and the attention sites.

        Called by `patch_dit` after the DiT forward is wrapped and by `unpatch_dit` with
        `enable=False`, which must undo it completely.  Nothing by default; MiniMax H3 uses
        it to reach the text refiner, which is called without `transformer_options`.
        """

    def force_pytorch_attention(self, dit: Any, enable: bool):
        """Make the attention accept an additive mask while a bias is in play, and undo it.

        Sage and flash attention do not accept an arbitrary float mask, so the logit bias
        needs the plain SDPA path.  Only installed while a prompt actually asks for
        amplification: taking the optimised backend away from everyone who just wants a
        value flip would be a silent slowdown.
        """
        raise NotImplementedError


def detect(model: Any) -> ModelAdapter | None:
    """The adapter for the loaded diffusion engine, or `None` for a model nobody handles.

    Forge Neo's adapters import Neo's `backend` and are never imported on reForge, whose
    adapters (`lib_krea2_negpip/reforge/`) read ComfyUI's models instead.
    """
    from lib_krea2_negpip import host

    if not host.NEO:
        if not host.REFORGE:
            return None

        from lib_krea2_negpip.reforge.adapters import detect as detect_reforge

        return detect_reforge(model)

    from lib_krea2_negpip.h3 import H3Adapter
    from lib_krea2_negpip.ideogram import IdeogramAdapter
    from lib_krea2_negpip.krea2 import Krea2Adapter
    from lib_krea2_negpip.moss import MossExtensionAdapter, MossNativeAdapter

    for adapter in (Krea2Adapter, MossNativeAdapter, MossExtensionAdapter, H3Adapter, IdeogramAdapter):
        if adapter.matches(model):
            return adapter(model)

    return None


__all__ = ["AttentionSite", "ModelAdapter", "detect"]
