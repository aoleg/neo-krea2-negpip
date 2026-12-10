"""
The Ideogram 4 adapter: the third-party `forge-neo-ideogram` extension's `Ideogram4Engine`,
its `Ideogram4TextEngine` and `Ideogram4DiT`, for Ideogram 4 and Ideogram 4.6 dev.

Nothing is imported from the extension by path; everything is resolved from the loaded model
and checked before it is touched, and a mismatch stands the extension down with a logged
reason naming what is missing.

Text: Qwen3-VL 8B reads the prompt as one user turn of its chat template
(`<|im_start|>user\\n{}<|im_end|>\\n<|im_start|>assistant\\n`), and thirteen hidden layers are
laid side by side per token, `(T, 53248)`.  Nothing is stripped: the DiT reads the whole turn,
so the rows cover it and the template tokens carry neutral values.  The engine hard-wires
`EmphasisNone` and tokenises the templated line itself (`token_ids`), so a weight is read as
literal text unless this extension encodes the line.  A line that is already a chat turn, and
the JSON object a structured caption is, are the engine's as they stand and never meet the
prompt parser.  An unclaimed weight is ComfyUI's output lerp towards the empty encoding,
done here per token across all thirteen layers: `SDClipModel.encode_token_weights` indexes a
multi-layer output by layer where it means token.

DiT: single-stream over `[text | reference images | image]` — text **first** — through 34
blocks, with no text refiner.  `Attention` holds q, k and v in one `qkv` linear (Comfy-Org's
files, and the extension stacks diffusers' three), values in the last third, or a separate
`to_v` where they could not be stacked.  Two ways to the values, exactly one per call: the
eager path calls `self.qkv(x)` inside `Attention.forward`, which the value hook catches; the
fused path on INT8 ConvRot weights computes q, k and v in Forge's `linear_input_act`, which
never calls the linear's `forward`, and hands the result to `Attention.forward` as `qkv` —
so the attention wrapper scales that tensor itself.  Without that second way the value lever
would do nothing at CFG 1, where every Ideogram 4.6 dev generation runs at batch size 1.

With reference images the DiT drops the assistant's header, the last `GENERATION_TOKENS`
rows of the context; `rows_for_call` cuts the rows there too.  Attention ends in
`kernels.attention(q, k, v, transformer_options)` with the heads split, `(B, H, S, D)`, looked
up on the transformer's `kernels` module at call time — the swap point for the logit bias.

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

import json
from functools import wraps
from typing import Any, Callable

import torch

from backend import memory_management
from backend.args import dynamic_args
from backend.attention import attention_pytorch
from backend.text_processing import emphasis

from lib_krea2_negpip import ROLE_BLOCK
from lib_krea2_negpip.adapters import AttentionSite, ModelAdapter
from lib_krea2_negpip.dit import ORIGINAL_ATTENTION, CallSignature, active, attention_bias, scale_values
from lib_krea2_negpip.moss import LIVE_BIAS_KEY, _module_of, _options_with

#   `type(shared.sd_model).__name__` for the extension's `forge_ideogram4/native/engine.py`
IDEOGRAM_ENGINE = "Ideogram4Engine"

IM_START = "<|im_start|>"

#   the text engine module's `TEMPLATE`, should it ever be missing
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

#   the 13 tapped Qwen3-VL layers of 4096 features each, side by side per token
TEXT_DIM = 53248


def _encoder_output(z: torch.Tensor) -> torch.Tensor:
    """`(B, 13, T, 4096)` -> `(B, T, 53248)`, taps innermost, as `Ideogram4TextEngine.encode` lays them."""
    return z.permute(0, 2, 3, 1).reshape(z.shape[0], z.shape[2], z.shape[1] * z.shape[3])


class IdeogramAdapter(ModelAdapter):
    """The `forge-neo-ideogram` extension's `Ideogram4Engine` and `Ideogram4DiT`."""

    name = "Ideogram 4"
    text_first = True
    split_encode = False  # the engine never had Forge's one-template-per-segment encode
    tokenizer_kwargs = {"add_special_tokens": False}  # as `Ideogram4TextEngine.token_ids`

    @classmethod
    def matches(cls, model: Any) -> bool:
        return hasattr(model, "text_engine_ideogram4") and (type(model).__name__ == IDEOGRAM_ENGINE or bool(getattr(model, "is_ideogram4", False)))

    def __init__(self, model: Any):
        super().__init__(model)
        self.template = getattr(_module_of(self.engine), "TEMPLATE", TEMPLATE)

    # ---------------------------------------------------------------- text side -- #

    @property
    def engine(self) -> Any:
        return self.model.text_engine_ideogram4

    def engine_problem(self) -> str | None:
        engine = getattr(self.model, "text_engine_ideogram4", None)
        if engine is None:
            return "the engine has no text_engine_ideogram4"
        for name in ("token_ids", "encode"):
            if not callable(getattr(engine, name, None)):
                return f"the text engine has no {name}"

        template = getattr(_module_of(engine), "TEMPLATE", TEMPLATE)
        if not isinstance(template, str) or template.count("{}") != 1:
            return "the text engine's TEMPLATE has no single {} placeholder"

        encoder = getattr(engine, "text_encoder", None)
        if not callable(getattr(encoder, "forward", None)):
            return "the text encoder wrapper has no forward"
        if not isinstance(getattr(encoder, "special_tokens", None), dict) or "pad" not in encoder.special_tokens:
            return "the text encoder wrapper has no pad token"

        tokenizer = getattr(getattr(engine, "tokenizer", None), "tokenizer", None)
        if tokenizer is None:
            return "the tokenizer wrapper has no tokenizer"

        return None

    def before_encode(self, prompt):
        """The reference bookkeeping `Ideogram4Engine.get_learned_conditioning` does first.

        On the positive prompt the engine collects the generation's reference images — the
        img2img picture first, then ImageStitch's — consumes `ini_latent` and hands the list
        to the DiT in `dynamic_args.ref_latents`, within the model's token budget.  The text
        hook replaces that method, so the same is done here; an engine that offers it as a
        method of its own (`prepare_references`) does it itself.
        """
        if getattr(prompt, "is_negative_prompt", False):
            return

        prepare = getattr(self.model, "prepare_references", None)
        if callable(prepare):
            prepare(prompt)
            return

        references = []
        if getattr(self.model, "ideogram4_references", False):
            references = [*(getattr(self.model, "ref_latents", None) or [])]
            if getattr(self.model, "ini_latent", None) is not None:
                references.insert(0, self.model.ini_latent)
        self.model.ini_latent = None

        within_budget = getattr(_module_of(self.model), "within_budget", None)
        dynamic_args.ref_latents = within_budget(references) if callable(within_budget) else references

    def split_verbatim(self, line: str) -> tuple[str | None, str]:
        """`(caption, rest)`: what of the line the model reads as data, and the prompt after it.

        A line that already is a chat turn goes to the encoder as written (`chat`), and so
        does it here.  A structured caption is one JSON object whose brackets the prompt
        parser would read as emphasis, so it is the engine's as it stands; text after the
        object is prompt like any other.  `raw_decode` finds where the object ends.
        """
        stripped = line.strip()
        lead = len(line) - len(line.lstrip())

        if stripped.startswith(IM_START):
            return line, ""
        if not stripped.startswith("{"):
            return None, line

        try:
            caption, end = json.JSONDecoder().raw_decode(stripped)
        except ValueError:
            return None, line
        if not isinstance(caption, dict):
            return None, line

        rest = stripped[end:]
        if not rest.strip():
            return line, ""

        return line[: lead + end], rest

    def plain_ids(self, line: str) -> list[int] | None:
        """The engine's own token ids: `token_ids` strips, templates and tokenises."""
        return list(self.engine.token_ids(line))

    def plain_encode(self, line: str) -> torch.Tensor:
        """The engine's own conditioning for one line, `(T, 53248)`."""
        return self.engine.encode(line)

    def _encode_streams(self, streams: list[list]) -> torch.Tensor:
        """Token streams of one length -> `(B, T, 53248)`, through the engine's own encoder wrapper."""
        z = self.engine.text_encoder.forward(streams)[0]
        return _encoder_output(z).to(device=memory_management.intermediate_device())

    def encode(self, line: str, tokens: list, multipliers: list[float], weighting: emphasis.Emphasis) -> torch.Tensor:
        """`(T, 53248)`, the template still on.

        An unweighted stream is the engine's own encode — literally, when the stream is the
        one the engine gives the line, so a prompt with no effective weight is byte-identical
        to the engine on its own.  A claimed weight has already left `1.0` behind, so a
        prompt whose weights are all claimed also takes this path.

        An unclaimed weight is ComfyUI's output lerp: each weighted token's features are
        moved between the empty (pad) encoding and its own by the weight, all thirteen
        layers of the token alike.  `encode_token_weights` would do it on a single-layer
        output; on this one it indexes the layer axis with the token index.  The DiT's
        first step is an RMS norm over each token's 53248 features, so a plain scale would
        be undone there, and the lerp, which changes the direction, is what survives.
        *Original* and *No norm* both mean the lerp; *None* and *Ignore* mean no weight.
        """
        if weighting.name in ("None", "Ignore") or all(m == 1.0 for m in multipliers):
            if list(tokens) == list(self.plain_ids(line) or []):
                return self.plain_encode(line)
            return self._encode_streams([list(tokens)])[0]

        encoder = self.engine.text_encoder
        empty_tokens = getattr(encoder, "gen_empty_tokens", None)
        if callable(empty_tokens):
            empty = empty_tokens(encoder.special_tokens, len(tokens))
        else:
            empty = [encoder.special_tokens["pad"]] * len(tokens)

        both = self._encode_streams([list(tokens), list(empty)])
        z, blank = both[0], both[1]
        weight = torch.tensor(multipliers, dtype=z.dtype, device=z.device)[:, None]
        return blank + (z - blank) * weight

    # ----------------------------------------------------------------- DiT side -- #

    @staticmethod
    def _value(attention: Any, head_dim: int) -> tuple[Any, slice | None]:
        """The linear whose output carries the values, and their columns in it: `split` views
        `qkv`'s output as `(3, heads, head_dim)`, so the values are the last third."""
        qkv = getattr(attention, "qkv", None)
        if qkv is not None:
            inner = int(attention.heads) * int(head_dim)
            return qkv, slice(2 * inner, 3 * inner)
        return getattr(attention, "to_v", None), None

    def dit_problem(self, dit: Any) -> str | None:
        layers = getattr(dit, "layers", None)
        if not layers:
            return "the DiT has no layers"
        if getattr(dit, "llm_cond_proj", None) is None:
            return "the DiT has no llm_cond_proj"
        if not callable(getattr(dit, "reference_latents", None)):
            return "the DiT has no reference_latents"
        if not isinstance(getattr(dit, "head_dim", None), int):
            return "the DiT has no head_dim"

        for i, layer in enumerate(layers):
            attention = getattr(layer, "attention", None)
            if attention is None:
                return f"layers[{i}] has no attention"
            if getattr(attention, "qkv", None) is None and getattr(attention, "to_v", None) is None:
                return f"layers[{i}].attention has neither qkv nor to_v"
            if getattr(attention, "qkv", None) is not None and not isinstance(getattr(attention, "heads", None), int):
                return f"layers[{i}].attention has no heads to size its values by"
            params = CallSignature(attention.forward).index
            if "transformer_options" not in params or "qkv" not in params:
                return f"layers[{i}].attention.forward takes no transformer_options and qkv"

        module = _module_of(dit)
        if not isinstance(getattr(module, "GENERATION_TOKENS", None), int):
            return "the transformer module has no GENERATION_TOKENS"
        if not callable(getattr(getattr(module, "kernels", None), "attention", None)):
            return "the transformer module has no kernels.attention"

        return None

    def block_sites(self, dit: Any) -> list[AttentionSite]:
        sites = []
        for layer in getattr(dit, "layers", None) or []:
            value, columns = self._value(layer.attention, dit.head_dim)
            sites.append(AttentionSite(module=layer.attention, value=value, value_slice=columns, role=ROLE_BLOCK))
        return sites

    def refiner_sites(self, dit: Any) -> list[AttentionSite]:
        """None: the context goes through one norm and one projection, straight into the blocks."""
        return []

    def rows_for_call(self, dit: Any, context: Any, kwargs: dict, row: torch.Tensor) -> torch.Tensor:
        """The rows cut where `Ideogram4DiT.forward` cuts the context.

        A generation with reference images leaves the assistant's header out of the text
        (`GENERATION_TOKENS`, the last rows of the context), with the same test the DiT
        makes.  Those rows are template, neutral, so leaving them on would flip nothing —
        but they would land on the first reference tokens, and *Reference the prompt mean*
        would average over those.
        """
        tokens = getattr(_module_of(dit), "GENERATION_TOKENS", 0)
        if not torch.is_tensor(context) or context.ndim < 2 or not 0 < tokens < int(context.shape[1]):
            return row
        if int(row.shape[1]) != int(context.shape[1]):
            return row
        if not dit.reference_latents(kwargs.get("ref_latents")):
            return row
        return row[:, :-tokens]

    def wrap_attention(self, site: AttentionSite, original: Callable) -> Callable:
        """`Attention.forward` with the rows parked, the ready `qkv` scaled, the bias passed on.

        `Block.forward_fused` on INT8 ConvRot weights runs the q/k/v projection itself and
        passes its output as `qkv`; the linear's `forward` never runs, so its hook cannot
        fire, and the values are scaled here instead, in place.  When no `qkv` comes in, the
        attention projects `x` itself and the hook does it.  The bias goes into a copy of the
        options under `LIVE_BIAS_KEY`, which `kernels.attention` hands on to the swap.
        """
        sig = CallSignature(original)
        text_first = self.text_first

        @wraps(original)
        def negpip_forward(*args, **kwargs):
            options = sig.get(args, kwargs, "transformer_options", None)

            with active(site, options) as bias:
                qkv = sig.get(args, kwargs, "qkv", None)
                if torch.is_tensor(qkv):
                    scale_values(site, qkv, text_first)
                if bias is not None:
                    args, kwargs = sig.replace(args, kwargs, "transformer_options", _options_with(options if isinstance(options, dict) else {}, bias))
                return original(*args, **kwargs)

        return negpip_forward

    def force_pytorch_attention(self, dit: Any, enable: bool):
        """Swap the transformer's `kernels.attention` for one that takes the bias as a mask.

        `Attention.forward` calls `kernels.attention(q, k, v, transformer_options)` with the
        heads split, `(B, H, S, D)`, and expects `(B, S, H * D)` back; the name is looked up
        on the `kernels` module at call time, so rebinding it reaches every block.  A call
        that carries no bias goes to the original untouched, Forge's attention overrides
        included.
        """
        kernels = getattr(_module_of(dit), "kernels", None)
        if kernels is None:
            return

        if not enable:
            original = getattr(kernels, ORIGINAL_ATTENTION, None)
            if original is not None:
                kernels.attention = original
                delattr(kernels, ORIGINAL_ATTENTION)
            return

        if hasattr(kernels, ORIGINAL_ATTENTION):
            return

        original = kernels.attention
        text_first = self.text_first

        @wraps(original)
        def negpip_attention(q, k, v, transformer_options=None, **kwargs):
            options = transformer_options if isinstance(transformer_options, dict) else {}
            bias = options.get(LIVE_BIAS_KEY, None)

            mask = None
            if bias is not None and torch.is_tensor(q) and q.ndim == 4:
                mask = attention_bias(int(q.shape[0]), int(k.shape[2]), bias, text_first, like=q)

            if mask is None:
                return original(q, k, v, transformer_options, **kwargs)

            return attention_pytorch(q, k, v, int(q.shape[1]), mask=mask, skip_reshape=True, transformer_options=options)

        negpip_attention._negpip = True

        setattr(kernels, ORIGINAL_ATTENTION, original)
        kernels.attention = negpip_attention


__all__ = ["IDEOGRAM_ENGINE", "TEMPLATE", "TEXT_DIM", "IdeogramAdapter"]
