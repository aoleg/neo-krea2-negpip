"""
reForge's model adapters: ComfyUI's models, read through reForge's model families.

The questions are the ones `ModelAdapter` asks on Forge Neo; the answers come from ComfyUI
(`comfy/text_encoders/...` for the text side, `comfy/ldm/...` for the DiT) instead of Forge
Neo's own engines.  The model is detected by `p.sd_model.family.name`, the class name of
the ComfyUI model config (`docs/extensions_contract.md`, *Detection*).

Text: the shared tokenizing (`lib_krea2_negpip/text.py`) builds the token stream with the
Hugging Face tokenizer under ComfyUI's `SDTokenizer`, in the template ComfyUI's tokenizer
uses; `encode` runs ComfyUI's own `encode_from_tokens_scheduled` on it, so loading, LoRA
hooks and the template strip stay ComfyUI's.

DiT: the same `AttentionSite`s as on Forge Neo, on ComfyUI's modules; `dit.py` installs
them for the duration of one model call.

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
import numbers
import sys
from contextlib import contextmanager, nullcontext
from functools import wraps
from typing import Any, Callable

import torch

from lib_krea2_negpip import NEGPIP_TEXT_START_KEY, ROLE_BLOCK, ROLE_REFINER
from lib_krea2_negpip.adapters import AttentionSite, ModelAdapter
from lib_krea2_negpip.dit import CallSignature, active, attention_bias
from lib_krea2_negpip.host import logger

#   `<|im_start|>`, `user`, `\n`: the landmarks of ComfyUI's Krea 2 template strip
#   (`comfy/text_encoders/krea2.py`, `Krea2TEModel.encode_token_weights`)
ID_TEMPLATE = 151644
ID_USER = 872
ID_NEWLINE = 198

KREA2_TAP_LAYERS = 12
KREA2_TAP_DIM = 2560

#   `comfy/text_encoders/moss_image.py`, `MOSSImageTokenizer.tokenize_with_weights`: the text
#   is stripped and formatted into this, with the think block left open
MOSS_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
MOSS_LAYERS = 42
MOSS_DIM = 3072

#   a line that already is chat markup; ComfyUI's tokenizers template nothing around it
IM_START = "<|im_start|>"

_warned_mask = False


def family_name(model: Any) -> str | None:
    """`p.sd_model.family.name`, or `None` for a model that is not a reForge family."""
    return getattr(getattr(model, "family", None), "name", None)


def _int(token) -> int | None:
    if isinstance(token, numbers.Integral):
        return int(token)
    return None


class ReforgeAdapter(ModelAdapter):
    """What every ComfyUI text encoder behind `SD1Tokenizer` / `SD1ClipModel` shares.

    `clip` is the batch's real `comfy.sd.CLIP`, bound by `text.py` before anything is
    tokenised; nothing here holds it across batches.
    """

    family: str = ""
    """`family.name` of the reForge model family"""

    def __init__(self, model: Any):
        super().__init__(model)
        self.clip = None

    @classmethod
    def matches(cls, model: Any) -> bool:
        return family_name(model) == cls.family

    def bind(self, clip):
        self.clip = clip

    # ---------------------------------------------------------------- text side -- #

    @property
    def sd1_tokenizer(self) -> Any:
        return self.clip.tokenizer

    @property
    def sd_tokenizer(self) -> Any:
        tokenizer = self.sd1_tokenizer
        return getattr(tokenizer, tokenizer.clip)

    @property
    def stream_key(self) -> str:
        """The key ComfyUI's tokenizer files the token stream under (`qwen3vl_4b`, ...)."""
        return self.sd1_tokenizer.clip_name

    @property
    def clip_model(self) -> Any:
        """The `SDClipModel` that encodes the stream."""
        model = self.clip.cond_stage_model
        return getattr(model, model.clip)

    @property
    def hf_tokenizer(self) -> Any:
        return self.sd_tokenizer.tokenizer

    def engine_problem(self) -> str | None:
        clip = getattr(getattr(self.model, "forge_objects", None), "clip", None)
        if clip is None:
            return "the model has no forge_objects.clip"
        for name in ("tokenizer", "cond_stage_model", "tokenize", "encode_from_tokens_scheduled"):
            if not hasattr(clip, name):
                return f"the text encoder has no {name}"
        tokenizer = clip.tokenizer
        inner = getattr(tokenizer, getattr(tokenizer, "clip", ""), None)
        if inner is None or not hasattr(inner, "tokenizer"):
            return "the tokenizer is not ComfyUI's SD1Tokenizer around a Hugging Face tokenizer"
        model = clip.cond_stage_model
        if not hasattr(getattr(model, getattr(model, "clip", ""), None), "process_tokens"):
            return "the text encoder is not ComfyUI's SD1ClipModel around an SDClipModel"
        return None

    def load_text_encoder(self):
        """ComfyUI's `encode_from_tokens` loads the encoder itself."""

    def inert_kwargs(self, kwargs: dict) -> bool:
        """Whether these `tokenize` keywords leave a text-only call as it is (`images=[]` aside)."""
        return not kwargs

    def original_tokens(self, text: str) -> dict:
        """ComfyUI's own tokenisation of a line, exactly as reForge would encode it."""
        return self.clip.tokenize(text)

    def plain_ids(self, line: str) -> list[int] | None:
        stream = self.original_tokens(line).get(self.stream_key)
        if not stream or len(stream) != 1:
            return None
        ids = [_int(pair[0]) for pair in stream[0]]
        return None if any(token is None for token in ids) else ids

    def token_dict(self, tokens: list, weights: list[float] | None = None) -> dict:
        """A token stream in the shape ComfyUI's encoder takes it, one batch row."""
        weights = weights if weights is not None else [1.0] * len(tokens)
        return {self.stream_key: [[(int(t), float(w)) for t, w in zip(tokens, weights)]]}

    def encode_conds(self, encode: Callable, tokens: list, multipliers: list[float], weighting: Any) -> list:
        """ComfyUI conditioning `[[cond, extras], ...]` for one token stream.

        `encode` is the real `encode_from_tokens_scheduled`.  `multipliers` are the weights
        this extension did not claim; how they apply is the model's question.
        """
        raise NotImplementedError

    def conditioning_offset(self, tokens: list, seq_len: int) -> int:
        """How many leading tokens ComfyUI cut off before the conditioning it returns."""
        return 0

    # ----------------------------------------------------------------- DiT side -- #

    def text_start(self, x: torch.Tensor, context: torch.Tensor, kwargs: dict) -> int | None:
        """Where the text starts in the joint sequence of this call, or `None` for head/tail."""
        return None

    def call_scope(self, dit: Any):
        """Anything the model needs installed for the length of one hooked call, beyond the sites."""
        return nullcontext()


class LerpEncode:
    """An unclaimed weight as ComfyUI's own output lerp, passed as a token weight.

    For encoders whose output is `(B, seq, dim)`: `ClipTokenWeightEncoder` moves each
    weighted token's hidden state between the empty encoding and its own, as Forge Neo's
    MOSS-Image and MiniMax H3 adapters do.  *Original* and *No norm* both mean it, *None*
    and *Ignore* mean no weight.
    """

    def encode_conds(self, encode: Callable, tokens: list, multipliers: list[float], weighting: Any) -> list:
        if weighting.name in ("None", "Ignore") or all(m == 1.0 for m in multipliers):
            return encode(self.token_dict(tokens))
        return encode(self.token_dict(tokens, multipliers))


@contextmanager
def _embedding_emphasis(clip_model: Any, multipliers: list[float], weighting: Any):
    """Settings → *Emphasis* on the input embeddings, for the length of one encode.

    Forge Neo's Krea 2 engine applied emphasis between building the input embeddings and
    running the transformer, and the Neo adapter puts that back; ComfyUI's `SDClipModel`
    has no step there either.  ComfyUI's own weighting (`encode_token_weights`' lerp
    towards the empty encoding) does not fit Krea 2: on a `(1, 12, seq, 2560)` tap stack
    its loop indexes the tap axis with the token index.  So the inner `process_tokens` is
    wrapped on the instance while this one encode runs, and put back afterwards.
    """
    if not any(m != 1.0 for m in multipliers):
        yield
        return

    original = clip_model.process_tokens
    had_attr = "process_tokens" in vars(clip_model)

    def process_tokens(tokens, device):
        embeds, mask, num_tokens, embeds_info = original(tokens, device)
        if embeds.shape[0] == 1 and embeds.shape[1] == len(multipliers):
            weighted = weighting(embeds, torch.asarray([multipliers]).to(embeds))
            if weighted is not None:
                embeds = weighted
        return embeds, mask, num_tokens, embeds_info

    clip_model.process_tokens = process_tokens
    try:
        yield
    finally:
        if had_attr:
            clip_model.process_tokens = original
        else:
            vars(clip_model).pop("process_tokens", None)


def is_krea2_dit(dit: Any) -> bool:
    """ComfyUI's Krea 2 `SingleStreamDiT`, duck-typed on what the hooks touch (see `krea2.py` on Neo)."""
    try:
        txtlayers = int(getattr(dit, "txtlayers", 0))
        txtdim = int(getattr(dit, "txtdim", 0))
    except (TypeError, ValueError):
        return False

    if txtlayers != KREA2_TAP_LAYERS or txtdim != KREA2_TAP_DIM:
        return False

    return hasattr(dit, "blocks") and hasattr(dit, "txtmlp") and hasattr(getattr(dit, "txtfusion", None), "refiner_blocks")


class Krea2Adapter(ReforgeAdapter):
    """ComfyUI's Krea 2: `Krea2Tokenizer` / `Krea2TEModel` and `SingleStreamDiT`.

    Text: Qwen3-VL-4B, a 12-layer tap stack flattened to `(B, seq, 12 * 2560)`, with the
    system turn and the user turn's opening stripped by `Krea2TEModel.encode_token_weights`.
    The template is formatted *without* stripping the prompt, so `strips` is off and an
    unweighted line's stream is ComfyUI's to the byte.

    DiT: text first; every `Attention` has a separate `wv` and a `mask` argument the DiT
    sets to `None`, in the 28 blocks and in `txtfusion`'s two refiners alike.
    """

    name = "Krea 2"
    family = "Krea2"
    text_first = True
    split_encode = True
    strips = False

    def __init__(self, model: Any):
        super().__init__(model)
        self.template = ""

    def bind(self, clip):
        super().bind(clip)
        self.template = (getattr(clip.tokenizer, "llama_template", "") or "") if clip is not None else ""

    def engine_problem(self) -> str | None:
        problem = super().engine_problem()
        if problem is not None:
            return problem
        template = getattr(self.model.forge_objects.clip.tokenizer, "llama_template", None)
        if not isinstance(template, str) or template.count("{}") != 1:
            return "the Krea 2 tokenizer has no llama_template with one {} placeholder"
        return None

    def template_end(self, tokens: list, seq_len: int) -> int:
        """`Krea2TEModel.encode_token_weights`' strip offset, computed alone."""
        template_end = 0
        count_im_start = 0

        for i, token in enumerate(tokens):
            if _int(token) == ID_TEMPLATE and count_im_start < 2:
                template_end = i
                count_im_start += 1

        if seq_len > (template_end + 3):
            if _int(tokens[template_end + 1]) == ID_USER and _int(tokens[template_end + 2]) == ID_NEWLINE:
                template_end += 3

        return template_end

    def conditioning_offset(self, tokens: list, seq_len: int) -> int:
        return self.template_end(tokens, seq_len)

    def segment_text_span(self, segment: list) -> tuple[int, int]:
        """The fragment inside one templated segment, for the split encode (as on Neo)."""
        starts = [i for i, token in enumerate(segment) if _int(token) == ID_TEMPLATE]
        if len(starts) < 3:
            return 0, len(segment)

        user = starts[1]
        if _int(segment[user + 1]) != ID_USER or _int(segment[user + 2]) != ID_NEWLINE:
            return 0, len(segment)

        start = user + 3
        end = starts[2] - 2

        if not 0 <= start <= end <= len(segment):
            return 0, len(segment)

        return start, end

    def encode_conds(self, encode: Callable, tokens: list, multipliers: list[float], weighting: Any) -> list:
        with _embedding_emphasis(self.clip_model, multipliers, weighting):
            return encode(self.token_dict(tokens))

    # ----------------------------------------------------------------- DiT side -- #

    def dit_problem(self, dit: Any) -> str | None:
        if is_krea2_dit(dit):
            return None
        return "the diffusion model is not ComfyUI's Krea 2 SingleStreamDiT (txtlayers 12, txtdim 2560, blocks, txtmlp, txtfusion.refiner_blocks)"

    @staticmethod
    def _site(block: Any, role: str) -> AttentionSite | None:
        attn = getattr(block, "attn", None)
        if attn is None:
            return None
        return AttentionSite(module=attn, value=getattr(attn, "wv", None), value_slice=None, role=role)

    def block_sites(self, dit: Any) -> list[AttentionSite]:
        sites = [self._site(block, ROLE_BLOCK) for block in getattr(dit, "blocks", []) or []]
        return [site for site in sites if site is not None]

    def refiner_sites(self, dit: Any) -> list[AttentionSite]:
        txtfusion = getattr(dit, "txtfusion", None)
        sites = [self._site(block, ROLE_REFINER) for block in getattr(txtfusion, "refiner_blocks", []) or []]
        return [site for site in sites if site is not None]

    def wrap_attention(self, site: AttentionSite, original: Callable) -> Callable:
        """`Attention.forward` with the logit bias substituted for the unused `mask`.

        ComfyUI's Krea 2 passes `mask=None` to every block and to the refiners, as Forge
        Neo's does, and every ComfyUI attention kernel runs a masked call on PyTorch
        attention, so nothing has to be forced: a call without a bias keeps its kernel.
        """
        text_first = self.text_first
        sig = CallSignature(original)

        @wraps(original)
        def negpip_forward(*args, **kwargs):
            global _warned_mask

            transformer_options = sig.get(args, kwargs, "transformer_options", {})

            with active(site, transformer_options) as bias:
                if bias is not None:
                    x = sig.get(args, kwargs, "x")
                    mask = sig.get(args, kwargs, "mask")

                    if mask is None and torch.is_tensor(x):
                        args, kwargs = sig.replace(args, kwargs, "mask", attention_bias(int(x.shape[0]), int(x.shape[1]), bias, text_first, like=x))
                    elif mask is not None and not _warned_mask:
                        _warned_mask = True
                        logger.warning("NegPiP: attention already carries a mask, skipping the emphasis bias")

                return original(*args, **kwargs)

        return negpip_forward

    def force_pytorch_attention(self, dit: Any, enable: bool):
        """Nothing to force on reForge: every ComfyUI kernel takes a masked call to PyTorch attention."""


def _moss_dim(dit: Any) -> int | None:
    try:
        return int(getattr(getattr(dit, "video_embedder", None), "out_features", None))
    except (TypeError, ValueError):
        return None


def _values(dim: int) -> slice:
    """The value third of a fused q/k/v output: `chunk(3, -1)` hands `v` the last columns."""
    return slice(2 * dim, 3 * dim)


class MossAdapter(LerpEncode, ReforgeAdapter):
    """ComfyUI's MOSS-Image: `MOSSImageTokenizer` / `MOSSImageTEModel` and `MOSSImage`.

    Text: Qwen3.5-9B, last layer, `(B, seq, 4096)`, nothing stripped from the conditioning.
    The tokenizer strips the line and formats it into `MOSS_TEMPLATE`; a line that already
    starts with `<|im_start|>` is taken as it is.  The output is 3-D, so an unclaimed weight
    is ComfyUI's own output lerp (`ClipTokenWeightEncoder.encode_token_weights`), passed as
    a token weight, as Forge Neo's MOSS-Image adapter does.

    A layout prompt (one JSON object, optionally followed by more text) is data: its square
    brackets never reach the parser, and `route.py` keeps it out of the weighted route's
    serialisation too.

    DiT: the sequence is `[image (H*W), text, references]`, so the text start is `H*W` of
    the call, not "text last".  `Block` and `TextBlock` take a `mask`, which reForge's own
    image-strength bias may already fill (`context_attention_bias`); ours is added to it.
    The references' keys and values (`ref_kv`) are appended inside attention, so the key
    axis is longer than the block's sequence and the bias is padded over them with zeros.
    """

    name = "MOSS-Image"
    family = "MOSSImage"
    text_first = False
    split_encode = False
    strips = True
    template = MOSS_TEMPLATE

    def engine_problem(self) -> str | None:
        problem = super().engine_problem()
        if problem is not None:
            return problem
        if getattr(self.model.forge_objects.clip.tokenizer, "clip_name", None) is None:
            return "the MOSS-Image tokenizer has no clip_name"
        return None

    def unescape(self, text: str) -> str:
        """`escape_important` then `unescape_important`, as ComfyUI's `SDTokenizer` applies them."""
        return text.replace("\\)", ")").replace("\\(", "(")

    def split_verbatim(self, line: str) -> tuple[str | None, str]:
        """`(layout, rest)`: the JSON object a layout prompt starts with, and what follows it.

        Forge Neo's `MossAdapter.split_verbatim` (`lib_krea2_negpip/moss.py`) without the
        brace restore of the MOSS-Image extension, which reForge does not have: the layout
        is found with `raw_decode` after the unescape ComfyUI's tokenizer applies, and a line
        that is already chat markup is the tokenizer's whole.
        """
        text = self.unescape(line)
        stripped = text.strip()
        lead = len(text) - len(text.lstrip())

        if stripped.startswith(IM_START):
            return text, ""
        if not stripped.startswith("{"):
            return None, text

        try:
            layout, end = json.JSONDecoder().raw_decode(stripped)
        except ValueError:
            return None, text
        if not isinstance(layout, dict):
            return None, text

        rest = stripped[end:]
        if not rest.strip():
            return text[:lead] + stripped, ""

        return text[:lead] + stripped[:end], rest

    # ----------------------------------------------------------------- DiT side -- #

    def text_start(self, x: torch.Tensor, context: torch.Tensor, kwargs: dict) -> int | None:
        if not torch.is_tensor(x) or x.ndim != 4:
            return None
        return int(x.shape[-2]) * int(x.shape[-1])

    def dit_problem(self, dit: Any) -> str | None:
        layers = getattr(dit, "layers", None)
        if layers is None:
            return "the DiT has no layers"
        if len(layers) != MOSS_LAYERS:
            return f"the DiT has {len(layers)} layers, not {MOSS_LAYERS}"

        dim = _moss_dim(dit)
        if dim != MOSS_DIM:
            return f"the DiT's width is {dim!r}, not {MOSS_DIM}"

        for i, block in enumerate(layers):
            proj = getattr(block, "proj", None)
            if proj is None or not hasattr(proj, "keys"):
                return f"layers[{i}] has no proj"
            if "qkv" not in proj and "v" not in proj:
                return f"layers[{i}].proj has neither qkv nor v"

        refiners = getattr(getattr(dit, "text_embedder", None), "blocks", None)
        if refiners is None:
            return "the DiT has no text_embedder.blocks"
        for i, block in enumerate(refiners):
            if getattr(block, "qkv", None) is None:
                return f"text_embedder.blocks[{i}] has no qkv"

        return None

    def block_sites(self, dit: Any) -> list[AttentionSite]:
        dim = _moss_dim(dit) or MOSS_DIM
        sites = []

        for block in getattr(dit, "layers", []) or []:
            proj = getattr(block, "proj", None)
            if proj is None:
                continue
            if "qkv" in proj:
                sites.append(AttentionSite(module=block, value=proj["qkv"], value_slice=_values(dim), role=ROLE_BLOCK))
            elif "v" in proj:
                sites.append(AttentionSite(module=block, value=proj["v"], value_slice=None, role=ROLE_BLOCK))

        return sites

    def refiner_sites(self, dit: Any) -> list[AttentionSite]:
        dim = _moss_dim(dit) or MOSS_DIM
        blocks = getattr(getattr(dit, "text_embedder", None), "blocks", []) or []
        return [AttentionSite(module=block, value=block.qkv, value_slice=_values(dim), role=ROLE_REFINER) for block in blocks if getattr(block, "qkv", None) is not None]

    def wrap_attention(self, site: AttentionSite, original: Callable) -> Callable:
        """`Block.forward` / `TextBlock.forward` with the logit bias added to the `mask`.

        The bias covers the text keys and is zero over the image and the references;
        added to a mask that is already there (reForge's image strength), so both apply.
        The references' precompute (`kv_out` set: the sequence holds the references only)
        is left alone, so no row can land on a reference token.
        """
        sig = CallSignature(original)

        @wraps(original)
        def negpip_forward(*args, **kwargs):
            global _warned_mask

            if sig.get(args, kwargs, "kv_out") is not None:
                return original(*args, **kwargs)

            transformer_options = sig.get(args, kwargs, "transformer_options", {})

            with active(site, transformer_options) as bias:
                x = sig.get(args, kwargs, "x")
                if bias is not None and torch.is_tensor(x):
                    ref_kv = sig.get(args, kwargs, "ref_kv")
                    extra = int(ref_kv.shape[2]) if torch.is_tensor(ref_kv) and ref_kv.ndim >= 3 else 0
                    length = int(x.shape[1])
                    start = (transformer_options or {}).get(NEGPIP_TEXT_START_KEY) if isinstance(transformer_options, dict) else None
                    ours = attention_bias(int(x.shape[0]), length + extra, bias, False, like=x, within=length, start=start)

                    if ours is not None:
                        ours = ours.unsqueeze(1)  # (B, 1, 1, keys), the shape of the DiT's own mask
                        mask = sig.get(args, kwargs, "mask")
                        if mask is None:
                            args, kwargs = sig.replace(args, kwargs, "mask", ours)
                        elif torch.is_tensor(mask) and mask.shape[-1] == ours.shape[-1]:
                            args, kwargs = sig.replace(args, kwargs, "mask", mask + ours.to(mask.dtype))
                        elif not _warned_mask:
                            _warned_mask = True
                            logger.warning("NegPiP: MOSS-Image attention carries a mask of another shape, skipping the emphasis bias")

                return original(*args, **kwargs)

        return negpip_forward

    def force_pytorch_attention(self, dit: Any, enable: bool):
        """Nothing to force on reForge: every ComfyUI kernel takes a masked call to PyTorch attention."""


H3_PINNED_REASON = "NegPiP: the P-H3-Image text encoder replaces the first token of a MiniMax H3 prompt with its sink, so a weight on the prompt's first word cannot act; put the weighted word later in the prompt"

_live_bias: list = []
"""the bias of the H3 attention call in flight, innermost last (`H3Adapter.call_scope`)"""


def _h3_values(attn: Any) -> slice:
    """The value third of `qkv_proj`: `split(heads * head_dim)` hands `v` the last columns."""
    inner = int(attn.heads) * int(attn.head_dim)
    return slice(2 * inner, 3 * inner)


def _h3_attention_problem(attn: Any, where: str) -> str | None:
    if attn is None:
        return f"{where} has no attn"
    for name in ("qkv_proj", "heads", "head_dim"):
        if getattr(attn, name, None) is None:
            return f"{where}.attn has no {name}"
    return None


class H3Adapter(LerpEncode, ReforgeAdapter):
    """ComfyUI's MiniMax H3 Image: `MiniMaxH3Tokenizer` (or P-H3-Image's), `MiniMaxH3ImageModel`.

    Text: no chat template and nothing stripped: the prompt is tokenised as written
    (`MiniMaxH3Tokenizer.add_text`), and the conditioning is the whole stream, `(B, seq, 5120)`.
    Behind P-H3-Image's text encoder the connector replaces position 0 with a learned sink,
    so that row stays neutral, as on Forge Neo.  An image-to-image or edit prompt is
    tokenised after its pictures and is handed back (`tokenize` with images).

    DiT: one item per call, the packed sequence `[text | references | target]` flat as
    `(S, C)`, text first.  `Attention.forward(x, rope_freqs, transformer_options)` calls
    `optimized_attention(..., mask=None)` itself, so the bias goes in through a swap of that
    module-level name for the length of the hooked call (`call_scope`), which adds a mask
    to the call of the attention whose rows are parked and passes every other call through
    as it is, `preferred_attention` included.  The text refiner (`token_refiner`) gets the
    call's `transformer_options` on reForge, so it needs nothing else.
    """

    name = "MiniMax H3"
    family = "MiniMaxH3Image"
    text_first = True
    split_encode = False
    strips = False
    template = "{}"
    pinned_reason = H3_PINNED_REASON

    @property
    def has_connector(self) -> bool:
        clip = self.clip if self.clip is not None else getattr(getattr(self.model, "forge_objects", None), "clip", None)
        model = getattr(clip, "cond_stage_model", None)
        inner = getattr(model, getattr(model, "clip", ""), None)
        return hasattr(getattr(inner, "transformer", None), "text_connector")

    def pinned_positions(self) -> int:
        return 1 if self.has_connector else 0

    def engine_problem(self) -> str | None:
        problem = super().engine_problem()
        if problem is not None:
            return problem
        tokenizer = self.model.forge_objects.clip.tokenizer
        if not callable(getattr(type(tokenizer), "_vision_entry", None)):
            return "the tokenizer is not ComfyUI's MiniMaxH3Tokenizer"
        return None

    def inert_kwargs(self, kwargs: dict) -> bool:
        """`picture_label` and an empty `minimax_ref_items` do nothing without pictures."""
        return all(key in ("picture_label", "minimax_ref_items") and (key == "picture_label" or not value) for key, value in kwargs.items())

    # ----------------------------------------------------------------- DiT side -- #

    def dit_problem(self, dit: Any) -> str | None:
        blocks = getattr(dit, "blocks", None)
        if not blocks:
            return "the DiT has no blocks"
        for i, block in enumerate(blocks):
            problem = _h3_attention_problem(getattr(block, "attn", None), f"blocks[{i}]")
            if problem is not None:
                return problem

        refiners = getattr(getattr(dit, "token_refiner", None), "blocks", None)
        if refiners is None:
            return "the DiT has no token_refiner.blocks"
        for i, block in enumerate(refiners):
            problem = _h3_attention_problem(getattr(block, "attn", None), f"token_refiner.blocks[{i}]")
            if problem is not None:
                return problem

        module = sys.modules.get(type(dit).__module__)
        if not callable(getattr(module, "optimized_attention", None)):
            return "the DiT's module has no optimized_attention"
        return None

    def block_sites(self, dit: Any) -> list[AttentionSite]:
        return [AttentionSite(module=block.attn, value=block.attn.qkv_proj, value_slice=_h3_values(block.attn), role=ROLE_BLOCK) for block in getattr(dit, "blocks", None) or []]

    def refiner_sites(self, dit: Any) -> list[AttentionSite]:
        blocks = getattr(getattr(dit, "token_refiner", None), "blocks", None) or []
        return [AttentionSite(module=block.attn, value=block.attn.qkv_proj, value_slice=_h3_values(block.attn), role=ROLE_REFINER) for block in blocks]

    def wrap_attention(self, site: AttentionSite, original: Callable) -> Callable:
        """`Attention.forward` with the rows parked and the bias where the swap reads it."""
        sig = CallSignature(original)

        @wraps(original)
        def negpip_forward(*args, **kwargs):
            transformer_options = sig.get(args, kwargs, "transformer_options", {})

            with active(site, transformer_options) as bias:
                _live_bias.append(bias)
                try:
                    return original(*args, **kwargs)
                finally:
                    _live_bias.pop()

        return negpip_forward

    @contextmanager
    def call_scope(self, dit: Any):
        """`optimized_attention` of the DiT's module, with the parked bias as the mask."""
        module = sys.modules.get(type(dit).__module__)
        original = getattr(module, "optimized_attention", None)
        if original is None or getattr(original, "_negpip", False):
            yield
            return

        @wraps(original)
        def negpip_attention(q, k, v, heads, *args, mask=None, **kwargs):
            bias = _live_bias[-1] if _live_bias else None
            if bias is not None and mask is None:
                qt = q.peek() if hasattr(q, "peek") else q
                kt = k.peek() if hasattr(k, "peek") else k
                mask = attention_bias(int(qt.shape[0]), int(kt.shape[-2]), bias, True, like=qt)
            return original(q, k, v, heads, *args, mask=mask, **kwargs)

        negpip_attention._negpip = True
        module.optimized_attention = negpip_attention
        try:
            yield
        finally:
            module.optimized_attention = original

    def force_pytorch_attention(self, dit: Any, enable: bool):
        """Nothing to force on reForge: every ComfyUI kernel takes a masked call to PyTorch attention."""


IDEOGRAM_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

#   the 4.6 DiT drops the assistant's header with references (`ASSISTANT_PROMPT_TOKENS`)
IDEOGRAM_ASSISTANT_TOKENS = 3


class IdeogramAdapter(ReforgeAdapter):
    """ComfyUI's Ideogram 4 and 4.6: `Ideogram4Tokenizer` (or the Qwen3-VL one) and `Ideogram4Transformer2DModel`.

    Text: Qwen3-VL 8B reads the prompt as one user turn of the chat template, not stripped,
    and thirteen tapped layers are laid side by side per token, `(B, seq, 53248)`.  Nothing
    is cut from the conditioning, so the rows cover the whole turn and the template tokens
    stay neutral.  A line that already starts with `<|im_start|>`, and the JSON object a
    structured caption is, are data, as on Forge Neo and with MOSS-Image.  An unclaimed
    weight is the lerp towards the empty (pad) encoding, per token across all thirteen
    layers, as Forge Neo's Ideogram adapter does: ComfyUI's own `encode_token_weights` would
    index the layer axis with the token index on this output.

    DiT: single-stream over `[text | references | image]`, text first, 34 `layers`, no text
    refiner.  `Ideogram4Attention.forward(x, attn_mask, freqs_cis, transformer_options)` takes
    the mask as an argument (`None` unless the prompt was padded), so the bias goes in there.
    With references (4.6) the DiT drops the assistant's header, the last three context rows,
    and `rows_for_call` cuts the rows the same way.
    """

    name = "Ideogram 4"
    family = "Ideogram4"
    families = ("Ideogram4", "Ideogram46")
    text_first = True
    split_encode = False
    strips = False
    template = IDEOGRAM_TEMPLATE

    @classmethod
    def matches(cls, model: Any) -> bool:
        return family_name(model) in cls.families

    def bind(self, clip):
        super().bind(clip)
        if clip is not None:
            template = getattr(clip.tokenizer, "llama_template", None)
            self.template = template if isinstance(template, str) and template.count("{}") == 1 else IDEOGRAM_TEMPLATE

    def engine_problem(self) -> str | None:
        problem = super().engine_problem()
        if problem is not None:
            return problem
        template = getattr(self.model.forge_objects.clip.tokenizer, "llama_template", None)
        if not isinstance(template, str) or template.count("{}") != 1:
            return "the Ideogram 4 tokenizer has no llama_template"
        return None

    unescape = MossAdapter.unescape

    def split_verbatim(self, line: str) -> tuple[str | None, str]:
        """As MOSS-Image's, except that the tokenizer does not strip before it looks for chat markup."""
        text = self.unescape(line)
        if text.startswith(IM_START):
            return text, ""
        if text.strip().startswith(IM_START):
            return None, text
        return MossAdapter.split_verbatim(self, line)

    def encode_conds(self, encode: Callable, tokens: list, multipliers: list[float], weighting: Any) -> list:
        conds = encode(self.token_dict(tokens))
        if weighting.name in ("None", "Ignore") or all(m == 1.0 for m in multipliers):
            return conds

        import comfy.sd1_clip

        empty = comfy.sd1_clip.gen_empty_tokens(self.clip_model.special_tokens, len(tokens))
        blank = encode(self.token_dict(empty))[0][0]
        z = conds[0][0]
        if not (torch.is_tensor(z) and torch.is_tensor(blank) and z.shape == blank.shape and z.shape[1] == len(multipliers)):
            logger.warning("NegPiP: the Ideogram 4 empty encoding does not line up with the prompt; leaving the unclaimed weights out")
            return conds

        weight = torch.tensor(multipliers, dtype=z.dtype, device=z.device).reshape(1, -1, 1)
        return [[blank.to(z) + (z - blank.to(z)) * weight, conds[0][1]], *conds[1:]]

    # ----------------------------------------------------------------- DiT side -- #

    def dit_problem(self, dit: Any) -> str | None:
        layers = getattr(dit, "layers", None)
        if not layers:
            return "the DiT has no layers"
        for i, layer in enumerate(layers):
            attention = getattr(layer, "attention", None)
            if attention is None:
                return f"layers[{i}] has no attention"
            for name in ("qkv", "hidden_size"):
                if getattr(attention, name, None) is None:
                    return f"layers[{i}].attention has no {name}"
        return None

    def block_sites(self, dit: Any) -> list[AttentionSite]:
        sites = []
        for layer in getattr(dit, "layers", None) or []:
            attention = layer.attention
            sites.append(AttentionSite(module=attention, value=attention.qkv, value_slice=_values(int(attention.hidden_size)), role=ROLE_BLOCK))
        return sites

    def refiner_sites(self, dit: Any) -> list[AttentionSite]:
        return []

    def rows_for_call(self, dit: Any, context: Any, kwargs: dict, row: torch.Tensor) -> torch.Tensor:
        """The rows cut where `Ideogram4Transformer2DModel._forward` cuts the context."""
        tokens = int(getattr(sys.modules.get(type(dit).__module__), "ASSISTANT_PROMPT_TOKENS", IDEOGRAM_ASSISTANT_TOKENS))
        if not torch.is_tensor(context) or context.ndim < 2 or not 0 < tokens < int(context.shape[1]):
            return row
        if int(row.shape[1]) != int(context.shape[1]):
            return row
        if not kwargs.get("ref_latents") or getattr(dit, "ref_latent_proj", None) is None:
            return row
        return row[:, :-tokens]

    def wrap_attention(self, site: AttentionSite, original: Callable) -> Callable:
        """`Ideogram4Attention.forward` with the bias as `attn_mask`, or added to the padding mask."""
        sig = CallSignature(original)

        @wraps(original)
        def negpip_forward(*args, **kwargs):
            transformer_options = sig.get(args, kwargs, "transformer_options", {})

            with active(site, transformer_options) as bias:
                if bias is not None:
                    x = sig.get(args, kwargs, "x")
                    mask = sig.get(args, kwargs, "attn_mask")
                    if torch.is_tensor(x):
                        extra = attention_bias(int(x.shape[0]), int(x.shape[1]), bias, True, like=x)
                        if extra is not None:
                            extra = extra.unsqueeze(1)  # (B, 1, 1, keys)
                            args, kwargs = sig.replace(args, kwargs, "attn_mask", extra if mask is None else mask + extra.to(mask))

                return original(*args, **kwargs)

        return negpip_forward

    def force_pytorch_attention(self, dit: Any, enable: bool):
        """Nothing to force on reForge: every ComfyUI kernel takes a masked call to PyTorch attention."""


ADAPTERS: tuple[type[ReforgeAdapter], ...] = (Krea2Adapter, MossAdapter, H3Adapter, IdeogramAdapter)


def detect(model: Any) -> ReforgeAdapter | None:
    for adapter in ADAPTERS:
        if adapter.matches(model):
            return adapter(model)
    return None


__all__ = ["ADAPTERS", "H3Adapter", "IdeogramAdapter", "Krea2Adapter", "LerpEncode", "MossAdapter", "ReforgeAdapter", "detect", "family_name", "is_krea2_dit"]
