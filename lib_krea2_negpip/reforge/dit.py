"""
The DiT side on reForge: a `DIFFUSION_MODEL` wrapper on the batch's own `unet` clone.

The rows reach the diffusion model as keyword arguments (`c_negpip_mask`,
`c_negpip_bias`), batched with the conditioning by ComfyUI (`text.py`).  The wrapper takes
them off the call, puts them into a copy of the call's `transformer_options` under the
keys the shared site hooks read (`lib_krea2_negpip/dit.py`, `active`), installs those
hooks on the model that is actually running (`executor.class_obj`: the dynamic-VRAM copy,
a multi-GPU clone), runs the call, and takes the hooks off again in a `finally`.  Nothing
stays on ComfyUI's model between calls, so a generation that fails cannot leave a hook
behind for the next one, whatever model or extension it uses.

The wrapper goes on a clone of `p.sd_model.forge_objects.unet`, put back in its place in
`process_before_every_sampling` (`docs/extensions_contract.md`, *DiT hooks on the native
route*): the first pass and Hires. fix sample with it, and it is dropped with the batch.
The clone names NegPiP in `transformer_options["eager_reason"]`, since the hooks change
modules during the call, which a compiled graph would not see.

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

from typing import Any

import torch

from lib_krea2_negpip import NEGPIP_BIAS_KEY, NEGPIP_BIAS_OPTION_KEY, NEGPIP_MASK_KEY, NEGPIP_OPTION_KEY, NEGPIP_TEXT_START_KEY
from lib_krea2_negpip.dit import CallSignature, _hook_attention, selected_blocks

WRAPPER_KEY = "negpip"
EAGER_REASON = "NegPiP"
PATCHES_MARK = "negpip"


def make_wrapper(adapter: Any, *, block_start: int, block_end: int, block_stride: int, patch_refiners: bool, mean_reference: float = 1.0, **_ignored):
    """The `DIFFUSION_MODEL` wrapper for one batch's settings."""
    signatures: dict[Any, CallSignature] = {}

    def sites_of(dit: Any) -> list:
        blocks = adapter.block_sites(dit)
        sites = [blocks[i] for i in selected_blocks(len(blocks), block_start, block_end, block_stride)]
        if patch_refiners:
            sites.extend(adapter.refiner_sites(dit))
        return sites

    def negpip_diffusion_model(executor, *args, **kwargs):
        mask = kwargs.pop(NEGPIP_MASK_KEY, None)
        bias = kwargs.pop(NEGPIP_BIAS_KEY, None)

        if not torch.is_tensor(mask) and not torch.is_tensor(bias):
            return executor(*args, **kwargs)

        dit = executor.class_obj
        if adapter.dit_problem(dit) is not None:
            #   a model this batch was not resolved for (a refiner, a second expert)
            return executor(*args, **kwargs)

        function = getattr(executor.original, "__func__", executor.original)
        sig = signatures.get(function)
        if sig is None:
            sig = signatures[function] = CallSignature(executor.original)

        context = sig.get(args, kwargs, "context")
        options = dict(sig.get(args, kwargs, "transformer_options", None) or {})

        #   batched like the conditioning they ride with: (batch, seq, 1)
        if torch.is_tensor(mask):
            options[NEGPIP_OPTION_KEY] = adapter.rows_for_call(dit, context, kwargs, mask.reshape(mask.shape[0], -1, 1))
        if torch.is_tensor(bias):
            options[NEGPIP_BIAS_OPTION_KEY] = adapter.rows_for_call(dit, context, kwargs, bias.reshape(bias.shape[0], -1, 1))

        start = adapter.text_start(sig.get(args, kwargs, "x"), context, kwargs)
        if start is not None:
            options[NEGPIP_TEXT_START_KEY] = int(start)

        #   `--fast diffusion_graphs` captures a block as a CUDA graph and replays it while
        #   the weights match: the rows and the hooks of this call would be baked into the
        #   capture.  The DiTs record no graph while `patches` holds anything, and nothing
        #   reads this key
        options["patches"] = {**(options.get("patches") or {}), PATCHES_MARK: []}

        args, kwargs = sig.replace(args, kwargs, "transformer_options", options)

        sites = sites_of(dit)
        try:
            for site in sites:
                _hook_attention(adapter, site, mean_reference)
            with adapter.call_scope(dit):
                return executor(*args, **kwargs)
        finally:
            for site in sites:
                _hook_attention(adapter, site, remove=True)

    negpip_diffusion_model._negpip = True
    return negpip_diffusion_model


def hooked_unet(unet: Any, adapter: Any, options: dict) -> Any:
    """A clone of `unet` with the NegPiP wrapper, to put in `forge_objects.unet`."""
    from comfy.patcher_extension import WrappersMP

    clone = unet.clone()
    clone.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    clone.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_wrapper(adapter, **options))
    transformer_options = clone.model_options.setdefault("transformer_options", {})
    if not transformer_options.get("eager_reason"):
        #   another extension's reason already runs the model eager, and names itself
        transformer_options["eager_reason"] = EAGER_REASON
    return clone


__all__ = ["EAGER_REASON", "PATCHES_MARK", "WRAPPER_KEY", "hooked_unet", "make_wrapper"]
