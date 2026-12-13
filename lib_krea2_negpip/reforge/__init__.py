"""
NegPiP on reForge: ComfyUI's models behind reForge's native sampling route.

Forge Neo hands the extension its own diffusion engines, text engines and DiTs, and the
extension patches them for as long as it is on.  reForge has none of those: the models are
ComfyUI's (`comfy/ldm/...`, `comfy/text_encoders/...`), the prompt reaches them through
`modules_forge.prompt_route`, and the documented way in for an extension is a per-batch
clone (`docs/extensions_contract.md`, *DiT hooks on the native route*).  So the same two
halves land differently:

* `text.py` — a stand-in for the batch's `forge_objects.clip` whose `tokenize` and
  `encode_from_tokens_scheduled` build the weighted token stream with the shared
  tokenizing (`lib_krea2_negpip/text.py`) and hang the two per-token rows on the
  conditioning as `model_conds`, which ComfyUI passes to the diffusion model as keyword
  arguments, batched with the conditioning;
* `dit.py` — a `DIFFUSION_MODEL` wrapper on a clone of the batch's `unet` that takes the
  rows back off the call and installs the shared site hooks (`lib_krea2_negpip/dit.py`)
  on the running model for the duration of that one call;
* `route.py` — the text route switch the owner chose: reForge's Krea 2 and MOSS-Image
  take the prompt `literal`, so prompt editing and `AND` would never be scheduled; while
  NegPiP acts on a batch the route is `weighted` inside `native_pipeline.conds`, and only
  there, and always put back.

`adapters.py` holds what differs between the ComfyUI models.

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
