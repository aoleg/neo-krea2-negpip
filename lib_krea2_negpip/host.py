"""
Which WebUI this runs in, decided once at import, and the few services the shared code
takes from it.

Forge Neo has a top-level `backend` package (its own diffusion engines, text engines and
DiTs); reForge has none — its models are ComfyUI's (`comfy/`), driven from
`modules_forge` — and its extension contract documents the missing package as the way to
tell the two apart.  So `import backend` succeeding means Forge Neo.

The shared modules (`prompts.py`, `text.py`, `dit.py`, `adapters.py`) import nothing from
either host at module level; what they need of one goes through here:

* the prompt parser — Neo's `backend.text_processing.parsing`, reForge's A1111
  `modules.prompt_parser` (which also knows `(word:x3)` copies);
* the emphasis classes behind Settings → *Emphasis* — Neo's are callables
  `weighting(z, multipliers)`, reForge's are A1111's, which set `z` and `multipliers` on
  the instance and call `after_transformers()`.  `emphasis_option()` hands back one call
  shape for both.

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

import importlib.util

NEO: bool = importlib.util.find_spec("backend") is not None
"""Forge Neo: there is a top-level `backend` package"""

REFORGE: bool = not NEO and importlib.util.find_spec("modules_forge.prompt_route") is not None
"""reForge: no `backend`, and the native-route prompt router is there"""

NAME = "Forge Neo" if NEO else "reForge" if REFORGE else "unknown"


def _reforge_logger():
    """A `NegPiP` logger set up the way Forge Neo sets up its `processing` logger.

    reForge configures the root logger only when `--loglevel` (or `SD_WEBUI_LOG_LEVEL`)
    is given; otherwise an INFO line such as `NegPiP Enable (Positive: 1)` would be
    dropped.  So the logger has its own handler, prints the message alone, does not
    propagate, and runs at `--loglevel` or INFO, as on Forge Neo.  The handler goes
    through reForge's tqdm-aware handler when there is one, so a line does not break a
    progress bar.
    """
    import logging
    import os

    logger = logging.getLogger("NegPiP")
    if logger.handlers:
        return logger

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    try:
        from modules.logging_config import TqdmLoggingHandler
    except ImportError:
        TqdmLoggingHandler = None
    if TqdmLoggingHandler is not None:
        handler = TqdmLoggingHandler(handler)
        handler.setFormatter(logging.Formatter("%(message)s"))

    try:
        from modules.shared import cmd_opts

        level = getattr(cmd_opts, "loglevel", None)
    except ImportError:
        level = None
    level = level or os.environ.get("SD_WEBUI_LOG_LEVEL") or "INFO"

    logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(getattr(logging, str(level).upper(), None) or logging.INFO)
    return logger


def __getattr__(name: str):
    """`logger`, looked up on first use: Forge Neo's `modules.processing.logger` itself, and
    on reForge, whose `modules.processing` has none, a `NegPiP` logger under the root
    logger the webui configures."""
    if name == "logger":
        if NEO:
            from modules.processing import logger
        else:
            logger = _reforge_logger()

        globals()["logger"] = logger
        return logger

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def parse_prompt_attention(line: str, emphasis_name: str) -> list:
    """`[[text, weight], ...]` the way the host parses prompt weights.

    Emphasis `None` means "parentheses are literal" on both: the whole line, weight `1.0`.
    """
    if NEO:
        from backend.text_processing import parsing

        return parsing.parse_prompt_attention(line, emphasis_name)

    if emphasis_name == "None":
        return [[line, 1.0]]

    from modules import prompt_parser

    return prompt_parser.parse_prompt_attention(line)


def uses_emphasis(line: str) -> bool:
    """Whether the line carries any weight, as the host counts it for its `Emphasis` infotext."""
    if NEO:
        from backend.text_processing import emphasis

        return emphasis.uses_emphasis(line)

    return any(weight != 1.0 for _, weight in parse_prompt_attention(line, "Original"))


class _A1111Emphasis:
    """An A1111 `sd_emphasis` class behind Neo's `weighting(z, multipliers)` call shape."""

    def __init__(self, cls):
        self.cls = cls
        self.name = cls.name

    def __call__(self, z, multipliers):
        weighting = self.cls()
        weighting.z = z
        weighting.multipliers = multipliers
        weighting.after_transformers()
        return weighting.z


def emphasis_option():
    """The emphasis selected in Settings, as a callable `weighting(z, multipliers)` with a `name`."""
    from modules.shared import opts

    if NEO:
        from backend.text_processing import emphasis

        return emphasis.get_current_option(opts.emphasis)()

    from modules import sd_emphasis

    return _A1111Emphasis(sd_emphasis.get_current_option(opts.emphasis))


def emphasis_name() -> str:
    """The name of the emphasis selected in Settings."""
    return emphasis_option().name


__all__ = ["NAME", "NEO", "REFORGE", "emphasis_name", "emphasis_option", "parse_prompt_attention", "uses_emphasis"]
