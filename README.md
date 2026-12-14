# NegPiP for Krea 2, MOSS-Image, MiniMax H3 and Ideogram 4

An extension for **Forge Neo** and **reForge** that lets you put negative prompting *inside* your prompt, for **Krea 2**, **MOSS-Image**, **MiniMax H3** and **Ideogram 4**.

Give a word a negative weight and the model removes it instead of emphasising it:

```text
a portrait photo, cinematic lighting, (blurry:-1.0), (plastic skin:-1.0)
```

The negative prompt pushes the whole image away from a concept. A negative weight cancels the word *where the model reads it*, and leaves the rest of your prompt alone. That makes it good for removing one specific thing, such as a texture, a lighting style or an object the model keeps adding, without the rest of the image drifting.

It works in either field:

- `(blurry:-1.0)` in the **positive** prompt removes the concept.
- `(aqua hair:-1.0)` in the **negative** prompt *enforces* it instead, as a double negative.

For SD1, SDXL and Anima, use [sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) instead. The two can be installed side by side; each one ignores the models it does not handle.

## Install

**Forge Neo:** Extensions → Install from URL, and paste:

```text
https://github.com/aoleg/neo-krea2-negpip
```

Or clone it into the `extensions` folder and restart:

```bash
git clone https://github.com/aoleg/neo-krea2-negpip
```

You need Forge Neo from 2026-09-30 or later. On an older Forge Neo, update Forge, or check out commit `8e283b1` of this extension.

**reForge:** install it the same way, into reForge's `extensions` folder. It works with reForge's native backend, which supports these models itself.

No extra dependencies on either.

| Model | Forge Neo | reForge |
| --- | --- | --- |
| Krea 2 | built in | built in |
| MOSS-Image | built in (or the [moss-image-forge-neo](https://github.com/eduardoabreu81/moss-image-forge-neo) extension) | built in |
| MiniMax-H3-Image, P-H3-Image | through [pruna-P-H3-Image-forge-neo](https://github.com/aoleg/pruna-P-H3-Image-forge-neo) | MiniMax-H3-Image only, built in |
| Ideogram 4, Ideogram 4.6 dev | through [forge-neo-ideogram](https://github.com/aoleg/forge-neo-ideogram) | built in |

## Quick start

1. Load a Krea 2, MOSS-Image, MiniMax H3 or Ideogram 4 checkpoint.
2. Open the **NegPiP (DiT)** panel and tick **Enable**.
3. Put a negative weight in either prompt and generate.

The console confirms it, with the number of tokens affected:

```text
NegPiP Enable (Positive: 3)
```

It does nothing unless a prompt has a weight in it, so you can leave it on all the time. You will want to: without it, these models read `(word:1.2)` as plain text, brackets and number included, and may even paint it into the image.

## What the weights do

| Weight | What happens to that word |
| --- | --- |
| `(word:-2.0)` | Removed hard. Try it when `-1.0` is not enough; it can start to pull the image around. |
| `(word:-1.0)` | The usual setting. The model actively steers away from the word. |
| `(word:-0.5)` | A gentle push away. Good when `-1.0` overcorrects. |
| `(word:0)` | Deleted without pushing away. Useful for a word the sentence needs but you do not want drawn. Needs **Handle de-emphasis too**. |
| `(word:1.0)` | Normal. |
| `(word:1.5)`, `(word:2.0)` | More of the word. |

Without **Handle de-emphasis too**, a weight like `(word:0.8)` gets ordinary emphasis, the kind Forge applied before.

Start at `-1.0`. If the thing is still there, go further negative; if the image starts to look distorted or fixated on the opposite, come back up. Phrases work too: `(plastic looking skin:-1.0)` affects all three words.

Negate what is actually in the image. A negative weight on something that was never there still changes the image, just not where you were looking.

## What it looks like

All on Krea 2, seed 42, Krea 2 Raw int8 with the Turbo LoRA at 0.6, 12 steps, CFG 1, Settings → *Emphasis* `No norm`. Only what the caption says changes between panels.

### Removing something the model adds on its own

```text
a cute cat sitting on a sofa in a living room
a cute cat sitting on a sofa in a living room (pillows:-1.0)
```

![the plain prompt, and the same prompt with (pillows:-1.0)](scr/suppression.webp)

The prompt never asks for pillows, but the model puts them on every sofa. You cannot remove them by leaving the word out, because it was never in. `(pillows:-1.0)` takes them out and keeps the room. The cat changes breed and the lamp goes: flipping one word lets the model redraw a little of what was near it.

### Two ways to emphasise

```text
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

![no weight, extension off, ordinary emphasis, value emphasis, attention emphasis, both levers](scr/emphasis-levers.webp)

Top row: no weight at all; the extension off, where the model paints `(Blue Theme:2.0)` on the wall; and ordinary emphasis, which barely changes anything on these models. Bottom row: **Amplify emphasis in values**, **Handle emphasis in attention** (gain `2.0`), and both. The share of clearly blue pixels goes from 19% with no weight to 39% with values, 71% with attention and 84% with both.

### The attention lever keeps scaling

```text
a cute cat sitting on a sofa in a living room, red theme, blue theme   /   (blue theme:1.5)   /   2   /   3
```

![values and attention at gain 1.0, each from no weight through 1.5, 2 and 3](scr/emphasis-ladders.webp)

Top row values, bottom row attention, both at the default gain. Both jump at `1.5`. After that, values levels off (35%, 39%, 42% blue) while attention keeps going (36%, 43%, 71%). Values is the default because it costs no speed; switch on attention when you want stronger emphasis.

### The size of a negative weight matters

```text
a portrait photo of a woman in bikini on a beach, (watermark:-0.5)   /   -1   /   -2
```

![a negative weight at three magnitudes](scr/negative-magnitude.webp)

There is no watermark here to remove, so this shows something else: the weight is a dial, not a switch. The face and pose stay, and the background moves further with the weight: open sea at `-0.5`, rocks at `-1`, a city at `-2`.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| Value strength | `1.0` | Scales every negative weight at once, and **Amplify emphasis in values** with them. Turn it up to make them all bite harder without editing the prompt; `0` turns them off. |
| Reference the prompt mean | `1.0` | Keeps a negative weight from flattening the image. At `0.0` (how NegPiP always worked) the image loses some contrast along with the word. Set `0.0` only to reproduce old images. |
| Handle de-emphasis too | off | Makes weights between `0` and `1`, like `(word:0.7)`, actually fade the word, and `(word:0)` delete it. Off by default because `(word:0.8)` is common in ordinary prompts and this changes what they produce. |
| Amplify emphasis in values | on | Weights above `1` make the word count more, with no speed cost. The effect levels off quickly. |
| Handle emphasis in attention | off | Weights above `1` make the image pay more attention to the word. Much stronger than values and keeps scaling, but sampling is about 1.4x slower while such a weight is in the prompt, because it needs plain attention instead of the fast kernels. |
| Emphasis gain | `1.0` | How strong the attention lever is. It grows fast: if an emphasised word takes over the image, lower this first. |
| Encode the prompt in one pass | on | Keeps a weighted prompt one sentence for the text encoder. Off, Krea 2 reads each weighted piece separately with its own copy of the template, which dilutes your prompt and softens the image. Only switch it off to reproduce old images. MOSS-Image, MiniMax H3 and Ideogram 4 always use one pass. |

### Advanced

| Setting | Default | What it does |
| --- | --- | --- |
| Also act inside the text refiners | off | Applies the effect one stage earlier, in the text blocks before the image reads the prompt. Stronger and harder to steer; try it when a stubborn concept survives everything else. Ideogram 4 has no such blocks. |
| First block / Last block | `0` / `49` | Which blocks of the model are affected: 28 on Krea 2, 42 on MOSS-Image, 50 on MiniMax H3, 34 on Ideogram 4. The default covers all of them. Early blocks mostly shape the layout, late ones texture and detail, so late blocks alone can remove a *look* and keep the composition. Not on Ideogram 4, where blocks outside the range read the word as ordinary text (see [Ideogram 4](#ideogram-4)). |
| Block stride | `1` | Act in every Nth block only. A way to soften the effect while keeping it spread over the whole model. |

All settings are saved in the image's generation parameters and paste back from them. Images made with older versions paste back with the settings they were made with, so they reproduce.

## Notes per model

### Krea 2

- With reference images, Forge encodes the positive prompt itself, so its weights are read as text, and the console says so once. The negative prompt keeps its weights.

### MOSS-Image

- **Layout prompts pass through untouched.** A JSON layout, written by hand, by Forge's **JSON Builder** or by [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo), is data: its `[...]` boxes are not read as weights. Text *after* the layout is a normal prompt, so a weight in the JSON Builder's **Extra** field works. A weight inside a caption does not.
- **Reference images (Edit):** the positive prompt's weights are read as text, with one console warning, as on Krea 2.
- `BREAK` is a plain word on this model.
- Skip Layer Guidance keeps working.

### MiniMax H3

- **With P-H3-Image's text encoder, a weight on the very first word cannot work**, because that encoder replaces the first token of every prompt. The console says so once. Put the weighted word later: `a photo of a cat, (watermark:-1.0)` works, `(watermark:-1.0), a photo of a cat` does not.
- **Edits and Blank reference:** prompts encoded together with pictures are read as text, with one console warning. Text-to-image and standard img2img work.
- LoRAs on the INT8 checkpoint work with it.

### Ideogram 4

- **On Ideogram 4.6 dev this is the only negative prompting there is.** It runs at CFG 1, where the negative prompt is skipped entirely. A negative weight in the positive prompt still works.
- **Structured captions pass through untouched.** A prompt that is one of Ideogram's JSON captions, or a raw chat turn (`<|im_start|>user ...`), is data. Text after the caption is a normal prompt and its weights work.
- **Reference images work**, because they do not go through the text encoder. A negative weight removes what the *prompt* brings; it will not remove something that is in the picture you are editing.
- **Magic Prompt** rewrites the prompt first, so weights may not survive it.
- **Keep the block range at its default.** Blocks outside the range read the weighted word as normal text, so with only early or only late blocks, `(grainy, film grain:-1.0)` came out as grainy as writing "grainy, film grain". In one test, blocks 9–16 alone removed about two thirds as much grain as all blocks while keeping the composition closer.

## On reForge

- Supported: Krea 2, MOSS-Image, MiniMax-H3-Image, Ideogram 4 and 4.6. Not supported: the MiniMax H3 video models, and P-H3-Image, which reForge currently loads as the video model.
- A weighted batch shows `Text route: weighted` in its generation parameters. reForge normally sends these models' prompts as plain text; the extension switches that for the batch and puts it back afterwards, also if the generation fails or is interrupted.
- MOSS-Image edits and MiniMax H3 Image edits: prompts encoded together with pictures are read as text, with one console warning.
- With `torch.compile` or `--fast diffusion_graphs`, a batch with weights runs without them. Batches without weights keep them.

Tested on a GPU on reForge with Krea 2 turbo, MOSS-Image, MiniMax-H3-Image and Ideogram 4.6: no weights gives the exact same image as the extension off, `(cat:-1.0)` and `(beard:-1.0)` remove the cat and the beard, and the next image without the extension is again identical, so nothing is left behind.

## Troubleshooting

**Nothing seems to happen.**

- **Check the console.** No `NegPiP Enable` line means it did not engage.
- **Is the weight between `0` and `1`?** Those are only handled with **Handle de-emphasis too** on.
- **Check Settings → *Emphasis*.** At `None`, weights are not parsed at all and the extension stands down with a warning.
- **Is it one of the supported models?** It does nothing on others.
- **Pictures in the prompt?** Edits on Krea 2, MOSS-Image and MiniMax H3, and MiniMax H3's Blank reference, read the weights as text. The console says so.
- **A layout or caption prompt?** Weights inside the JSON are not read; put them after it.
- **A `NegPiP stands down on ...` line** means the model did not look the way the extension expects, usually after an update to Forge or to the model's extension. The line says what was missing. Generation goes on without NegPiP.

**A negative weight softens the whole image.** Check that **Encode the prompt in one pass** is on and **Reference the prompt mean** is `1.0`. Both are the defaults; an old image you are comparing against may have been made with them off. Its generation parameters say.

## Good to know

- **Hires. fix** is covered: weights in the hires prompt count too.
- Changing a setting re-encodes the prompt on the next image. Repeat batches at the same settings do not.
- No files of Forge or reForge are changed. The extension's hooks pass everything through untouched when it is off.
- The panel used to be called *NegPiP (Krea 2)*. Saved defaults in `ui-config.json` still apply. Custom CSS or scripts that use the old element ids need the new ones, such as `script_txt2img_negpip_dit_enable`.

## How it works

See [HOW-IT-WORKS.md](HOW-IT-WORKS.md) for how the weights reach each model, why it is built the way it is, and how it is tested.

## Credits

- [hako-mikan](https://github.com/hako-mikan/sd-webui-negpip) — NegPiP itself.
- [blue-pen5805](https://github.com/blue-pen5805/ComfyUI-krea2-negpip) — the Krea 2 ComfyUI node this is a port of.
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) — Forge Neo, and the [sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) port that mapped out how NegPiP fits into it.
- [flyfront](https://github.com/flyfront/sd-forge-negpip) — the per-segment one-pass tokenizer this uses as a fallback, the case for value-side emphasis, and the first NegPiP for MOSS-Image.
- [eduardoabreu81](https://github.com/eduardoabreu81/moss-image-forge-neo) — MOSS-Image for Forge Neo before Forge had it.

## License

AGPL-3.0, inherited from the projects above. See [LICENSE](LICENSE).
