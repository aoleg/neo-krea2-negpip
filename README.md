# NegPiP for Krea 2, MOSS-Image, MiniMax H3 and Ideogram 4

A **Forge Neo** extension that lets you put negative prompting *inside* your prompt, for **Krea 2**, **MOSS-Image**, **MiniMax H3** (MiniMax-H3-Image, P-H3-Image) and **Ideogram 4** (Ideogram 4, Ideogram 4.6 dev).

Give a word a negative weight and the model subtracts it instead of emphasising it:

```text
a portrait photo, cinematic lighting, (blurry:-1.0), (plastic skin:-1.0)
```

The negative prompt field pushes the whole image away from a concept after the fact. A negative weight works in the opposite direction — the word is cancelled *where the model reads it*, in place, without touching anything else you asked for. In practice that means you can suppress something specific — a texture, a lighting style, a look you keep getting by accident — without the rest of the image drifting the way a heavy negative prompt makes it drift.

It works in either field:

- `(blurry:-1.0)` in the **positive** prompt removes the concept
- `(aqua hair:-1.0)` in the **negative** prompt *enforces* it instead — a double negative

> [!NOTE]
> Also runs on reForge; see [reForge](#reforge).
>
> **Krea 2, MOSS-Image, MiniMax H3 and Ideogram 4 only.** For SD1, SDXL and Anima use [sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip). The two can be installed side by side; each stands down for models it does not handle. MOSS-Image works on Forge Neo's own support (since 2026-10-21) and on the older [moss-image-forge-neo](https://github.com/eduardoabreu81/moss-image-forge-neo) extension (0.1.x) alike; whichever loaded the model is detected. See [MOSS-Image](#moss-image) for what differs there. MiniMax H3 comes through the [pruna-P-H3-Image-forge-neo](https://github.com/aoleg/pruna-P-H3-Image-forge-neo) extension, with either text encoder it accepts; see [MiniMax H3](#minimax-h3). Ideogram 4 and Ideogram 4.6 dev come through the [forge-neo-ideogram](https://github.com/aoleg/forge-neo-ideogram) extension; see [Ideogram 4](#ideogram-4).

## Install

Extensions → Install from URL:

```text
https://github.com/aoleg/neo-krea2-negpip
```

Or clone into your Forge Neo `extensions` directory and restart:

```bash
git clone https://github.com/aoleg/neo-krea2-negpip
```

No extra dependencies.

Needs Forge Neo from 2026-09-30 (commit `21886f41`, which rewrote the text encoders) or later. On an older Forge Neo, update Forge, or check out commit `8e283b1` of this extension.

The panel is titled *NegPiP (DiT)*. It used to be *NegPiP (Krea 2)*, then *NegPiP (Krea 2 / MOSS-Image)*. Defaults you saved in `ui-config.json` (for example *Enable* on) are kept: they are stored under the script's file name and each control's label, not under the title. The element ids of the panel's controls follow the title, so a custom CSS or script rule that names an old id needs the new one, such as `script_txt2img_negpip_dit_enable`.

## Quick start

1. Load a Krea 2, MOSS-Image, MiniMax H3 or Ideogram 4 checkpoint.
2. Open the **NegPiP (DiT)** panel and tick it on.
3. Put a negative weight in either prompt field and generate.

The console confirms it took effect, with the number of words affected:

```text
NegPiP Enable (Positive: 3)
```

Nothing happens unless a prompt contains a weight, so it is safe to leave switched on all the time. On current Forge Neo you want it on for any weighted prompt on any of these models: since 2026-09-30 Forge reads `(word:1.2)` on Krea 2 as literal text, brackets included, MOSS-Image, MiniMax H3 and Ideogram 4 have always done the same, and this extension is what turns it back into a weight.

## What it looks like

Everything below is Krea 2. The mechanism is the same on MOSS-Image, but no sheets have been made for it yet; see [MOSS-Image](#moss-image) for what to expect there.

Everything below is one seed (42) on a Krea 2 int8 checkpoint with the Turbo LoRA at 0.6, Euler a, 12 steps, CFG 1, 1536×1536, Emphasis set to *No norm*. Nothing changes between the panels of a sheet except what the caption says.

### Suppression

```text
a cute cat sitting on a sofa in a living room
a cute cat sitting on a sofa in a living room (pillows:-1.0)
```

![the plain prompt, and the same prompt with (pillows:-1.0)](scr/suppression.webp)

The prompt never asks for pillows; the model puts two on every sofa it draws anyway. That is exactly what a negative weight is for — something the model brings unbidden, which you cannot remove by leaving it out of the prompt because it was never in the prompt. `(pillows:-1.0)` takes them out and leaves the room a room: sofa, plant, cat, same framing. The cat changes breed and the lamp goes, and that is the honest cost — one word flipped, and the model resamples some of what sat near it. Pick a word for what you see, not for what you fear: `pillows` worked here because pillows were there.

### The two emphasis levers

```text
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

![no weight, extension off, ordinary emphasis, value emphasis, attention emphasis, both levers](scr/emphasis-levers.webp)

Top left is the prompt with no weight at all — `red theme, blue theme`. With one-pass encoding on, that is the exact conditioning every lever run starts from, so the lever is the only thing that differs. Top middle is the extension switched off: since 2026-09-30 Forge Neo gives Krea 2 the brackets as text (see [Good to know](#good-to-know)), and the model paints `(Blue Theme:2.0)` on the wall. Top right is the extension on with its levers off: ordinary emphasis, which scales the text embedding by 2, the way Forge did before. Bottom row: **Amplify emphasis in values**, **Handle emphasis in attention** at gain `2.0` (the default is now `1.0`, see the ladders below), and both at once.

Blue-dominant pixels (blue above both red and green by more than 10): 19% with no weight, 2% with the extension off, 19% ordinary emphasis, 39% values, 71% attention, 84% both. Ordinary emphasis is all but inert: the cushions shift, the room does not, because Krea 2's text stack normalises a scaled embedding back out, which is the problem both levers exist to get around. The value lever doubles the blue share and splits the room down the middle. The attention lever is the strong one: walls, rug and half the sofa go blue, and red keeps a lamp, a picture and the other half. Both together leave red little more than the accents.

Krea 2 Raw (int8) with the Turbo LoRA at `0.6`, seed 42, 1024×1024, 12 steps, Euler a, Beta, CFG 1, Settings → *Emphasis* `No norm`. The same settings are used in the ladders below.

### Only the attention lever keeps scaling

```text
a cute cat sitting on a sofa in a living room, red theme, blue theme   /   (blue theme:1.5)   /   2   /   3
```

![values and attention at gain 1.0, each from no weight through 1.5, 2 and 3](scr/emphasis-ladders.webp)

Top row **Amplify emphasis in values**, bottom row **Handle emphasis in attention** at gain `1.0`, the default. Both rows jump at `1.5`, from a cat on a sofa to a whole room split red and blue, and the two `1.5` images are nearly the same picture: on this seed any early push towards blue flips the layout, so the first step is mostly that flip. After it the rows part. Values barely moves, 35%, 39%, 42% blue-dominant, and `3` re-frames the room rather than turning it blue. Attention keeps going, 36%, 43%, 71%, and `3` takes the walls and the rug. Ordinary emphasis, for comparison, stays at 18-19% all the way to `3`.

The value factor is linear inside attention (`(word:2.0)` really does double what the word contributes there), but the image's response to it is not: what the word contributes is a small part of each block's output, and every block normalises again. The logit bias changes how much of the attention the word *captures*, which compounds over the blocks instead. That is why **Handle emphasis in attention** is on by default and **Amplify emphasis in values** is not.

One check that costs nothing: the attention lever depends only on `gain × (weight - 1)`. `(blue theme:2)` at gain `1.0` and `(blue theme:1.5)` at gain `2.0` are pixel-identical, and so are `3` at `1.0` and `2` at `2.0`.

### Magnitude reaches the image

```text
a portrait photo of a woman in bikini on a beach, (watermark:-0.5)   /   -1   /   -2
```

![a negative weight at three magnitudes](scr/negative-magnitude.webp)

There is no watermark in any of these to remove, which makes it a clean test of something else: whether the size of a negative weight matters on Krea 2, or only its sign. It matters. The face and the pose hold, and the background walks away with the weight — open sea at `-0.5`, rocks at `-1`, a city at `-2`. Two lessons in one sheet. The weight is a dial, not a switch. And a negative weight on a word the image never contained is not free: it still moves the image, just not where you were looking. Negate what is actually there.

## What the numbers mean

With the default settings, the weight you type is the strength of the subtraction:

| Weight | What happens to that word |
| --- | --- |
| `(word:-2.0)` | Subtracted hard. Use when `-1.0` was not enough; can start pulling the image around it. |
| `(word:-1.0)` | The classic setting. The word's contribution is inverted — the model actively steers away from it. |
| `(word:-0.5)` | A gentle push away. Good when `-1.0` overcorrects into something else. |
| `(word:0)` † | The word is simply deleted from the image, without pushing away from it. Useful for a word the sentence needs in order to read naturally, but which you do not want rendered. |
| `(word:1.0)` | Normal. No effect. |
| `(word:2.0)` ‡ | The word contributes twice as much to everything that attends to it, the negative scale continued upwards: `1.5` is one and a half times, `3.0` three times. |

† Weights from `0` up to `1` — including `(word:0)` itself — are only handled once **Handle de-emphasis too** is switched on. Left off, they get ordinary de-emphasis, which the extension applies the way Forge did before 2026-09-30.

‡ Weights above `1` are handled by **Amplify emphasis in values** (on by default) or by **Handle emphasis in attention**, which instead multiplies the word's share of attention by e^(gain × (weight - 1)) and scales further, but is off by default since 2026-10-24 because it forces plain SDPA attention for the whole model, about 1.4x slower. With both off they get ordinary emphasis, which Krea 2 normalises away almost completely — see [the ladders above](#only-the-attention-lever-keeps-scaling).

Start at `-1.0`. If the thing is still there, go further negative; if the image starts looking distorted or fixated on the opposite, come back up.

Multi-word phrases work: `(plastic looking skin:-1.0)` affects all three words.

## Settings

### Value strength

**What it does:** scales every negative weight in the prompt at once. At `1.0` the weight you typed is used as-is, which is what the table above describes.

**What you'll see:** turning it up makes every negative weight bite harder without editing the prompt — the quickest way to test whether a prompt needs more suppression. Turning it down softens all of them together. At `0.0` negative weights do nothing; other weights still get ordinary emphasis.

Prefer editing individual weights once you know which word needs it; this is the global dial for when *everything* is too weak or too strong.

### Reference the prompt mean

**What it does:** decides what a negative weight subtracts the word *from*. At `0.0` — the way NegPiP has always worked — the word's contribution is flipped about zero. At `1.0` it is flipped about the average of the other words in your prompt.

**What you'll see:** at `0.0` the image keeps its fine texture but loses mid-scale contrast — the broad light-and-shade that makes a photo look modelled rather than flat. Flipping about zero subtracts a slice of "there is a prompt here" along with the word, the same slice whatever word you negated. Flipping about the prompt mean inverts only the part that identifies the word, and suppresses it exactly as hard. Measured on a fixed seed with one-pass encoding on, `0.0` holds 35-74% of the unweighted image's power across the middle of the frequency range where `1.0` holds 82-94%.

**Defaults to `1.0`.** Set it to `0.0` to reproduce images made before this setting existed, or to compare the two on a fixed seed. If you are chasing softening specifically, look at **Encode the prompt in one pass** first — it is much the bigger effect.

### Handle de-emphasis too

**What it does:** takes over ordinary de-emphasis — weights between `0` and `1`, like `(word:0.7)` — instead of leaving it to ordinary emphasis.

**What you'll see:** de-emphasis becomes considerably more effective. Ordinary emphasis scales the text embedding, and Krea 2's text encoder largely normalises that back out, so `(word:0.7)` often does very little. Handled here, it genuinely fades the word out, on the same continuum as the table above — and `(word:0)` becomes a clean deletion.

**Off by default** because `(word:0.8)` is common in ordinary prompts and this noticeably changes what those prompts produce. Turn it on if de-emphasis has felt like it does nothing.

### Handle emphasis in attention

**What it does:** takes over emphasis — weights above `1`, like `(word:1.5)` — and applies it by making the image pay more attention to that word, rather than by scaling the text embedding.

**What you'll see:** emphasis that actually works. The usual kind runs into the same normalisation problem as de-emphasis above, which is why `(word:1.4)` on Krea 2 often looks much like `(word:1.0)`. Handled here, the emphasised word visibly takes over more of the image.

**Off by default since 2026-10-24.** The bias needs an attention backend that takes an additive mask, so while a prompt has a weight above `1` every attention in the model runs on plain PyTorch SDPA instead of sage or flash, which measured about 1.4x slower sampling. It was on by default before that; switch it on when the value lever's flatter response is not enough, and the console says when it is in force. Images paste back with whatever they recorded: a NegPiP image with no `emphasis` line was made with it off.

### Emphasis gain

**What it does:** how much a weight above `1` is worth, for the setting above.

**What you'll see:** the effect grows very quickly — going from `2.0` to `4.0` is far more than twice as strong, and it compounds through the model. If an emphasised word starts dominating the image, smearing, or crowding out everything else in the prompt, lower this before lowering your prompt weights. Defaults to `1.0`; it used to be `2.0`, which at `(word:3)` turns the whole frame.

### Amplify emphasis in values

**What it does:** takes over emphasis — weights above `1` — and applies it with the same lever a negative weight uses, continued upwards: `(word:2.0)` makes the word contribute twice as much to every part of the image that attends to it, `(word:-1.0)` makes it contribute the opposite, and `(word:1.0)` sits in between. **Value strength** scales this the same way it scales negative weights.

**What you'll see:** emphasis in the same currency as suppression, and much flatter than the attention lever: the factor is linear inside attention, but the image's response levels off quickly — see [the ladders above](#only-the-attention-lever-keeps-scaling). It costs nothing in speed on any attention backend. Switching it on next to the attention lever adds to it (84% blue-dominant against 71% for attention alone at gain `2.0` in [the sheet above](#the-two-emphasis-levers)).

**On by default since 2026-10-24**, taking over from the attention lever as the default way weights above `1` are applied, because it costs nothing in speed on any attention backend. Images made before carry no `value emphasis` line and paste back with it off.

### Encode the prompt in one pass

**What it does:** keeps a weighted prompt one sentence. With the option off, the extension splits your prompt at each weight and sends the pieces to the text encoder separately — so `a portrait (blurry:-1.0) sharp` is read as three fragments rather than one sentence. That is how Forge Neo itself encoded every weighted Krea 2 prompt until 2026-09-30. With the option on, the pieces are rejoined, so the model reads exactly the prompt you would have written with no weights in it.

Worse than it sounds: each fragment gets its own copy of Krea 2's whole chat template, and only the first copy's system instruction is stripped again afterwards. A single `(watermark:-1.0)` on a short prompt therefore roughly quadruples the text the model reads, and most of the addition is the same boilerplate instruction repeated — so the words you actually care about end up with a fraction of the attention they had.

**What you'll see:** weighted prompts stop drifting away from their unweighted versions. If you have noticed that adding a weight to a prompt changes the image more than the weight itself should account for — different composition, a different mood, a general loss of contrast and fine detail, not just more or less of the weighted word — this is the largest single cause, and this is the fix. The weights then do nothing but the job you gave them.

**On by default.** Switch it off to reproduce images made before that changed. Off, it also applies to a prompt whose only weights are ordinary ones such as `(word:1.2)`, which Forge Neo itself now encodes in one piece, so keep it on unless you are reproducing an old image.

If the tokenizer cannot say where each fragment landed, the extension tokenises the fragments separately and splices them into one copy of the template instead — the sentence is the same, only a token or two at each seam can differ from the unweighted prompt, and the console says so once. The old behaviour of falling back to the split encoding is gone; that encoding is now only used with this option off.

> [!IMPORTANT]
> If you used this option before and found it changed nothing, that was a bug, not a verdict. Krea 2's tokenizer cannot report the character offsets the option needed, so it stood down on every prompt while still recording itself as enabled — toggling it produced bit-identical images. It now works out the offsets itself, and logs a warning on the rare prompt where it still cannot. Any comparison you made before is void.

### Advanced

| Setting | Default | What it does |
| --- | --- | --- |
| Also act inside the text refiners | off | Applies the effect one stage earlier, before the image has read the text at all: Krea 2's text-fusion refiners, the two text blocks of MOSS-Image and MiniMax H3; Ideogram 4 has none, and there the option does nothing. Noticeably stronger and harder to steer — reach for it when a stubborn concept survives everything else. |
| First block / Last block | `0` / `49` | Which part of the model is affected, out of 28 stages on Krea 2, 42 on MOSS-Image, 50 on MiniMax H3 and 34 on Ideogram 4; the range is clamped to the loaded model, so the default covers all of each. Narrowing the range weakens the effect and changes its character: as a rule of thumb the early stages shape composition and layout, the later ones texture and detail. On the other models, restricting to late blocks can remove a *look* while leaving the arrangement of the image alone. Not on Ideogram 4: blocks outside the range read the weighted words as ordinary prompt text, so with late or early blocks alone, `(grainy, film grain:-1.0)` came out as grainy as writing "grainy, film grain" outright. In that test the grain was decided in blocks 9–16, and that range removed about two thirds as much grain as all blocks while keeping the composition closer; other words may sit elsewhere. |
| Block stride | `1` | Apply in every Nth stage instead of all of them. Another way to soften the effect while keeping it spread across the whole model. |

All settings are saved into the image's generation parameters and paste back from them. They are written as `NegPiP ...` entries; images made while Krea 2 was the only model carry `Krea2 NegPiP ...` entries, which paste back the same way.

## MOSS-Image

MOSS-Image is in Forge Neo itself since 2026-10-21; before that it came through the [moss-image-forge-neo](https://github.com/eduardoabreu81/moss-image-forge-neo) extension, which is still supported and still takes over while it is installed. Either way the prompt reaches the Qwen3.5 text encoder verbatim — `(blue theme:2.0)` arrives as text, brackets and number included, and the room comes out red with *Blue Theme* written on the wall. With this extension on, the same panel and the same settings apply, and the levers do what they do on Krea 2: a negative weight flips the word's contribution inside each of the 42 blocks, weights above `1` raise how much the image attends to the word. A few things are different, all of them following the model:

- **The whole chat template is in the conditioning.** The MOSS-Image DiT reads every token of the templated prompt, template included, so there is nothing to strip and the weights cover exactly the words you wrote. The text sits at the *end* of the model's joint sequence rather than the start; the extension puts the rows there.
- **One pass, always.** MOSS-Image never encoded a weighted prompt segment by segment, so **Encode the prompt in one pass** has nothing to switch off there. The option is recorded as you set it and the console says once that it was ignored.
- **Ordinary emphasis is ComfyUI's.** A weight this extension does not claim — `(word:0.8)` with **Handle de-emphasis too** off, or `(word:1.5)` with both emphasis levers off — is applied the way ComfyUI applies prompt weights to this model: the word's encoding is moved towards an empty encoding by the weight. Settings → *Emphasis* still decides whether weights are parsed at all (`None`, `Ignore`), but *Original* and *No norm* both mean that lerp here.
- **Layout prompts pass through untouched.** A layout — the prompt as one JSON object, written by hand, by Forge's **JSON Builder** tab or by [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo), with or without the braces sd-dynamic-prompts strips — is data, not a prompt with weights in it. Its `[top, left, bottom, right]` boxes would otherwise be read as de-emphasis. The layout is encoded exactly as the engine encodes it, and a layout alone never switches the extension on. Text *after* the layout is an ordinary prompt: the JSON Builder's **Extra** field lands there, and a weight in it works. A weight inside a caption does not; the builder writes it as plain text anyway.
- **`BREAK` is a plain word**, as it is for MOSS-Image; with weights in the prompt it stays one.
- **Reference images (Edit) are handed back.** With Settings → *[Moss-Image] Reference Method* set and a reference image present, Forge encodes the positive prompt itself and its weights are ignored, with one console warning, as on Krea 2; the negative prompt's weights still apply.
- **Skip Layer Guidance keeps working.** Forge's *[Moss-Image] Enable Skip Layer Guidance* setting (block 22 left out of the negative pass), and the older extension's *Blocks skipped in the negative-prompt pass*, are honoured under the hooks.
- **It only hooks what it recognises.** If the engine or DiT is not shaped the way this extension expects — the wrong number of blocks, a missing projection, a renamed attention — NegPiP stands down and the console says exactly what it was looking for: `NegPiP stands down on MOSS-Image: ...`. Forge keeps working.

Suggested first tests, both on the SFT model (`moss_image_sft_int8_convrot`), the **moss** preset (Euler, Simple, 50 steps, CFG 3; 20 steps is enough to see), one seed, after [flyfront's](https://github.com/flyfront/sd-forge-negpip) MOSS-Image examples:

```text
a cute cat sitting on a sofa in a living room, (a red apple:-1.0) on the table
```

against the same prompt with `a red apple on the table` — the apple should go and the rest stay — and

```text
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

against `red theme, blue theme` — the room should turn towards blue, where with the extension off it stays red and may letter the weight on the wall. The console should print `NegPiP Enable (Positive: 3)` for the first (three tokens: `a`, `red`, `apple`) and `NegPiP Enable (Positive: 2)` for the second.

## MiniMax H3

MiniMax H3 reaches Forge Neo through the [pruna-P-H3-Image-forge-neo](https://github.com/aoleg/pruna-P-H3-Image-forge-neo) extension, which runs MiniMax-H3-Image, P-H3-Image and MiniMax H3. That extension passes the prompt to the text encoder verbatim, so without this one `(blue theme:2.0)` is read as text. With this extension on, the same panel and the same settings apply, and a negative weight flips the word's contribution inside each of the 50 blocks. Both text encoders the H3 extension accepts work: the 32B Qwen3-VL, and P-H3-Image's much smaller 4B one with Pruna's text connector, which stands in for it on cards with less than 32 GB. A few things are different, all of them following the model:

- **There is no chat template.** The prompt is encoded as written, with no special tokens, and the DiT reads every token. So the weights cover exactly the words you wrote. The text sits at the *start* of the model's joint sequence, as on Krea 2.
- **With P-H3-Image's text encoder, the first token is lost.** Pruna's connector replaces the first position of every prompt with a learned "sink" vector, so the first token of the prompt never reaches the image model as itself. A weight on it cannot act. The extension keeps that position neutral and says once in the console that the weight was dropped. Put the weighted word later in the prompt: `a photo of a cat, (watermark:-1.0)` works, `(watermark:-1.0), a photo of a cat` loses at least the first token of the word.
- **One pass, always**, as on MOSS-Image. **Encode the prompt in one pass** has nothing to switch off.
- **Ordinary emphasis is ComfyUI's**, as on MOSS-Image: a weight this extension does not claim moves the word's encoding towards an empty encoding.
- **Edits and Blank reference are handed back.** When the H3 panel has pictures, or Blank reference is on, both prompts are encoded after the pictures, and the H3 extension encodes them itself. Their weights are then read as text, and the console says so once. Text-to-image and standard img2img are supported.
- **On-the-fly LoRAs on the INT8 checkpoint are covered.** The flip is applied after the LoRA's share of the values, so a LoRA cannot leak the suppressed word back in.
- **It only hooks what it recognises**, and says what it was looking for otherwise: `NegPiP stands down on MiniMax H3: ...`.

No MiniMax H3 images have been made with this extension yet; it has been verified offline against the H3 extension's own modules. Suggested first tests, MiniMax-H3-Image with its own preset, one seed:

```text
a cute cat sitting on a sofa in a living room, (a red apple:-1.0) on the table
```

against the same prompt with `a red apple on the table`, and

```text
a cute cat sitting on a sofa in a living room, red theme, (blue theme:2.0)
```

against `red theme, blue theme`. Run each once with the 32B text encoder and once with P-H3-Image's, if you have both: the console prints the same `NegPiP Enable` counts for either.

## Ideogram 4

Ideogram 4 and Ideogram 4.6 dev reach Forge Neo through the [forge-neo-ideogram](https://github.com/aoleg/forge-neo-ideogram) extension. That extension passes the prompt to the text encoder verbatim, so without this one `(blue theme:2.0)` is read as text. With this extension on, the same panel and the same settings apply, and a negative weight flips the word's contribution inside each of the 34 blocks.

This matters most on **Ideogram 4.6 dev**. It is a distilled model that runs at CFG 1, and at CFG 1 Forge skips the negative prompt altogether, so the negative prompt field does nothing. A negative weight in the positive prompt is the only negative prompting the model has.

A few things are different, all of them following the model:

- **The whole chat template is in the conditioning**, as on MOSS-Image, and the text sits at the *start* of the model's joint sequence. The weights cover exactly the words you wrote.
- **Structured captions pass through untouched.** A prompt that is one of Ideogram's JSON captions is data, not a prompt with weights in it, and a caption alone never switches the extension on. Text *after* the caption is an ordinary prompt, and a weight in it works. A weight inside the caption does not. The same goes for a prompt you wrote as a raw chat turn (`<|im_start|>user ...`).
- **One pass, always**, as on MOSS-Image. **Encode the prompt in one pass** has nothing to switch off.
- **Ordinary emphasis is ComfyUI's**, as on MOSS-Image: a weight this extension does not claim moves the word's encoding towards an empty encoding.
- **No text refiners.** Ideogram 4 has none, so **Also act inside the text refiners** does nothing.
- **Reference images work.** Unlike Krea 2 and MOSS-Image, edits on Ideogram 4.6 dev keep their weights, because the reference images never go through the text encoder. Keep in mind that a negative weight removes what the *prompt* brings: it will not remove something that is in the picture you are editing.
- **The fused INT8 kernels are covered.** With an INT8 ConvRot checkpoint, the extension's fused kernels compute the attention's inputs without going through the layer NegPiP watches on the other models. The flip is applied to them directly. A negative weight gives the same picture with fused kernels on or off, apart from the kernels' own rounding.
- **Magic Prompt** rewrites the prompt before it is encoded. Weights in a prompt you send through it may not survive the rewrite.

Tested on Ideogram 4.6 dev (`ideogram_4.6_int8_convrot`), 1024×1024, 12 steps, CFG 1, Ideogram 4.6 schedule, seed 42, *Emphasis* `No norm`, with the default settings:

- `a cute cat sitting on a sofa in a living room, (a red apple:-1.0) on the table` removes the apple, and the table it sat on, from the picture the unweighted prompt makes. The rest of the room stays.
- `(pillows:-1.0)` on the cat prompt takes the cushion off the sofa. With this extension off, the same prompt *adds* pillows: the model reads the word, brackets and all.
- `red theme, (blue theme:2.0)` turns the walls and the rug blue on the value lever, where `red theme, blue theme` leaves blue to the cushions. **Handle emphasis in attention** at gain `1.0` goes further and also pushes the picture towards an illustration, so it is the stronger and less predictable lever here, as on Krea 2. `(blue theme:0.5)` takes the blue out.

No Ideogram 4 (base model) images have been made with this extension yet.

## reForge

The extension also runs on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) with its native ComfyUI backend, for **Krea 2**, **MOSS-Image**, **MiniMax H3 Image** (MiniMax-H3-Image; not the MiniMax H3 video models) and **Ideogram 4** (4 and 4.6). Install it the same way, into reForge's `extensions` directory. The panel, the settings and the infotext are the same as on Forge Neo, and no extra extension is needed: reForge supports these models itself.

What differs on reForge:

- **The text route.** reForge sends these models' prompts to the encoder as literal text. While the extension is on and a batch has a weight in it, the model is switched to reForge's weighted route for that batch and put back right after the prompts are encoded, also when the generation fails or is interrupted, and again at the start of the next one as a safety net. The infotext shows `Text route: weighted` for such a batch.
- **Ordinary weights.** A weight the extension does not take gets Settings → *Emphasis* on Krea 2, as on Forge Neo; on MOSS-Image, MiniMax H3 Image and Ideogram 4 it gets ComfyUI's weighting, as on Forge Neo.
- **Prompts encoded with pictures.** A prompt that reForge encodes together with pictures (MOSS-Image edit references, MiniMax H3 Image edits) goes to ComfyUI's own tokenizer, and its weights are read as text, with one console warning. Ideogram 4.6's reference images do not pass through the text encoder and are covered.
- **P-H3-Image.** reForge currently loads the P-H3-Image checkpoint as the MiniMax H3 video model, with the 32B text encoder in place of its own, so NegPiP stands down there. Once reForge loads it as MiniMax H3 Image with its own text encoder, NegPiP takes it like MiniMax-H3-Image, keeping the prompt's first token neutral as on Forge Neo.
- **Speed options.** A batch the extension hooks samples eager under `torch.compile`, and its hooked model calls run outside `--fast diffusion_graphs` CUDA graphs. Batches without weights keep both.

## If nothing seems to happen

- **Check the console.** No `NegPiP Enable` line means it never engaged.
- **Is the weight between `0` and `1`?** With **Handle de-emphasis too** off, `(word:0.7)` gets ordinary de-emphasis, which Krea 2 normalises away, and prints no `NegPiP Enable` line. The same goes for `(word:1.5)` if both **Amplify emphasis in values** and **Handle emphasis in attention** have been switched off.
- **Check Settings → *Emphasis*.** If it is set to `None`, Forge treats `(word:-1.0)` as literal text and there is no weight to act on. The extension logs a warning and stands down.
- **Is the checkpoint Krea 2, MOSS-Image, MiniMax H3 or Ideogram 4?** It deliberately does nothing on other models.
- **On MiniMax H3, is it an edit, or is Blank reference on?** Prompts encoded after pictures are left to the H3 extension, weights read as text, with one console warning. See [MiniMax H3](#minimax-h3).
- **On MOSS-Image, is the prompt a layout?** A JSON layout is passed through as data, weights and all; only text after it, such as the JSON Builder's **Extra** field, is read for weights. See [MOSS-Image](#moss-image). And look for a `NegPiP stands down on MOSS-Image:` line, which names the part of the engine or DiT that did not look the way this extension expects.

## If a negative weight softens the whole image

Adding `(watermark:-1.0)` should change watermarks, not skin texture. If the image comes out flatter and less detailed than the same prompt without the weight, two settings above are the cause, and both now default to the corrected behaviour:

- **Encode the prompt in one pass** — on. The larger of the two by a distance. Off, a weight buries your prompt in repeated template boilerplate before any of this extension's machinery runs, and Forge Neo before 2026-09-30 did the same to a plain `(word:1.2)` with the extension disabled entirely.
- **Reference the prompt mean** — `1.0`. Stops the flip from subtracting part of the conditioning along with the word.

If you are reading this because an *old* image looked better, check its generation parameters: images made before these defaults changed carry `Krea2 NegPiP single pass: False` or no entry at all, and no `Krea2 NegPiP mean reference` line.

## Good to know

- **Hires. fix is covered.** Weights in the hires prompt count too, and the effect applies across both passes.
- **Re-encoding.** Switching the extension on, off, or changing any of its settings makes the next image re-encode its prompt. Repeat batches at unchanged settings are unaffected.
- **Ordinary weights.** Since 2026-09-30 Forge Neo ignores prompt weights on Krea 2 and gives the brackets to the model as text; MOSS-Image, MiniMax H3 and Ideogram 4 always did. While the extension is on, any weight in either prompt engages it, and a weight it does not take (for example `(word:0.8)` with **Handle de-emphasis too** off) gets the emphasis Forge used to apply on Krea 2, as set in Settings → *Emphasis*, and ComfyUI's weighting on MOSS-Image, MiniMax H3 and Ideogram 4. Such a batch only re-encodes the prompt; the model itself is not hooked, so the DiT settings (*Reference the prompt mean*, the refiners and the block range) do nothing there. With the extension off, the brackets are read as text.
- **Nothing is modified in Forge itself.** Every change is undone when the extension stands down.

## How it works

See [HOW-IT-WORKS.md](HOW-IT-WORKS.md) for the implementation: why the existing Forge NegPiP port does not cover these models, how the weights reach each of them, and how it is tested.

## Credits

- [hako-mikan](https://github.com/hako-mikan/sd-webui-negpip) — NegPiP itself.
- [blue-pen5805](https://github.com/blue-pen5805/ComfyUI-krea2-negpip) — the Krea 2 ComfyUI node this is a port of.
- [Haoming02](https://github.com/Haoming02/sd-webui-forge-classic) — Forge Neo, and the [sd-forge-negpip](https://github.com/Haoming02/sd-forge-negpip) port that mapped out how NegPiP fits into it.
- [flyfront](https://github.com/flyfront/sd-forge-negpip) — the per-segment one-pass tokenizer this uses as a fallback, the case for value-side emphasis, and the first NegPiP for MOSS-Image, whose `neo-moss` and `neo` branches mapped out both MOSS-Image backends' engines, DiTs and layout prompts.
- [eduardoabreu81](https://github.com/eduardoabreu81/moss-image-forge-neo) — MOSS-Image for Forge Neo before Forge had it, the extension this one still hooks when it is installed.

## License

AGPL-3.0, inherited from the projects above. See [LICENSE](LICENSE).
