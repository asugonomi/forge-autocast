# Forge AutoCast

[English](#quick-start) · [日本語の使い方](README.ja.md) · [License](LICENSE)

Give each person their own prompt and optional LoRA in Forge Neo's **txt2img**. Keep the scene in the main prompt, then let AutoCast estimate where each person is or drag markers to guide placement.

**Forge Neo only.** Supports 28- and 40-block Anima models. There are no plans to support reForge.

**Forge Neo専用**の人物別プロンプト拡張です。人物ごとにタグやLoRAを指定でき、配置図でおおよその位置も指定できます。現在はAnima系に対応しています。reForgeへの対応予定はありません。[日本語で導入・操作方法を読む](README.ja.md)

## Examples

| Two people · Automatic placement | Three people · Set positions |
| :---: | :---: |
| ![A in a red coat and round glasses beside B in a blue jacket and white beret](docs/images/two.png) | ![A and B with C on the right in a yellow hoodie and star hair clip](docs/images/three.png) |

Both images were generated with Anima Base 1.0 without LoRAs. For the trio, select **+ Add person** to add C, turn on **Set positions**, then drag A, B and C to where you want the faces, from left to right.

<details>
<summary>Prompts and generation settings</summary>

**Main prompt** (change `2girls` to `3girls` for the trio)

```text
masterpiece, best quality, score_8, safe, anime illustration, anime coloring, clean lineart, 2girls, adult women, fully clothed, upper body, shoulder to shoulder, smiling, looking at viewer, outdoors, flower garden, daylight
```

**Individual prompts** (use only A and B for two people)

| | Tags |
| --- | --- |
| A | `long black hair, round glasses, red coat` |
| B | `short blonde hair, blue jacket, white beret` |
| C | `pink twin braids, yellow hoodie, star hair ornament` |

**Shared negative prompt**

```text
photorealistic, realistic, photo, 3d, worst quality, low quality, bad anatomy, text, watermark, nsfw, nude, cleavage, lingerie, swimsuit, cropped head, extra person
```

1152 × 896, 30 steps, CFG 4.5, Shift 3.5. Seeds are `6342521` for two people and `6342522` for three.

</details>

### Examples with character LoRAs

| Two people | Three people |
| :---: | :---: |
| ![Phalaenopsis on the left and Titleholder on the right](docs/images/lora-two.png) | ![Phalaenopsis, Titleholder and Efforia from left to right](docs/images/lora-three.png) |

From left to right, A is [Phalaenopsis](https://civitai.com/models/3040815?modelVersionId=3456263) and B is [Titleholder](https://civitai.com/models/3040794?modelVersionId=3456239). The trio adds C, [Efforia](https://civitai.com/models/3040806?modelVersionId=3456255), on the right.

Install the linked LoRAs and enter each LoRA tag only in the corresponding person's field.

<details>
<summary>LoRA tags, individual prompts and placement</summary>

**Main prompt** (change `3girls` to `2girls` for the pair)

```text
masterpiece, best quality, score_8, safe, anime illustration, anime coloring, clean lineart, 3girls, umamusume, horse girls, horse ears, adult women, fully clothed, upper body, shoulder to shoulder, smiling, looking at viewer, outdoors, racetrack, blue sky, daylight
```

Paste one line into each matching field. Omit C for the pair.

**A**

```text
<lora:phalaenopsisanimav1:1>, phalaenopsis \(umamusume\), kimono, obi, tassel, mismatched sleeves
```

**B**

```text
<lora:titleholderanimav1:1>, titleholder \(umamusume\), shorts, fingerless gloves, chest belt
```

**C**

```text
<lora:efforiaanimav1:1>, efforia \(umamusume\), green dress, detached sleeves, jewelry, ribbon
```

**Shared negative prompt**

```text
photorealistic, realistic, photo, 3d, worst quality, low quality, bad anatomy, text, watermark, nsfw, nude, cleavage, lingerie, swimsuit, cropped head, extra person
```

Enable **Set positions**. Place all markers about 35% down from the top. From the left, use 25% and 75% for the pair, or 18%, 50% and 82% for the trio.

Anima Base 1.0 · 1152 × 896 · 30 steps · CFG 4.5 · Shift 3.5 · Seeds (pair / trio) 135811 / 6342522

</details>

### AutoCast panel for the three-person example without LoRAs

![Forge AutoCast in Forge Neo txt2img with three individual prompts and position markers](docs/images/ui-en.jpg)

## Quick start

1. [Install the extension](#installation) and load an Anima model in **txt2img**.
2. Open **Forge AutoCast** between the positive and negative prompts and check **Enable** (有効).
3. Try the example below with batch size 1, batch count 1, no refiner and no reference image. Leave placement off for the first run.

| Field | Example |
| --- | --- |
| Main positive prompt | `2girls, adult, upper body, group photo, garden, daylight` |
| A | `long black hair, round glasses, red coat` |
| B | `short blonde hair, blue jacket, white beret` |

The negative prompt is shared. You can use tags alone, replace A with `<lora:character_a:0.9>, red coat`, or give both people different LoRAs. Replace example names with registered names. Keep global style LoRAs in the main prompt.

## Installation

Stop Forge Neo. From its root directory, run

```sh
git clone https://github.com/asugonomi/forge-autocast.git extensions/forge-autocast
```

Alternatively, extract the [source ZIP](https://github.com/asugonomi/forge-autocast/archive/refs/heads/main.zip), rename the extracted directory to `forge-autocast`, and move it into `extensions`. Check that `extensions/forge-autocast/metadata.ini` exists. Restart Forge Neo. The extension uses the host's Python packages. Models and LoRAs are supplied separately.

**Language** — Open **Settings → Forge AutoCast → Language / 言語**. Choose **English** or **日本語** (default), then **Apply settings → Reload UI**. This changes AutoCast independently of the host language.

**Update** — Stop Forge Neo and run `git -C extensions/forge-autocast pull --ff-only` for a Git install. For ZIP installs or migration from `sd-forge-anima-autocast`, move the old directory outside `extensions` first. Keep only one copy enabled. Preserve `local/settings.json` if you use saved identifiers.

**Remove** — Stop Forge Neo, move the extension directory out of `extensions`, and start Forge Neo again. To roll back, put the previous directory back in its place.

## People, LoRAs and placement

- For one person, fill only A. Without a marker, A applies across the canvas. To steer position alone, describe the subject in the main prompt, leave individual fields empty and move marker A.
- **Add person** adds another field. Removing a field moves subsequent prompts and markers together. You can undo the last removal. Update the person count in the main prompt yourself.
- Paste multiple lines prefixed with `A:`, `B:`, etc. into an empty field to fill several entries. A single field does not need a prefix. Within individual fields, standalone AND and BREAK act as commas.
- Use up to one distinct standard Anima LoRA per field, with a fixed strength. Use the field’s **LoRA** button to browse thumbnails by folder, focus the field and select a card in the LoRA tab, or type the tag. Cards include available trigger words. If a regional LoRA is repeated in the main prompt, AutoCast removes the duplicate. It does not automatically classify main-prompt LoRAs.
- When a tag is entered alone, AutoCast checks local identifiers and metadata. With or without LoRAs, AutoCast tries other traits when identifiers overlap. If none distinguish the entries, it uses the chosen positions and assigns remaining slots from left to right. LoRAs trained with a specific trigger may still need that word for a good likeness.
- **Set positions** opens a square placement area. Drag each marker near a face or object. Positions scale to the canvas aspect ratio. Dotted markers mean automatic placement. Drag one assigned marker over another to swap them. Use arrow keys for 1% steps, Shift + arrows for 10%, Enter to set, Delete to clear, and Esc to cancel a drag.
- Pick **Object** after positioning a prop. It will be excluded from the person count and face correction.

## Hires.fix and faces

Use the same checkpoint and additional modules for both passes. To upscale later, select the original in the txt2img gallery and run Hires.fix with the same individual prompts and positions. The last 32 original AutoCast layouts are held in memory and matched by image pixels and entry settings. They expire on restart. Re-encoding as JPEG can prevent a match.

**Use individual prompts in ADetailer** is on by default. Enable a face detector separately in ADetailer. Each confidently matched face gets the main prompt plus its own tags and LoRA. Unclear matches retain ADetailer's original prompt. To correct faces only during upscaling, check **Apply only on hires.fix** in ADetailer. Turning off the AutoCast integration leaves standard ADetailer processing enabled.

**Regenerate using face positions** runs a second generation for two to four people when faces can be matched. It requires an existing Ultralytics installation and the verified detector at `models/adetailer/segm/99coins_anime_girl_face_m_seg.pt`. AutoCast does not download it.

## Limits and troubleshooting

- For mixed outfits, remove individual clothing tags from the main prompt, give each person distinct features, and move markers closer to the faces. Try **Advanced → Refine regions during sampling**. Overlap, similar traits and the seed can affect separation.
- Use a single still image. Scheduled prompt changes, AND or BREAK in the main prompt, partial LoRAs and extensions that override the same attention operations can cause errors. Test with other attention modifications disabled.
- **Record mask** saves the latest mask locally. Debug data may contain prompts. PNG generation metadata can include individual prompts and LoRA names. Review it before sharing images.
- **PNG Info → txt2img** restores the recorded settings when the original metadata is intact. For the Forge API, use `alwayson_scripts["Forge AutoCast"]`. The language setting never changes the API keys.

<details>
<summary>Example txt2img API payload</summary>

```json
{
  "prompt": "2girls, adult, group photo, garden, daylight",
  "width": 1024,
  "height": 1024,
  "steps": 30,
  "cfg_scale": 4,
  "alwayson_scripts": {
    "Forge AutoCast": {
      "args": [
        true, "", 1, "", "", 1, "",
        false, 2, 2, false, false, "人物別入力", false,
        "A: long black hair, red coat\nB: blonde hair, blue jacket",
        false, false, false, false, "{}"
      ]
    }
  }
}
```

Keep the stable mode string at index 12. Index 14 carries the individual prompts. Indices 15–18 toggle face-guided regeneration, refinement, ADetailer integration and placement. Index 19 is a JSON string such as `{"A":[1.5,3],"B":[4.5,3]}`. Coordinates use `0.5 + 5 × fraction` from the left and top. Append `"item"` as the third value for an object.

</details>

## Credits and license

This independent implementation draws on the [FreeFuse paper](https://arxiv.org/abs/2510.23515). It is unaffiliated with the authors and Forge Neo. See [design and dependencies](PROVENANCE.md) and [test coverage](VALIDATION.md).

Forge AutoCast is free software under the [GNU Affero General Public License](LICENSE), version 3 or, at your option, any later version (SPDX `AGPL-3.0-or-later`). It is distributed without warranty.

[SnapRef setup and limitations](docs/snapref.md) · Choose Character, Style or Character & Style per person. Large images are downsampled automatically. Optional, experimental and off by default. [Third-party terms](THIRD_PARTY_NOTICES.md).

[ComfyUI edition (separate installation)](https://github.com/asugonomi/ComfyUI-AutoCast)
