# SnapRef v3 · 実験機能 / Experimental

## 日本語

1. Forge Neo の検証用コピーで [公式拡張 0e0179f](https://github.com/ArcAnima/SnapRef-Forge-Neo/tree/0e0179f9cd2fb3ea8be454a827b8c9cd078b58d8) を別途導入。[v3の利用条件](https://huggingface.co/0ppxnhximxr/snapref-v3/blob/main/LICENSE.md)を確認し、正規の `snapref_v3.safetensors` または `snapref_v3_fp8.safetensors` を公式拡張の `models/` に置いて再起動します。本拡張からのダウンロードはありません。
2. 公式パネルを使う場合、AutoCast の画像参照をすべてオフにします。公式パネルでの参照は画面全体に適用されます。領域推定に失敗したら位置を指定してください。
3. 人物欄の **SnapRef** を開き、画像を選択またはドロップします。人物ごとに **キャラ再現**（容姿）、**画風再現**（描き方）、**キャラ＋画風**（同じ1枚から両方）を選べます。初期値はキャラ再現・強度1・BF16。強度0で参照を除外します。
4. 1人ならAだけで使えます。位置を指定しないと画面全体に適用します。位置だけを指定するときは、共通欄に人物を記述しAの印を動かします。2〜4人の画像参照では、参照なしの人物も含めて全員の印を顔の近くに置いてください。各欄のタグ・LoRAは任意です。人数と構図は共通欄に入れます。
5. 画像はブラウザーから使用中のForgeサーバーに送信します。信頼できるローカル環境専用。PNGに参照画像やパスを記録しません。PNG Infoからモードと強度を復元したら、画像を選び直してください。無効にすると画像はブラウザー内に残り、削除で選択解除できます。共有PCではタブも閉じてください。

**キャラ＋画風** では、まず共通欄に人数・構図・背景を入れ、人物欄のタグは空で試してください。服や表情を変えたいときは、その人物の欄にタグを足します。

大きな静止画は縦横比を維持して自動縮小します。元ファイルは変わりません。動作確認した形式はPNG・JPEG・WebPです。

Anima Native ToolsのTeaCache・Layer Replay・NegPiP、同一モデルのHires.fixと併用できます。ADetailerの顔補正には一致した人物のタグとLoRAが渡ります。参照画像は顔補正で再適用しません。

## English

Install the pinned [SnapRef-Forge-Neo extension](https://github.com/ArcAnima/SnapRef-Forge-Neo/tree/0e0179f9cd2fb3ea8be454a827b8c9cd078b58d8) separately in a test copy. Review [the v3 terms](https://huggingface.co/0ppxnhximxr/snapref-v3/blob/main/LICENSE.md). Place the original BF16 or FP8 file named above in its models folder and restart. AutoCast downloads nothing. Use a trusted local server. Selected images go to that server and must be reselected after PNG import.

To use the official global panel, leave AutoCast images off. For individual images turn off the official panel and native Anima Reference. Open **SnapRef** under a field, select or drop a still image, then choose **Character** (appearance, default), **Style** (drawing style) or **Character & Style** (both from the same image). With the combined mode, try just the scene in the main prompt first. Add individual tags to change details. Start at strength 1 and BF16. Zero excludes that image. Large images are downsampled proportionally and the original stays untouched.

Use A alone for a single subject. Without placement it covers the canvas. To steer position alone, move A and describe the subject in the main prompt. For two to four people, move every marker near the corresponding face, including people without images. Enter the count and composition in the main prompt. Each field can use tags and one optional LoRA.

Anima Native Tools (TeaCache, Layer Replay and NegPiP) and same-model Hires.fix were tested. ADetailer receives matched prompts and LoRAs for face crops. Reference images are not applied again in the crops. PNG Info restores modes and strengths and asks for the images again. See [validation](../VALIDATION.md) and [terms](../THIRD_PARTY_NOTICES.md).

## API

Keep arguments 0–19 unchanged. For a single A, placement is optional. For multiple people with references, set 18 to true and 19 to a JSON string with positions for everyone. Optional argument 20 is a JSON **string**. Omit it or pass an empty string to disable. Example before serialization (replace placeholders with raw base64):

```json
{"v":1,"precision":"bf16","people":{"A":{"id":"person1","mode":"cs","strength":1,"image":"BASE64"},"C":{"id":"person3","mode":"style","strength":0.8,"image":"BASE64"}}}
```

In this example B needs a prompt at index 14. A and C may omit theirs. A–D, unique short IDs, strength 0–2, precision bf16 or fp8. Each active field accepts one static PNG, JPEG or WebP. Use `char` (default), `style` or `cs` (Character & Style). The API also accepts `both` for `cs`. The UI sends a working copy up to about 1 MP. The API accepts the original and downsamples it. The combined reference JSON is bounded at 128 MiB of ASCII data. Pillow image safety checks remain enabled. No paths or URLs. Keep only one job active. Images use 0.4 MP maximum. The local branch requires CUDA fused attention. Unsupported modes can return a Forge API 500 with the reason.

## Design / 設計

|Stage|Ownership and shape on the 28-block QA model|
|---|---|
|Input|A–D map the current text, marker and LoRA to each job-local ID. Undo restores the same ID. No cross-job lookup by label.|
|Reference|Official VAE → independent Character, Style or Character & Style captures with reference-time RoPE. Empty block options mark the recording path. Clear the target CFG row here.|
|Target|Official Session.patch on a clone once per pass. Self-attention Q [2,4032,16,128] in BF16 for 1152×896. Three K/V slices of 1591 tokens each at the tested aspect ratio. CFG positive row 1 observed, selected dynamically.|
|Mix|A single unplaced reference uses the official attention. For local routing, split official storage by lengths. Compute target attention once. For each subject, blend its independent reference output using sigmoid(logZref + logStrength − logZtarget), gated by the winning target mask above 0.5. No full spatial N×N bias. Reference-free rows retain the target result.|
|AutoCast|Spatial masks use the target grid only. Regional text and LoRA hooks skip reference blocks. Shared target adapter and later self-attention can still affect the entire scene.|
|Exit|ExitStack restores the UNet and methods, releases reference state even on interruption. Only verified weight file identities are cached across jobs (2 entries). K/V and converted weights live in one official session, reset for Hires and every job.|

No supported per-person public API was found. The bridge verifies normalized source digests of the two imported Python files, checks original weight SHA-256 and refuses changes. A fork of the adapter runtime would duplicate its model loader and patch logic. An upstream hook exposing separate K/V groups and CFG rows could replace this dependency. No exported bridge interface is assumed.

## Limitations and rollback / 制限と復旧

- 人物別参照では途中の領域補正・小物・顔位置再生成・観測のみ・共通画風との重ね掛け・公式Mix・5人以上は対象外です。3人以上では人数や装飾が崩れることがあります。未確認のモデル拡張と競合するときは停止します。
- Per-field references exclude mid-pass refinement, objects, face-guided reruns, observe-only, simultaneous global style, official Mix and five or more people. Three or more subjects may merge or share details. Unknown model wrappers are rejected.
- 無効化は全画像を解除。完全に戻すにはForgeを停止し、試験フォルダをextensions外へ退避してバックアップまたは a328c5e を戻し、再起動。公式拡張は別管理です。
- Clear references to turn off. For rollback stop Forge, move the test extension outside extensions and restore the backup or a328c5e, then restart. Manage the official extension separately.
