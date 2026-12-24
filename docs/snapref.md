# SnapRef v3 · ローカル実験版 / Local experiment

## 日本語

1. Forge Neo の検証用コピーで [公式拡張 0e0179f](https://github.com/ArcAnima/SnapRef-Forge-Neo/tree/0e0179f9cd2fb3ea8be454a827b8c9cd078b58d8) を別途導入。[v3の利用条件](https://huggingface.co/0ppxnhximxr/snapref-v3/blob/main/LICENSE.md)を確認し、正規の `snapref_v3.safetensors` または `snapref_v3_fp8.safetensors` を公式拡張の `models/` に置いて再起動します。本拡張からのダウンロードはありません。
2. 公式パネルを使う場合、AutoCast の画像参照をすべてオフにします。Style、Character、Two characters は公式側の全体参照です。領域推定に失敗したら位置を指定してください。
3. 人物別参照の場合、公式パネルとAnimaの標準参照をオフにします。各人物の SnapRef を開き、画像を選ぶかドロップすると有効になります。1人1枚、1〜4人。タグや標準LoRAの併用、参照なしの人物も可能です。位置を指定し、**全員の印を動かします**。初期値はCharacter、強度1、BF16。0で参照を除外します。
4. 人数と構図は共通欄に、髪や服は対応する人物に指定。参照と矛盾するタグを避けます。位置は顔付近。人物間を離し、まず2人でお試しください。3人以上は実験段階です。画像のみでは人物の複製や色の変化があります。
5. 画像はブラウザーから使用中のForgeサーバーに送信します。信頼できるローカル環境専用。PNGに参照画像やパスを記録しません。PNG Info復元後は再選択します。無効にすると画像はブラウザー内に残り、削除で選択解除できます。共有PCではタブも閉じてください。

## English

Install the pinned [SnapRef-Forge-Neo extension](https://github.com/ArcAnima/SnapRef-Forge-Neo/tree/0e0179f9cd2fb3ea8be454a827b8c9cd078b58d8) separately in a test copy. Review [the v3 terms](https://huggingface.co/0ppxnhximxr/snapref-v3/blob/main/LICENSE.md). Place the original BF16 or FP8 file named above in its models folder and restart. AutoCast downloads nothing. Use a trusted local server. Selected images go to that server and must be reselected after PNG import.

Keep AutoCast references off to use the official global Style, Character or Two characters panel. For local Character routing, disable that panel and native Anima Reference. Expand SnapRef under a prompt, select or drop one image, then move **every** marker near its subject's face. Start with two people, BF16 and strength 1. Match tags to the pictures. Zero removes a reference. One to four entries are experimental. Results vary with composition and contradictory tags. See [validation](../VALIDATION.md) and [terms](../THIRD_PARTY_NOTICES.md).

## API

Keep arguments 0–19 unchanged. With individual prompts, set 18 to true and 19 to a JSON string with positions for every person. Optional argument 20 is a JSON **string**. Omit it or pass an empty string to disable. Example before serialization (replace placeholders with raw base64):

```json
{"v":1,"precision":"bf16","people":{"A":{"id":"person1","strength":1,"image":"BASE64"},"C":{"id":"person3","strength":0.8,"image":"BASE64"}}}
```

In this example B needs a prompt at index 14. A and C may omit theirs. A–D, unique short IDs, strength 0–2, precision bf16 or fp8. One static PNG, JPEG or WebP per active field, 32–4096 px per side, up to 9 MP and 4 MiB each. No paths or URLs. Keep only one job active. Images use 0.4 MP maximum. The local branch requires CUDA fused attention. Unsupported modes can return a Forge API 500 with the reason.

## Design / 設計

|Stage|Ownership and shape on the 28-block QA model|
|---|---|
|Input|A–D map the current text, marker and LoRA to each job-local ID. Undo restores the same ID. No cross-job lookup by label.|
|Reference|Official VAE → independent Character captures with reference-time RoPE. Empty block options mark the recording path. Clear the target CFG row here.|
|Target|Official Session.patch on a clone once per pass. Self-attention Q [2,4032,16,128] in BF16 for 1152×896. Three K/V slices of 1591 tokens each at the tested aspect ratio. CFG positive row 1 observed, selected dynamically.|
|Mix|Split official storage by lengths. Compute target attention once. For each subject, blend its independent reference output using sigmoid(logZref + logStrength − logZtarget), gated by the winning target mask above 0.5. No full spatial N×N bias. Reference-free rows retain the target result.|
|AutoCast|Spatial masks use the target grid only. Regional text and LoRA hooks skip reference blocks. Shared target adapter and later self-attention can still affect the entire scene.|
|Exit|ExitStack restores the UNet and methods, releases reference state even on interruption. Only verified weight file identities are cached across jobs (2 entries). K/V and converted weights live in one official session, reset for Hires and every job.|

No supported per-person public API was found. The bridge verifies normalized source digests of the two imported Python files, checks original weight SHA-256 and refuses changes. A fork of the adapter runtime would duplicate its model loader and patch logic. An upstream hook exposing separate K/V groups and CFG rows could replace this dependency. No exported bridge interface is assumed.

## Limitations and rollback / 制限と復旧

- 人物別参照の手動配置に限定。領域の途中補正は省略。物体・顔位置再生成・観測のみ・ADetailer併用は対象外。TeaCache、LayerReplay、NegPip等は無効にしてください。モデルラッパー競合時は停止します。Hires.fix は同一モデルのみ。共有画風との同時使用、Mix、5人以上は未提供。
- Manual markers only. No mid-pass refinement, objects, face rerun, ADetailer, observe-only, global style mixing or five-person references. Disable caching and other wrappers. Same-model Hires.fix only.
- 無効化は全画像を解除。完全に戻すにはForgeを停止し、試験フォルダをextensions外へ退避してバックアップまたは a328c5e を戻し、再起動。公式拡張は別管理です。
- Clear references to turn off. For rollback stop Forge, move the test extension outside extensions and restore the backup or a328c5e, then restart. Manage the official extension separately.
