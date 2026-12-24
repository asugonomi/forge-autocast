# Forge AutoCast

[English](README.md) · [導入方法](#導入方法) · [詳細ガイド](docs/guide.ja.md)

txt2imgで人物ごとに髪型・衣装・LoRAを指定できます。

**Forge Neo専用・Anima対応**。reForgeへの対応予定はありません。

## 生成例

| Anima Base | 2人 | 3人 |
| --- | :---: | :---: |
| タグのみ | ![赤いコートと青いジャケットの2人](docs/images/two-ja.png) | ![黄色いパーカーの人物を追加](docs/images/three-ja.png) |
| キャラLoRA | ![ファレノプシスとタイトルホルダー](docs/images/lora-two-ja.png) | ![右にエフフォーリアを追加](docs/images/lora-three-ja.png) |

使用LoRA（左から）　[ファレノプシス](https://civitai.com/models/3040815?modelVersionId=3456263)・[タイトルホルダー](https://civitai.com/models/3040794?modelVersionId=3456239)・[エフフォーリア](https://civitai.com/models/3040806?modelVersionId=3456255)

## 使い方

txt2imgの「Forge AutoCast」を開き、「有効」にチェックします。

| 入力欄 | Anima Baseでの入力例 |
| --- | --- |
| ポジティブ | `masterpiece, best quality, score_8, safe, 2girls, upper body, flower garden` |
| A | `long black hair, round glasses, red coat` |
| B | `short blonde hair, blue jacket, white beret` |

- 各欄の「LoRA」で画像から選ぶか、人物欄をクリックしてLoRAタブのカードを選びます。登録済みのトリガーも入ります。
- 1人ならAだけで生成できます。共通欄に人物を書いて、Aの印だけを動かす方法も使えます。
- 3人なら「＋ 人物を追加」でCを作り、`2girls` を `3girls` に変更します。
- 配置は自動です。「位置を指定」をオンにすると、印をドラッグして顔の位置を指定できます。

![人物別プロンプトと位置指定](docs/images/ui-ja.jpg)

## 導入方法

Forge Neoを停止し、ルートフォルダで次のコマンドを実行してから再起動します。

```sh
git clone https://github.com/asugonomi/forge-autocast.git extensions/forge-autocast
```

[ZIPでの導入・言語設定](docs/guide.ja.md#導入方法) · [Hires.fixとADetailer](docs/guide.ja.md#気に入った画像だけ後から拡大する) · [PNGとAPI](docs/guide.ja.md#pngとapi) · [更新・削除](docs/guide.ja.md#更新削除復旧)

[AGPL-3.0-or-later](LICENSE) · [参考論文 FreeFuse](https://arxiv.org/abs/2510.23515) · [設計と参考文献](PROVENANCE.md) · [検証記録](VALIDATION.md)

[SnapRefの使い方](docs/snapref.md)（人物ごとに「キャラ再現」「画風再現」「キャラ＋画風」を選択。大きな画像は自動縮小）

[ComfyUI版（別途導入）](https://github.com/asugonomi/ComfyUI-AutoCast)
