# Validation / 検証記録

Run the tests in the Forge Neo Python environment from this repository's root.

```sh
python -B -m unittest discover -s tests
```

## English and Japanese

Tested in an isolated Forge Neo instance. Verified the Japanese defaults, changed the language to English in Settings, applied settings and reloaded the UI. Checked the English prompt fields, Add person, placement controls and advanced options. Removed the extension and confirmed that Forge Neo started without registering AutoCast. The language check did not load a model.

## 画像生成の検証範囲

以下は言語設定追加前に同じ生成処理を検証した記録です。手元の拡張機能やすべてのモデルの組み合わせで動作を保証するものではありません。

隔離環境でAnima Baseとトリガー情報のない合成LoRA 3本を使い、2人・3人、同一の特徴、T5トークンの重複、テキストだけの人物との混在、指定位置、拡大、共通欄が空の入力を確認しました。固有の語がある場合の従来経路も確認しました。同一シードで強度ゼロ・通常強度・人物欄の入れ替えで画素が変わりました。この試験は適用経路の検証で、学習済みキャラクターの再現性は評価していません。

## 顔補正と高速化の併用

Forge Neo 2.33の隔離環境で、Anima系の40ブロックモデル、GPU乱数、960×1680、CFG 4、Shift 3、30ステップを使用しました。位置指定なしの2人と3人を同じシードで各4枚生成しました。人物別のタグのみを使い、人物LoRAはこの比較に含めていません。

- 初回のみ、拡大と顔補正、同じ処理にTeaCacheを追加（しきい値0.2、開始0%と20%）の4条件。Anima Native Toolsの符号処理とLayer Replayは全条件で有効にしました。負の重みそのものは合成テンソルで符号と追加行の扱いを検証しました。
- Hires.fix は1.25倍、12ステップ、ノイズ除去強度0.3、出力1216×2112。ADetailer 25.3.0は1枠目のみ、AnzhcFace-v2-768MS-seg.pt、拡大時のみ、ノイズ除去強度0.3。
- 顔補正を実行した6枚で、個々の検出マスクと補正処理に渡った正のプロンプトを照合しました。計15件で共通入力に1人分の指定が加わり、3人では左からA・C・Bの並びに対応しました。同じシードでの検証であり、別の構図での成功率は未測定です。

### ギャラリーからの拡大

同じ環境で2人と3人を等倍で生成し、Forge Neoのtxt2imgギャラリー用拡大関数に元の画素を再入力しました。初回は顔補正なし。拡大時に初回の領域と人物別条件を読み込み、ADetailerの「Hires.fixのみ」で顔ごとの補正を確認しました。ブラウザーでのボタン操作や他のギャラリー拡張との併用は未検証です。

## 注意点

生成結果はモデル、シード、構図、各人物の識別語に依存します。複数バッチ、複数回生成、参照画像、Refiner、別モデルによる拡大は対象外です。テスト画像、デバッグ記録、モデルや利用者の設定は含まれていません。
