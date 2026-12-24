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

生成結果はモデル、シード、構図、各人物の識別語に依存します。複数バッチ、複数回生成、標準のAnima参照、Refiner、別モデルによる拡大は対象外です。テスト画像、デバッグ記録、モデルや利用者の設定は含まれていません。

## SnapRef · Character & Style

Forge Neo 2.33、Anima Base v1.0、ER SDE / Simple、CFG 4、832×640、12ステップ。5つの背景でシードを135811〜135815に変え、各組ではモードだけを切り替えました。

- 位置指定なしの1人で「キャラ＋画風」が公式パネルの同じモードとBF16・FP8ともに画素単位で一致。5組とも赤紫の髪と赤いコートが残りました。服の細部や表情には差があり、画風の一致度は数値評価していません。従来の2モードは各5枚とも変更前の `cbd339c` と一致しました。
- 2人のHires.fixとADetailerの併用、3人・4人のモード混在、日本語・英語の表示、旧版と新版のPNGからのモードと強度の復元を確認。参照画像は再選択が必要です。自動テストは164件通過しました。

For one unplaced subject, Character & Style matched the standalone panel pixel for pixel with both BF16 and FP8 weights. All ten Character and Style regression images matched the previous version. Mixed modes were tested with up to four people.

## SnapRef modes and one-person placement

Forge Neo 2.33の検証専用コピー。変更前は `0643799`。Anima Base v1.0、28層、RTX 4070 Ti SUPER 16 GB、ER SDE / Simple、CFG 4、バッチ1。基本条件は832×640、12ステップ、135811～135815。人物も参照画像も検証用に用意しました。以下は旧版の実験記録を更新する範囲です。

- 変更前153件、変更後161件の自動テスト。比較元と開発途中の実行を含め、APIで104枚、英語UIで2枚を生成。入力不備・組み合わせ制限・中断を含む12件の停止も確認しました。
- 配置なしの1人で、公式パネル単体とAutoCastのキャラ再現・画風再現がそれぞれRGBバイト一致。Anima Native Toolsを有効にした人物タグ付きでも公式パネルと一致。従来の配置ありキャラ参照1人・2人、途中中断後の2人、参照を外した後のAだけの出力も各対照と一致しました。
- 5つの背景をシードごとに変更し、各組内ではモードだけを変更。キャラ再現では5/5で赤紫の髪と赤いコートが残り、画風再現では5/5で別の髪色・衣装になりました。画風の類似度を数値評価した結果ではありません。画像なし・共通欄のみでAの横位置を20％と80％に変えた比較では、5/5組で人物が指定側に移動しました。体勢や背景も変わります。
- 4人のFP8混在例は832×640で3人になり眼鏡が移動。解像度だけを1280×768に変更すると4人になりました。別途、横並びと集合写真を指定した1280×768・24ステップでは5/5で4人。人数や服の再現を保証するものではありません。
- 2人のHires.fix（1.25倍、AnimeSharpV4 Fast、30＋12ステップ、デノイズ0.3）とADetailer 25.3.0の顔補正を併用。キャラ2人で26.1秒、Bだけ画風で23.8秒。いずれもTeaCache 0.2で5回省略、Layer Replay 3回、NegPiP有効、顔の割当はA / B。顔補正には個別プロンプトと該当LoRAを渡し、参照画像は再注入しません。
- ブラウザーとAPIで大きなPNG（4608×5376）、JPEG（6144×7168）、WebP（4608×2304）を確認。日本語と英語の実画面で画像選択・ドロップ・差し替え・配置を確認。PNG Infoで位置だけの1人、画像だけの1人、強度0.65の画風、3人のモード混在を復元。画像やIDは保存しません。
- 1人のキャラ／画風の5組でAPI時間中央値7.27／7.19秒、PyTorchの最大割当量5.89／5.71 GiB。測定に他の処理やモデルの移動を含み、性能差の判定には使いません。40層や他の高速化拡張は未検証です。

Single-subject Character and Style each matched the standalone SnapRef panel pixel for pixel in the tested unplaced case. Markers moved a single subject to the intended side in five paired comparisons. Four references produced only three people in one small-canvas test. The same seed at 1280×768 produced four. Hires.fix and ADetailer used both matched prompts. These results apply to the listed 28-block setup.

## SnapRef v3 — initial isolated experiment

2026-12-24 指示書。基点 a328c5e。Forge Neoの独立テストコピー、Anima Base v1.0 (c73d1385)、28 blocks、RTX 4070 Ti SUPER 16 GB、BF16 UNet、PyTorch attention、Euler / Simple、12 steps、CFG 4.5、distilled CFG 3.5、1152×896。参照は自作4枚、各768×896、最大0.4 MPに縮小。[方式・対応版・再現方法](docs/snapref.md)。

- 変更前143件、変更後153件。実生成完走78枚（資料・再計測を含む）。参照オフ2/3/4人、強度ゼロ対同一配置、生成中断後の2人、公式拡張を外した2人で、各対照とRGBバイト一致。BF16の同条件再実行も一致。UIは日本語・英語のブラウザー操作で3枚選択、削除、復元、強度0、再選択通知時の画像クリアを確認。完全なPNG Info往復は未検証。
- 公式単体のCharacter、Style、Two charactersを実行。修正前は公式併用でcond_indicesがなく停止。修正後に公式Character＋2人手動配置、Two characters＋2人、Style＋3人が完走。Character＋2人の自動配置は領域推定で1回停止。
- 人物別の2人・3人は135811〜135815の5組。カフェ、公園、海辺、夜景、花畑をシードごとに変更。各組でタグ・位置固定、A/B画像だけを交換。人数と髪色順の目視一致は各人数で交換前5/5、交換後4/5。海辺では混色・余分な人物。純粋な画像参照の3人は通常4/5、交換後4/5。服・眼鏡・リボンの混入は複数例。これは再現率や一般化性能の保証ではない。
- 1人指定で2人になった失敗あり。4人は1例のみ。位置交換、強度0.35、縦長、正方形、抱擁指定、タグのみの人物との混在を実行。位置を強制すると接触ポーズが成立しない場合がある。Aのみ画像でも他領域の画素は不変ではない。合成試験は各層の参照差分について負CFG、無割当、他人への直接注入がないことを確認。
- 実LoRA経路は自作の非ゼロrank 2試験重み（全28層の自己注意Q）で確認。学習済みキャラLoRA・共通画風LoRAとの併用品質は未評価。二重指定、不正画像、依存なし、マーカー不足、復元後の画像未指定を拒否。3人生成中断後の通常生成は成功。

|条件|秒|最大allocated / reserved GiB|VAE / K/V ms|
|---|---:|---:|---:|
|参照なし3人|7.97|6.07 / 6.32|—|
|BF16 3人 初回完走|18.69|7.45 / 8.25|782 / 1035|
|BF16 3人 再実行|11.82|7.46 / 8.26|172 / 801|
|FP8重み 3人|14.79|7.46 / 8.16|296 / 746|
|BF16 4人|13.52|7.82 / 8.45|未計測|
|BF16 2人 Hires.fix 832×640→1024×832|10.02|6.93 / 7.22|246 / 1331|

秒はForgeのprocessからpostprocess、VRAMはPyTorch。初回は入力エラー試験後。CUDAイベントによる参照処理合計。3人は各パス3回の取得で自己注意336回（28×12）に再利用。ジョブ間の画像キャッシュなし。FP8は読み込み後にスケールを戻し演算はBF16。各条件の初期状態が異なるため速度の優劣は未判定。16GB試験機ではBF16、1152×896、バッチ1、2人から推奨。

**判定**　実験機能として公開。安定版の判定は保留。G1は上記範囲のみ、G2〜G4は未達。G5は条件と手順を記録、公開審査は未実施。40層・高速化拡張・OOM・異なるAttention・マスク方式別比較・学習済みLoRA・ギャラリー拡大・ADetailerの参照転送は未検証。次の検証は同一構図でタグ矛盾の影響、顔と衣装の別評価、キャッシュとパッチの計測。ComfyUI移植にはreferencesのテンソル演算とIDをホスト非依存に保ち、ModelPatcherとCFG、参照取得、サンプラーを別実装する。ComfyUI版の検証は別管理。
