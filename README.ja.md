# Forge AutoCast

[English](README.md) · [導入方法](#導入方法) · [ライセンス](LICENSE)

**Forge Neo専用の拡張機能です。** 現在の対応モデルはAnima系です。reForgeには対応しておらず、今後も対応予定はありません。

txt2imgで、人物ごとにLoRA、キャラクター名、髪・服・小物を分けて指定します。LoRAを使う人と、タグだけで描く人を同じ画像に入れられます。Anima 28・40ブロック向けの独自実装で、[FreeFuse 論文](https://arxiv.org/abs/2510.23515) の考え方を参照しています。公式版や公式提携ではありません。

## 生成例

| 2人 · 自動配置 | 3人 · 位置を指定 |
| :---: | :---: |
| ![赤いコートと丸眼鏡のA、青いジャケットと白いベレー帽のB](docs/images/two.png) | ![AとBの右に、黄色いパーカーと星の髪飾りのCを追加](docs/images/three.png) |

どちらもAnima Base 1.0で、LoRAを使わずに生成しました。3人の例では「＋ 人物を追加」でCを足し、A・B・Cの印を左から順に顔を置きたい位置へドラッグします。

<details>
<summary>使用したプロンプトと生成設定</summary>

**ポジティブ**（3人の場合は `2girls` を `3girls` に変更）

```text
masterpiece, best quality, score_8, safe, anime illustration, anime coloring, clean lineart, 2girls, adult women, fully clothed, upper body, shoulder to shoulder, smiling, looking at viewer, outdoors, flower garden, daylight
```

**人物別プロンプト**（2人の場合はAとBのみ）

| | タグ |
| --- | --- |
| A | `long black hair, round glasses, red coat` |
| B | `short blonde hair, blue jacket, white beret` |
| C | `pink twin braids, yellow hoodie, star hair ornament` |

**共通ネガティブ**

```text
photorealistic, realistic, photo, 3d, worst quality, low quality, bad anatomy, text, watermark, nsfw, nude, cleavage, lingerie, swimsuit, cropped head, extra person
```

1152 × 896、30ステップ、CFG 4.5、Shift 3.5。シードは2人が `6342521`、3人が `6342522` です。

</details>

### キャラクターLoRAを使った生成例

| 2人 | 3人 |
| :---: | :---: |
| ![左からファレノプシス、タイトルホルダー](docs/images/lora-two.png) | ![左からファレノプシス、タイトルホルダー、エフフォーリア](docs/images/lora-three.png) |

2人の例は左が A [ファレノプシス](https://civitai.com/models/3040815?modelVersionId=3456263)、右が B [タイトルホルダー](https://civitai.com/models/3040794?modelVersionId=3456239) です。3人の例では右端に C [エフフォーリア](https://civitai.com/models/3040806?modelVersionId=3456255) を加えました。

リンク先のLoRAを導入し、各LoRAタグは対応する人物欄だけに入力してください。

<details>
<summary>LoRAタグ・人物別プロンプト・配置</summary>

**共通のポジティブ**（2人の場合は `3girls` を `2girls` に変更）

```text
masterpiece, best quality, score_8, safe, anime illustration, anime coloring, clean lineart, 3girls, umamusume, horse girls, horse ears, adult women, fully clothed, upper body, shoulder to shoulder, smiling, looking at viewer, outdoors, racetrack, blue sky, daylight
```

人物欄ごとに1行ずつ入力します。2人の場合はCを省略します。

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

**共通ネガティブ**

```text
photorealistic, realistic, photo, 3d, worst quality, low quality, bad anatomy, text, watermark, nsfw, nude, cleavage, lingerie, swimsuit, cropped head, extra person
```

「位置を指定」をオンにし、上から約35%の高さに印を置きます。左端からの距離は2人が25%・75%、3人が18%・50%・82%です。

Anima Base 1.0 · 1152 × 896 · 30 steps · CFG 4.5 · Shift 3.5 · シード（2人 / 3人） 135811 / 6342522

</details>

### 操作画面（LoRAなしの3人の例）

![Forge Neoのtxt2imgで人物別プロンプトと3人の位置を設定した画面](docs/images/ui-ja.jpg)

## 導入方法

Forge Neoを停止し、Forge Neoのルートフォルダで次のコマンドを実行します。

```sh
git clone https://github.com/asugonomi/forge-autocast.git extensions/forge-autocast
```

Gitを使わない場合は[ソースZIP](https://github.com/asugonomi/forge-autocast/archive/refs/heads/main.zip)を展開します。`forge-autocast-main` を `forge-autocast` に変更して `extensions` に入れ、`extensions/forge-autocast/metadata.ini` があることを確認してからForge Neoを起動します。モデルやLoRAは付属しません。

**表示言語** は Settings → Forge AutoCast → Language / 言語 で日本語（初期値）またはEnglishを選びます。設定を適用（Apply settings）後、UIの再読み込み（Reload UI）を実行してください。Forge Neo本体の言語とは個別に設定できます。

## 最初の2人

1. txt2imgのポジティブ欄に `2girls, adult, linking arms, upper body, outdoors, park` のように人数・構図・背景を入力します。全員に使う画風LoRAもここに入れます。
2. ネガティブ欄の上にある「Forge AutoCast」を開き、「有効」にチェックします。AとBの欄に、それぞれの人物だけに使うタグを入力します。ネガティブ欄は共通です。
3. バッチ1、回数1、Refinerと参照画像を無効にして生成します。最初は Hires.fix と顔補正をオフにすると結果を確かめやすくなります。

|人物別プロンプト|入力例|
|---|---|
|A|`<lora:character_a:0.9>, trigger_a, long black hair, red coat, round glasses`|
|B|`short blonde hair, blue jacket, white beret`|

LoRAは使いたい人の欄に直接書きます。`character_a` と `trigger_a` は手元の登録名と識別語に置き換えてください。トリガーがない場合は `trigger_a` を省略できます。両方の欄にLoRAを使えます。両方ともタグだけで試す場合はAを `long black hair, red coat, round glasses` にします。背景や共通の服装はポジティブ欄で指定します。

## 人数を変える

- 「＋ 人物を追加」でC、Dと入力欄が増えます。新しい欄にそのままタグを入力できます。小物を別に配置するときも同じボタンを使います。
- 右の「削除」でその欄と位置を外します。後ろの人のタグ、LoRA、位置、種別は一緒に繰り上がります。直前の削除は「削除を戻す」で取り消せます。元の位置にほかの人がいたら、戻した人の印を動かしてください。
- 共通欄の人数タグは自分で変更します。3人なら `3girls` などにします。末尾の未入力欄は保存されません。途中の空欄は削除するか、タグを入れてください。
- 各欄に `A:` や `B:` は不要です。欄内の改行はタグの区切りになります。以下の例のように英字を付けた複数行を空の欄にまとめて貼り付けても、対応する欄に分かれます。ほかの欄の入力を上書きする場合は貼り付けを中止します。

## 位置を指定する場合

初期値は自動配置です。場所を決めたいときは「位置を指定」をオンにして、正方形の図でAやBの印をドラッグします。人物は顔、小物は中心を目安に置きます。

- 点線は自動配置の印です。ドラッグして離すと色が付き、その位置を使います。線の間にも置けます。決めたい人だけを動かせば、残りは自動です。
- 左上が横0％・縦0％、右下が横100％・縦100％です。縦長や横長の画像でも図は正方形で、位置は生成画像の幅と高さに対する割合で反映します。
- 色の付いた印を別の色付きの印に重ねると位置を交換します。一覧で人物を選んでから図の空いた場所をクリックしても移動できます。ドラッグ中のEscで移動を取り消せます。
- 一覧の「×」でその位置だけを解除できます。「すべて自動に戻す」は全員の指定を消します。「位置を指定」のチェックを外すだけなら、同じ画面で位置を保持します。
- 人物以外は位置を決めてから「人物」を「小物など」に変えます。四角い印になり、人数と顔補正の対象から外れます。共通欄の人数に含めません。
- キーボードでは印にフォーカスし、矢印キーで1％ずつ、Shiftと矢印キーで10％ずつ動かせます。Enterでその位置に指定、Deleteで解除します。

### 人物と白猫

共通欄に次のタグを入れます。

```text
1girl, adult, upper body, sitting, indoors, wooden table, window, sunlight
```

AとBに次のタグを入れ、Aを左上寄り（横30％・縦30％）、Bを右下寄り（横70％・縦70％）の「小物など」にします。

```text
A: long black hair, round glasses, red sweater
B: white cat, blue eyes, sitting
```

### 小物だけの配置

青い球と赤い立方体の例です。共通欄は `no humans, simple background, white background, still life, geometrical shapes, two objects`。Aを横30％・縦30％、Bを横70％・縦70％に置いて、両方とも「小物など」にします。

```text
A: blue sphere, glossy
B: red cube, matte
```

位置を指定すれば1人や小物1つでも使えます。1つだけを描く場合は、共通欄の `two objects` も外してください。

### 服装と動作

共通欄は `2girls, adult, side by side, upper body, looking at viewer, outdoors, park`。Aを横30％・縦30％、Bを横70％・縦30％に置きます。服や動作はその人の欄にまとめます。入力タグを文章に変換する処理はありません。

```text
A: long black hair, round glasses, red coat, smile, peace sign
B: short blonde hair, blue jacket, white beret, waving
```

3人のときは共通を `3girls, adult, group photo, shoulder to shoulder, upper body, looking at viewer, garden` とし、次の例では横10％・50％・90％、縦は全員30％から試せます。

```text
A: long black hair, round glasses, red coat
B: short blonde hair, blue jacket, white beret
C: pink twin braids, yellow hoodie, star hair ornament
```

動作を指定するなら、例えばAに `peace sign`、Bに `waving`、Cに `hand on own chest` を加えます。表情を替える場合は `eyes closed, smile` と `one eye closed, tongue out` などを各欄に振り分けます。全員の関係を示す `linking arms` や `group selfie` は共通欄に入れます。

本を読む人と傘を持つ人を描き分ける場合は、共通欄を `2girls, adult, side by side, upper body, outdoors, park` とし、AとBを横30％・70％、縦30％に置きます。

```text
A: long black hair, round glasses, red coat, holding book, reading
B: short blonde hair, blue jacket, white beret, holding yellow umbrella, open umbrella
```

本や傘を持つ人だけ入れ替えるときは、服の後ろにある2つずつのタグを交換します。

### 衣装が混じるとき

- 共通欄のタグは絵柄や持ち物の出方にも影響します。Anima Baseで3人全員に白い帽子が出た例は、共通欄の `group photo` を `anime coloring` に替えると、指定した1人だけになりました。絵柄も変わるので、アニメ塗りを想定した場合の例です。

- 同じ人物の中で色が混じるときは、衣装の部位と色を組にします。3人の中央で着物全体が赤くなった例では、`blue kimono, red detached sleeves, obi` を `red detached sleeves, blue obi, (blue kimono:1.2)` に変更すると、袖が赤く、身頃が青くなりました。青い帯を想定した例です。別の色にしたい場合は帯の色も合わせてください。
- 隣の人の服や飾りが移るときは、共通欄に個人の特徴が混ざっていないか確認し、点を顔の位置に寄せてみてください。例えば4人の自撮りで2段に配置したのに顔が上半分に集まったら、下の2点を画像の高さの20％ほど上げます。シードを固定し、一度に変えるのは点かタグのどちらかにすると比較しやすくなります。
- 人物と重なる小物が消えるときは、テーブルや空などが見える場所に移します。人物が身につける物はその人の欄に `white beret` などと書き、独立して位置を決めたい物だけを別の欄にします。

一番上と下の印が画像の高さの10％以上離れ、2〜4人を全員配置したときは、詳細の「生成途中で領域を補正」で顔と髪の反応を一度照合できます。顔が横一列に集まり、指定した各列に1人ずつ対応する場合は横位置を優先します。判断できないときは元の領域を維持します。別途、顔検出器を使う「顔位置に合わせて自動再生成」も選べます。通常の位置指定と途中補正には検出器は不要です。

配置は目安です。顔・衣装・髪飾り・手の所属を完全には固定できません。画角、ポーズ、人数の条件が配置と競合すると、上下の指定が弱くなったり、人物が隠れたりします。指定点を変えると背景やポーズも変わる場合があります。端に寄せるほど画面からの見切れに注意してください。

## LoRAと入力補助

1つの欄に1人または1要素を指定します。半角カンマ区切りで各欄600文字以内です。名前・髪型・物の名前など、ほかの欄にない語句を入れると自動分離の手掛かりになります。自動配置ではA、B、Cの順に左から並ぶとは限りません。下記のLoRA名と識別語は実際のものに置き換えてください。

```text
A: <lora:character_a:0.9>, trigger_a, green dress
B: <lora:character_b:1>, trigger_b, blue kimono
C: character name, purple dress
D: short blonde hair, blue eyes, blue jacket, white beret
```

- `<lora:登録名:強度>` だけを入力した場合は、保存済みの識別語や手元の付随情報、モデルのメタデータを順に調べます。識別語が1つに決まらなくても、A に `<lora:character_a:0.9>`、B に `<lora:character_b:1>` のように入力できます。
- 人物別LoRAがあり、識別語がない場合やT5で語句を区別できない場合は、指定位置を優先して柔らかな領域に分けます。位置指定がなければA、B、Cの順に左から割り当てます。この場合は語句を使う途中補正を省略し、生成情報に `AutoCast Routing: spatial` を記録します。構図が複雑なときは位置を指定してください。学習時に特定のトリガーに依存したLoRAは、省略すると再現性が下がることがあります。
- 人物別の入力中にLoRAカードをクリックすると、選択中の欄にタグを挿入します。必要なら識別語を追記できます。同じカードをもう一度押すとタグを取り消せます。識別語を編集済みの場合は欄の内容を確認してください。共通欄をクリックすると通常のカード入力に戻ります。
- TagComplete Neo が有効な環境では人物別欄でタグ候補を使えます。補完用データの取得や常時監視はこの拡張では行いません。
- 1つの欄につきLoRAは任意の1本まで。強度は固定値です。同じLoRAを2人には指定できません。共通欄にも同じLoRAがある場合は、生成時の重複を取り除きます。共通欄だけのタグを自動で分類・振り分けする処理はありません。位置指定がない場合、人物別が空か1人だけなら共通欄だけで通常生成します。
- AND、BREAK、途中切替、スケジュール強度は対象外です。別の拡張が条件やAttentionを変える場合は同時利用できないことがあります。

## 描き分けの調整

- 「生成途中で領域を補正」は詳細にあります。標準はオフです。途中の反応を最大3回見直し、安定して対応付けられる場合に更新します。上下の幅が画像の高さの10％以上ある2〜4人だけを全員配置した場合は、全体の約4分の1の時点を目安に1回照合します。人物別の描写がある2〜4人では顔・髪・胴体の反応も使います。人数が合わない候補や、別人との入れ替わりが疑われる候補は見送ります。結果はシードにより変わり、衣装や装飾の混入が残る場合があります。
- 「顔位置に合わせて自動再生成」は2〜4人用です。初回画像から人数分の顔を検出し、それぞれの人物に対応付けられたときに、同じシードでもう一度生成します。追加の処理時間がかかります。導入済みの ultralytics と `models/adetailer/segm/99coins_anime_girl_face_m_seg.pt`（検証済みのハッシュ）が必要です。検出できないときは初回を使います。自動ダウンロードはありません。
- 「ADetailerの顔補正に人物別設定を使う」は詳細にあり、新規入力ではオンです。ADetailer本体で顔検出器（例：`AnzhcFace-v2-768MS-seg.pt`）を有効にしてください。各顔のマスクと人物領域を照合し、共通プロンプトに該当する1人の描写とLoRAだけを加えます。位置指定をオフにしても使えます。検出しない顔、マスクの結合・反転、別モデル、顔以外の検出器、判定の曖昧な顔には指定を加えません。補正用の追加指定は共通プロンプトと併用し、ネガティブはADetailer側の入力を使います。PNG生成情報の `AutoCast ADetailer` には処理順に人物記号が記録され、未割当は `-` になります。旧PNGから復元すると保存時の設定が優先されます。
- Hires.fix は同じモデルと追加モジュールで使います。1回目で決まった人物領域を拡大後の格子に合わせて引き継ぎ、拡大用の共通プロンプトも反映します。顔位置による再生成は初回の解像度でのみ実行します。
- 「マスクを記録」を有効にすると、生成後に「直近のマスクを確認」で領域を確認できます。Aは赤、Bは水色、Cは黄色、Dは緑です。色は衣装色を意味しません。「観測のみ」では人物別のLoRAや追加描写を適用しません。

## 気に入った画像だけ後から拡大する

1. AutoCastとADetailerを有効にし、ADetailerの顔検出器で「Hires.fixのみ」をオンにします。AutoCastの詳細で「ADetailerの顔補正に人物別設定を使う」がオンか確認してください。
2. Hires.fixをオフにしてtxt2imgで生成します。ここでは顔補正を行いません。
3. 共通欄・人物欄・位置・モデルを保ち、txt2imgのギャラリーで元画像を選択してHires.fixの拡大ボタンを押します。初回の人物領域を拡大し、顔ごとに共通指定と該当する人物の指定を使います。

等倍で生成した直近32枚の領域をメモリに保持します。画像の画素と各人物の設定を照合するため、別の画像や人物欄の入れ替えには流用しません。再起動後、履歴から外れた画像、画素が変わったJPEGなどは元の領域を復元できません。PNG Infoで戻せるのは入力設定です。

## PNGとAPI

生成PNGを「PNG Info」に読み込んでtxt2imgに送ると、人数分の欄、詳細設定、有効な位置と種別を復元します。生成情報を残したPNGを使ってください。通常のPNG生成情報ではAutoCastを無効にします。

旧版の2人用の選択欄で作ったPNGは、同じ名前とSHA-256のファイルが登録されていれば、LoRAタグ・強度・識別語・追加の描写をAとBの欄に移します。新しいPNGのLoRAタグは現在のForgeの登録名で解決します。記録がない内容は復元できません。

旧版のAPIを利用している場合は、`alwayson_scripts` のキーを `Anima AutoCast` から `Forge AutoCast` に変更してください。PNGの生成情報は従来の形式で読み込めます。

`alwayson_scripts` の `Forge AutoCast` の `args` は0番始まりです。引数の順序と形式は従来どおりです。14番には `A: red coat\nB: blue jacket` のように、英字を付けた行を改行で区切った文字列を渡します。

|位置|入力|
|---|---|
|0|有効|
|1〜6|旧API互換。新しい入力では `"", 1, "", "", 1, ""`|
|7〜11|マスク記録、推定ステップ、境界の平滑化、デバッグ記録、観測のみ|
|12〜15|`"人物別入力"`、`false`、人物別プロンプト、顔位置での再生成|
|16、17|生成途中の補正、ADetailer連携。省略時はいずれも無効|
|18、19|位置を指定するか、配置のJSON文字列。省略時は自動|

19番には `{"A":[1.45,1.91],"B":[4,4,"item"]}` のようなJSON文字列を渡します。横・縦の順で、それぞれ `0.5 + 5 × (左端または上端からの割合)` を使います。範囲は0.5〜5.5、小数は3桁まで保持します。例のAは横19％・縦28.2％です。旧版の1、2、3、4、5は10％、30％、50％、70％、90％に対応します。

小物などには3番目に `"item"` を付けます。未指定は自動です。同じ位置の重複や、入力のない欄への配置はできません。18番がfalseなら配置は使いません。以前の2人用APIの引数も受け取れます。

APIで Hires.fix を使う場合、追加モジュールは省略するか、`"hr_additional_modules": ["Use same choices"]` を指定します。空のリストは初回と異なる構成を指すため使えません。

生成PNGにはAutoCast Settingsと必要に応じてAutoCast Regions等が含まれます。共有前には入力内容を確認してください。デバッグを有効にすると拡張内の local に人物別の文章や領域情報が保存されます。配布用ファイルには含めていません。

## 更新・削除・復旧

Forge Neoを停止してから作業し、完了後に起動してください。

- Gitで導入した場合は、Forge Neoのルートで `git -C extensions/forge-autocast pull --ff-only` を実行します。
- ZIPでの更新や旧版からの移行は、旧フォルダ（`sd-forge-anima-autocast` または `forge-autocast`）を丸ごと `extensions` の外に退避してから新規導入します。保存済み識別語を引き継ぐ場合だけ、退避先の `local/settings.json` を新しいフォルダの同じ場所にコピーします。
- 削除するときは拡張フォルダを `extensions` の外へ移動します。旧版へ戻すには退避したフォルダを戻してください。複数の版を同時に置かないでください。

## ライセンス

Forge AutoCast は [GNU Affero General Public License 第3版](LICENSE) またはそれ以降の版（`AGPL-3.0-or-later`）の条件で利用できます。無保証で提供します。[設計と依存関係](PROVENANCE.md)・[検証記録](VALIDATION.md)
