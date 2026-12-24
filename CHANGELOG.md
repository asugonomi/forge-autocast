# SnapRef · Character & Style

- 人物別の「キャラ＋画風」で、1枚の参照画像から容姿と画風の両方を反映できます。既定は従来どおり「キャラ再現」です。
- Select **Character & Style** per person or send `"mode":"cs"` in the reference payload. PNG Info restores each selection. Existing prompts and reference defaults are unchanged.

## SnapRef modes and one-person placement

- 人物ごとにキャラ再現・画風再現を切り替え、大きな参照画像を自動縮小します。1人の入力と位置のみの指定に対応しました。
- Choose Character or Style per reference. Use A alone or move A with just the main prompt. Large images are downsampled. PNG Info preserves the selection and strength without the image.
- Verified Anima Native Tools, Hires.fix and ADetailer face matching. See [validation](VALIDATION.md) for limitations.

## Experimental · SnapRef v3

- Experimental manual Character reference routing for Forge Neo and the pinned optional SnapRef extension. Added a trailing API string, image controls and PNG reselection. Existing argument positions 0–19 are unchanged.
- 公式パネルの参照記録を人物別フックから分離。画像参照は初期オフ。手動配置を使う実験機能です。
