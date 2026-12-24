# Design, dependencies and attribution / 設計・依存関係・出典

Forge AutoCast is an independent implementation for Forge Neo. It uses the host's extension API to associate individual prompts with image regions and apply LoRA updates locally. The source tree contains the extension, its tests, documentation and license. Host code, external extensions, model weights and generated examples are excluded.

## 設計の由来

[FreeFuse](https://arxiv.org/abs/2510.23515) の空間ごとの残差制御、注意の反応に基づく位置推定と他者の識別語の抑制を参考にしました。論文の公式実装や公式提携ではありません。人物別条件の構築、領域推定、LoRAの適用、入力欄、配置図、PNG情報の復元、拡大時の引き継ぎは本拡張で実装しています。

- [複数人物と位置を扱うUIの参考](https://docs.novelai.net/en/image/multiplecharacters/) と [Cross-Attention Guidance](https://arxiv.org/abs/2304.03373v2) を参照しました。人物ごとの中心を正規化座標で保持し、距離と画像特徴から適用範囲を推定します。
- [One Adapter per Token](https://arxiv.org/html/2612.21383v1)、[Training-free Regional Prompting](https://arxiv.org/html/2411.02395v1)、[MultiCompose](https://arxiv.org/html/2608.03708v1) を人物別の条件と衣装の分離方法の検討に用いました。
- Forge Neo のスクリプト、UI、プロンプト、組み込みLoRA、AnimaのAttentionの各インターフェースを使用します。識別語を区別できない人物別LoRAでは座標と入力順を使います。顔補正時には検出マスクと各領域との重なりを照合します。
- 配置のずれ、服装やアクセサリーの混入は残る場合があります。論文で報告された性能を保証するものではありません。

## Runtime dependencies / 実行環境

Versions below describe the environment used for testing. These packages and their code are not bundled. Their respective terms apply separately.

|配布元・版|用途|ライセンスと再配布時の確認点|
|---|---|---|
|[Haoming02 / Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/22505e9e8aa30c5a0433ebab5d95d41daedc08fd) neo 22505e9e（ローカル変更あり）|UI、生成、組込LoRA、T5|GNU AGPL v3。対象LICENSEに AUTOMATIC1111、lllyasviel、Haoming02 の表示。著作権・ライセンス、改変通知、対応ソースとネットワーク提供時の条件を確認|
|[Python Software Foundation 3.13.15](https://www.python.org/downloads/release/python-31315/)|標準ライブラリ、[hashlib](https://docs.python.org/3.13/library/hashlib.html)|PSF License Version 2 と付属ライセンス。通知保持、変更の要約等|
|[Gradio 4.40.0](https://pypi.org/project/gradio/4.40.0/)|UI部品|Apache-2.0。LICENSE、該当するNOTICE、帰属・変更の表示|
|[PyTorch 2.11.0+cu130](https://pytorch.org/)|テンソル、モジュールフック|BSD-3-Clause。元の著作権表示・条件・免責保持、推奨表示の制約。付属の第三者コード、CUDA関連は別途確認|
|[Hugging Face Safetensors 0.8.0](https://huggingface.co/docs/safetensors/index)|選択ファイルの読み出し|Apache-2.0。LICENSE、該当するNOTICE、帰属・変更の表示|
|[Pillow 13.0.0](https://pillow.readthedocs.io/en/stable/about.html)|マスク表示|MIT-CMU。Secret Labs AB、Fredrik Lundh、Jeffrey 'Alex' Clark と各貢献者。著作権・許諾表示、名称利用条件を保持|

## Optional integrations / 任意の連携

|配布元・確認版|用途|ライセンスと再配布時の確認点|
|---|---|---|
|[TagComplete Neo](https://github.com/eduardoabreu81/sd-webui-tagcomplete-neo) 4ca861b|有効時の入力補完|MIT。Dominik Reh の著作権と許諾表示を保持|
|[ADetailer for Neo](https://github.com/abzaloff/aadetailer-neoforge) e3451e2、生成情報25.3.0|顔検出後の個別補正|AGPL v3。ライセンス原文、著作権・改変の表示、対応ソースおよびネットワーク提供条件を確認|
|[Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.115|任意の顔位置再生成|ローカルの配布情報では AGPL-3.0。ライセンス原文と権利者表示、配布範囲、対応ソースの提供条件、検出器固有の条件は別途確認|

導入済みの拡張や顔検出器を使用します。自動ダウンロードは行いません。外部のモデル、LoRA、検出器にはそれぞれの利用条件があります。

## License

Forge AutoCast is licensed under the GNU Affero General Public License, version 3 or any later version, at your option. See [LICENSE](LICENSE) and the [corresponding source](https://github.com/asugonomi/forge-autocast). SPDX identifier: `AGPL-3.0-or-later`.

## Optional SnapRef bridge

Independent target-only log-normalizer routing in `references.py`. The pinned Python bridge in `snap_bridge.py` imports an existing extension at runtime. No upstream code is redistributed. See [revision and rights checks](THIRD_PARTY_NOTICES.md) and [design](docs/snapref.md).
