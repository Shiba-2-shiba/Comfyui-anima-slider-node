# Anima Slider CK起動・学習互換性の検証

## 確認内容

- 独立したCPU環境で既存テストと回帰テストを実行。部分注入、checkpointのON/OFFと正負倍率再現、勾配の切断・NaN/Inf、学習中断、排他、モデル設定の復元を分けて確認する。
- ComfyUIのリポに依存が入った環境で、実際のノード登録、Predict2＋AttentionTensorContainerのdispatch、生成したsafetensorsの標準LoRAロードを検証する。安定版 v0.47.0（`4ff9e843`）、ユーザーの調査基準 `82994d9`、調査時点の master `9e7bef5` を使用。
- CPUのCK試験では、実ComfyUIのCKコンテナー入口に「到達したら失敗する」テスト用処理を置く。学習context内では入口を通らずSDPAでQ/K/Vを含む全16テンソルの勾配とQ/K/V upの更新を確認。context外では入口が再度選ばれる。**CKの実GPU演算は未実施**。
- ブラウザーE2Eでは配布workflowを読み込み、保存済み接頭辞を維持し、プロンプト変更時だけ再入力する契約を確認する。チェックポイント未配置でも可能なUI検証であり、画像生成試験ではない。

## 実施結果

| 確認 | 結果 |
| --- | --- |
| Linux / Python 3.12.16 / PyTorch 2.8.0+cpu / comfy-kitchen 0.2.42、v0.47.0指定のPython全体 | PASS: 160件、追加のsubtest 21件 |
| Node.js標準テスト | PASS: 11件 |
| 実ComfyUIの登録・CK入口の迂回/復元・safetensors保存・標準LoRAロード | PASS: v0.47.0、`82994d9`、master `9e7bef5` |
| 実ComfyUI frontendで配布workflowの読込とLoRA名の保存・変更 | PASS: 1.59.15（v0.47.0）、1.60.3（master `9e7bef5`）。ローカルChromium、CPU起動・モデルファイルなし |
| RTX A4000上のCK起動、実モデルの学習、CUDA QPOLA、画像品質 | NOT RUN |

## 再実行

```bash
python -m pytest tests -q
node --experimental-vm-modules --test tests/test_lora_name_sync.mjs
ANIMA_COMFYUI_TEST_ROOT=/path/to/ComfyUI python -m pytest tests/test_attention_comfy_integration.py -q
# 上記ComfyUIをCPUモードなどで起動した後。Playwrightはテスト用依存。
python tests/comfy_browser_smoke.py http://127.0.0.1:8188 /path/to/chromium
```

## Paperspace / RTX A4000での最小確認（未実施）

1. 既存ComfyUI・モデルは置き換えず、修正版のカスタムノードで起動。設定は `--use-ck-attention` のまま。比較のため、ComfyUI SHA、torch、comfy-kitchen、モデルファイルとseedを記録。
2. 実際に使用したAnima 2.9Bの同じcheckpointで、AdamW・512×512・3 step・checkpoint ONから。元試験のrank・alphaおよびpresetを維持。短縮で評価を飛ばす場合、別に初回・最終評価付きでも確認。
3. レポートが `attention_training.backend=pytorch_sdpa`、`core_covered_sites=80`、`restored=true`、`steps_checked=3` で、初回・最終stepの `missing=0`、`nonfinite=0` を確認。 `attn_mlp` 全40ブロックなら400モジュール×up/down、`attn_only` なら320×up/down。include/exclude等で対象を絞った場合には実際の件数を使う。Q/K/Vのup集計と同一プロセスでの通常生成も確認。
4. 停止ボタンを押した試行で当該ジョブが成功保存されず、続く通常生成・学習が動くことを確認。QPOLAはCUDA専用のため別途短時間試行。
5. 本学習後、同じprompt・seed・sampler・解像度を使い、LoRA強度0、0.25、0.5、1.0を比較。技術検査に合格しても画像崩れの解消は別の判定とする。既存LoRAを再度ロードするだけでは学習し直したことにならない。

本番GPUの消費VRAM・時間・画質・実QPOLAの動作は、このCPU結果からは判断できない。
