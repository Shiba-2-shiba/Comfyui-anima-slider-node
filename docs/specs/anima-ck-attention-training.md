# Anima SliderのCK起動環境対応 実装仕様書・実装計画

- 文書バージョン: 1.0
- 作成日: 2026-12-03（日本時間）
- 対象: https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node
- 実装担当: dots
- 推奨配置先: `docs/specs/anima-ck-attention-training.md`
- 本書の状態: 実装前の仕様。以下のテスト結果や改善後の画質を、実施済みとは扱わない。

> **実装者向け**: 本書を仕様と実装計画の両方として使用する。第11節のタスクを順に実施し、各タスクで不具合を検出するテストと修正後の結果を確認する。superpowersの実装用スキルが利用できる環境では、subagent-driven-developmentまたはexecuting-plansの手順を適用できる。Git操作とレビュー手順は、dots側の依頼内容およびリポジトリの指示に従う。

**Goal:** ComfyUIを `--use-ck-attention` で起動したまま、AnimaのLoRA学習では必要な全層へ正しい勾配を流し、学習終了後に元のAttention設定へ復元する。

**Architecture:** 学習対象モデルの `ComfyAttention` を学習セッション中だけComfyUIの `attention_pytorch` に固定する。既存のRoPE・凍結層の勾配対応とcheckpoint再計算の状態を整合させ、各optimizer step前に全選択LoRAの勾配を検査する。

**Tech Stack:** Python 3.10以上、PyTorch、ComfyUI、既存のsafetensors保存処理。新しい実行時依存パッケージを追加しない。

**Spec:** 本書。要件・実装手順・受入条件・出典を自己完結させている。

## 1. 実装の目的と範囲

### 1.1 利用者が期待する動作

| 場面 | 修正後の動作 |
|---|---|
| ComfyUIの起動 | 既存の `--use-ck-attention` を維持できる |
| 通常の画像生成 | そのモデルに設定された元のAttentionを使用する |
| AnimaのLoRA学習 | teacher、trajectory、student、学習前後の評価にPyTorch SDPAを使用する |
| backwardとcheckpoint再計算 | forwardと整合する学習用Attention・RoPE・凍結層演算・LoRA状態を使用する |
| 正常終了、例外、中断 | 変更したAttention設定等を復元する |
| LoRAの勾配欠損 | 該当stepのoptimizer更新と成果物保存に進まず、原因を示して停止する |

ここでいうCK対応は「CKで起動した環境との共存」である。CK INT8 Attentionのカーネルにbackwardを追加する開発は含めない。学習中のAttentionの速度・VRAM使用量はSDPA側のものとなる。

### 1.2 対象とする既存機能

- Anima baseの28ブロック版、およびAnima 2.9Bの40ブロック版。
- AdamWノードとQPOLAノードの共通学習経路。
- 既存のinclude/exclude、network preset、reg_dims、reg_lrs。
- 既存のdirection_loss。特にenhance_onlyとbidirectionalのcheckpoint動作。
- gradient_checkpointingの有効／無効。
- 既存ワークフローの読み込み、ノードID、入力・出力スキーマ、LoRAの保存キー形式。

### 1.3 今回の変更に含めないもの

- ComfyUI本体、comfy-kitchen、MOSSリポジトリの変更。
- CK native backward、近似勾配、straight-through estimatorの新規実装。
- 学習率、loss、teacherの定義、プロンプト、rank/alphaの既定値の変更。
- 学習データや生成画像を見て自動調整する機能。
- 新しいAttention選択UI、未知のthird-party overrideへの汎用対応。
- モデル配置・量子化・optimizerの全面的なリファクタ。
- 学習中に同じモデル実体を並列推論する新しい基盤。

`Load LoRA` の交換・独自ローダーの追加は、本対応の解決方法に含めない。

## 2. 調査の基準と確認済みの事実

### 2.1 基準バージョン

| 対象 | 基準 |
|---|---|
| Animaノード | `fe3dc33bb0f19878106bc43e96b32066019ebfa3` |
| 参考MOSSノード | `f4ff23da33b199de0e01c29362056d7853322e2c` |
| 利用者のComfyUI | `82994d9cb928d3d88cbf1c0e02d87a715aca6398` |
| 利用者のcomfy-kitchen | 0.2.42。対応する調査コミットは `6022b48b7e39fdd31f0124de268a8267af46d4e0` |
| 利用者の実行環境 | Paperspace、Python 3.14、PyTorch 2.13.0+cu130、NVIDIA RTX A4000 16GB |
| 利用者のベースモデル | Anima Delta Mix2.9V8。学習と生成で同じファイルを使ったとの確認あり |

実装開始時に最新HEADとの差分を確認する。上記SHAは調査基準であり、最新の変更を古い状態へ戻す指示ではない。対応判定は必要なAPIとモデル構造を確認して行い、コミット文字列の完全一致を必須にしない。

### 2.2 今回の障害で観測されたこと

- LoRA強度0では正常に生成し、強度を上げると画像が崩れる。
- 保存ファイルはnativeの40ブロック、400 LoRAモジュール、800 up/down行列。
- rank=16、alpha=16、alpha/rank=1。保存テンソルにNaN/Infは検出されていない。
- 400個のlora_upのうち240個が完全にゼロ。
- ゼロの掲載例はSelf/Cross AttentionのQ/K/Vであり、240は「40ブロック×2種類×3投影」と一致する。
- 元の診断JSONにはゼロの名前が8件だけ載っているため、全240件の内訳を実測確認したとは扱わない。

これらは学習時のQ/K/V勾配切断を強く示す。ゼロ行列自体が画像を壊すという意味ではなく、画像崩壊の全原因が解決したかは再学習後の評価で確認する。

### 2.3 コードで確認できた経路

1. 指定版のAnimaはCosmos Predict2のAttentionを使い、各Self/Cross Attentionから `preferred_attention=self.comfy_attention` を渡す。[S3]
2. ComfyUIの選択順序は、`optimized_attention_override`、`preferred_attention.function`、起動時の通常backendの順である。モデル内の優先関数はCKのcontainer量子化処理より前に評価される。[S4]
3. 指定版のCKの当該経路はQ/K/Vをdetachして新規バッファへ出力し、その直接呼び出し経路にQ/K/Vへのbackwardがない。[S5]
4. MOSSノードは学習セッション全体でComfyAttentionをPyTorchへ切り替え、終了時に復元する。勾配欠損もoptimizer前に検査する。[S1][S2]
5. Animaノードの既存互換処理はRoPEを対象としており、Attentionの同等の切り替えはない。現行の勾配欠損集計はデバッグ用である。[S6][S7]

## 3. 共通制約と設計判断

### 3.1 必須制約

- 新しい依存パッケージを追加しない。Python 3.10互換を維持する。
- 学習中のAttention固定は自動で行い、無効化用のUIや「エラーを無視して続行する」設定を追加しない。
- 起動フラグがCKかどうかだけで分岐しない。モデル内に既に設定されたbackendも含め、対象学習経路をSDPAへ固定する。
- ComfyUIのラッパー付き `attention_pytorch` を使う。`torch.nn.functional.scaled_dot_product_attention` をComfyUI関数の代わりに直接代入しない。
- 新たなプロセス全体の `optimized_attention` 差し替えや、import済みエイリアスの一括書き換えを行わない。既存のRoPE互換処理は維持する。
- `ComfyAttention.config`、モデルstate dict、元チェックポイントの重みを本機能のために変更しない。
- 元の関数は同じcallableオブジェクトへ戻す。「元はCKだったはず」と推定して作り直さない。
- 必須の勾配検査は `ANIMA_SLIDER_DEBUG` の値に依存させない。
- GPUの実行結果がない場合、CPUテストのPASSを実機検証のPASSとして記載しない。

### 3.2 採用方式

| 方式 | 判断 |
|---|---|
| モデル内ComfyAttentionを一時変更 | 採用。MOSSに先例があり、指定Anima経路でCK量子化前に選択される |
| transformer_optionsへoverrideを注入 | 今回は採用しない。現行apply_modelはpatcherのmodel_optionsをそのまま渡しておらず、変更範囲が増える |
| グローバル関数差し替え | 採用しない。他モデルやimport済みエイリアスへの影響を増やす |
| CK本体にbackwardを追加 | 今回の範囲外 |

本書の具体的な関数名、レポートキー、検査頻度は実装判断として定める。既存HEADの事情で名前の変更が必要な場合は、対応関係を実装報告に残し、要件と受入条件を維持する。

### 3.3 レビューで重点的に見る条件

1. 起動フラグはPyTorchでも、モデル内のpreferred backendがCKになっている場合。
2. checkpointの再計算がforward時のAttention・凍結層演算・LoRA正負倍率を再現するか。
3. 初回downのゼロ勾配、lr=0、対象を絞ったpresetを欠損と誤認しないか。
4. context進入途中、optimizer、cleanup、中断で例外が出ても復元するか。
5. CPUの偽backendを使った試験と、実ComfyUIのdispatchを使った試験を区別できているか。

これらは第9節のテストで確認する。

## 4. Attention互換contextの仕様

### 4.1 配置とインターフェース

`anima_slider_node/autograd_compat.py` に以下を追加する。ComfyUIのimportは関数実行時に行い、通常のCPUテストのモジュールimportを妨げない。

~~~python
@contextmanager
def training_attention_context(
    diffusion_model: torch.nn.Module,
    *,
    expected_block_count: int,
) -> Iterator[dict[str, object]]:
    ...
~~~

呼び出し側は `model_profile["anima_block_count"]` をexpected_block_countに渡す。コンテキストが返すsummaryの型とキーは第7節に従う。

### 4.2 進入時の処理

1. `ComfyAttention` と `attention_pytorch` を読み込み、必要なAPIが利用可能か確認する。
2. モデルのblocks数が期待値と一致するか確認する。
3. 全ブロックのSelf/Cross Attentionに対応するComfyAttentionがあるか確認する。
4. diffusion_model配下のComfyAttentionを列挙し、同一オブジェクトの重複を除いて保存する。
5. 最初の変更より前から復元可能なtry/finallyで保護する。
6. 各対象の元のfunction、method、および必要に応じて属性の存在状態を保存する。
7. functionをattention_pytorch、methodをpytorchへ設定する。
8. 必須の全Attention箇所が切り替え対象に含まれることを確認して、学習を開始する。

40ブロックではSelf/Cross合わせて80箇所、28ブロックでは56箇所の中核Attentionを確認する。追加のComfyAttentionが存在する可能性があるため、モデル全体の検出総数を80または56へ固定しない。共有オブジェクトは一度だけ変更するが、全中核箇所がカバーされていることを確認する。

既にPyTorchが指定された対象も正常に扱う。「対象は見つかったが実質的な変更は0件」と「必要な対象を発見できなかった」を区別する。

### 4.3 優先overrideと未知API

- 実際のapply_model呼び出しに渡るtransformer_optionsに有効な `optimized_attention_override` がある場合は、今回の互換経路ではサポートしない理由を示して停止する。
- 別の拡張が設定したoverrideを黙って削除・上書きしない。
- 現行では渡されていないpatcher.model_optionsを、この対応を理由に新しく丸ごと伝播させない。
- 対応クラス・関数の欠落、中核Attentionの欠落、学習経路の不一致は、警告だけで続行しない。
- transformer_optionsを検査する場合は、実際のkwargsを組み立てる `anima_forward.apply_model_with_condition` を確認箇所にする。未使用の設定を「実行中のoverride」と誤認しない。

通常のAnima経路以外の任意のmonkey patchを完全に検出する機能までは実装しない。既知の標準経路の成立と、優先overrideの検査をテストで保証する。

### 4.4 復元

- 正常終了、body内例外、KeyboardInterrupt相当の中断、進入途中の失敗で復元する。
- 変更済み対象を逆順で復元し、一箇所の失敗が残りの復元を止めないようにする。
- functionは元オブジェクトと同一、methodは元の値へ戻す。元々なかった任意属性は削除して存在状態を戻す。
- 入れ子のcontextでは、内側の終了時に外側の設定へ戻る。
- configには触れず、変更前後で同じオブジェクト・内容を保つ。
- 復元が失敗した場合は成功としてreturnしない。既に主例外がある場合はその原因・tracebackを保持し、復元失敗もログへ残す。
- Python 3.10で実行できない例外APIを必須にしない。

### 4.5 同時実行

`ModelPatcher.clone()` はモデル実体を共有し得るため、「cloneしたから並列推論から完全に独立している」とは扱わない。

このノードからの学習ジョブは、`training.py` のプロセス内ロックで同時実行を拒否する。ロックはモデル変更前に非ブロッキングで取得し、全cleanupと復元を試みた後にfinallyで解放する。既に別の学習があれば明示的なbusyエラーとする。これは他のカスタムノードや外部の並列推論まで制御する機能ではない。

MOSSにあるin_trainingやcompilerフラグの変更を一括で移植しない。今回の切り替えに必要と実証された場合だけ追加し、その元値・存在状態も復元対象とする。

## 5. 学習セッションとcheckpointの仕様

### 5.1 有効期間

`training.py::train_lora_from_records` に実装を集約する。AdamWとQPOLAで別々の互換処理を作らない。

新しいAttention contextは、少なくともinitial evalの前からfinal evalの終了まで有効にする。`mp.pre_run()` 等の準備処理が選択を上書きしていないことも確認する。次の全経路で同じSDPA選択が有効であることを保証する。

- initial eval（有効な場合）
- target trajectoryの生成
- teacher各条件の予測
- studentのenhance/erase branch
- backwardとcheckpoint再計算
- final eval（有効な場合）

text encoderや学習前のテキストadapterのno-grad事前計算を、学習対象として追加しない。

LoRA state dictの取り出し、レポート確定、保存処理の順序は、復元失敗が成功保存に進まない構造にする。既存のmp.cleanupと元Linearへの復元を維持し、それらの一部が例外でも残りの復元を試みる。

### 5.2 RoPEと凍結層演算

Attentionの切り替えは、既存のRoPE互換処理の代わりにはならない。

- `autograd_safe_comfy_kitchen_rope`／`differentiable_rope_context` を維持する。
- 学習forwardとcheckpoint再計算で、同じRoPE実装を使う。
- 既存の `anima_forward.safe_frozen_model_ops(diffusion_model)` も、学習forwardからbackward完了まで有効にする。
- 現行のforward単位のsafe_frozen_model_opsは残してよい。外側と内側の入れ子で、内側終了後も外側の安全な実装が残ることをテストする。
- 凍結層の演算式、量子化、配置方式を新しく書き換えない。既存contextの有効期間を整合させる。

現行のcheckpoint再計算はblock.forwardへ直接戻り、apply_model_with_conditionには再入しない。このため、forward呼び出しだけのcontextでは必要な設定が再計算まで維持されない場合がある。[S7][S8]

### 5.3 LoRAのenabledと正負倍率の再現

`_checkpoint_forward_wrapper` の各呼び出しについて、再計算中のLoRALinear.enabledとmultiplierを元のforward時と一致させる。

- 最初のforward時点で、そのblock配下のLoRA状態を保存する。
- 再計算時だけ保存した状態を適用し、再計算終了・例外時に直前の状態へ戻す。
- 同じモデルでenhanceとeraseのグラフが共存しても、各グラフが自分の倍率を再現する。
- checkpoint OFF、no-gradのteacher、通常の推論では余分な状態変更を行わない。
- lossの式、branchの順序・平均方法、通常のlora_multiplier contextの意味は変えない。
- 再計算の早期終了でも復元が行われるようにする。

これは「CKが正負倍率の問題を起こした」という断定ではない。既存実装がforward後に倍率を復元する一方で、backward時の再計算は後から実行されるため、今回の学習互換性の受入条件として状態の一致を保証する。[S7]

非ゼロのlora_upを持つ小型モデルで、正負両branchについてcheckpoint ON/OFFの出力・loss・全LoRA勾配を比較する。既存コードがテストを満たさなければ、このwrapperまたは再計算context内で最小の修正を行う。

## 6. 勾配検査の仕様

### 6.1 対象集合

新規の `anima_slider_node/gradient_validation.py` に検査をまとめる。train_lora_from_recordsで既に作っているall_lora_modulesとoptimizer_param_groupsを再利用する。

提案インターフェース:

~~~python
@dataclass(frozen=True)
class LoraParameterRef:
    name: str
    module_name: str
    kind: str
    group: str
    parameter: torch.nn.Parameter

def collect_lora_gradient_targets(
    lora_modules,
    optimizer_param_groups,
) -> list[LoraParameterRef]:
    ...

def validate_lora_gradients(
    targets: list[LoraParameterRef],
    *,
    step: int,
    optimizer_type: str,
    collect_details: bool = False,
) -> dict[str, object]:
    ...

def summarize_lora_up_weights(lora_modules) -> dict[str, object]:
    ...
~~~

- kindはlora_downまたはlora_up。
- nameはモジュール名とweight名を含む識別可能な名前。
- 対象は実際に注入されたLoRALinearのup/down weight。意図した対象でrequires_gradが落ちていればsetup異常とする。
- optimizerのparameter集合と、期待するLoRA weight集合がidentityで一致することをsetup時に確認する。重複・欠落・無関係なparameterの混入は停止する。
- presetで注入されなかったモジュールは対象外。
- lr=0でもtrainableなら勾配検査に含める。ただし更新量を必須にしない。

### 6.2 判定と頻度

**各stepのloss.backward()直後、optimizer.step()前に、全期待対象を検査する。**

各stepのforward前に、既存の `optimizer.zero_grad(set_to_none=True)` を維持する。検査するのは、そのstepのbackwardで生成された勾配だけである。前stepの勾配を残すことで、新しく生じた切断が隠れる実装にしない。

| 判定 | 動作 |
|---|---|
| grad is None | 停止。名前、step、groupを表示する |
| NaN/Infを含むgrad | 停止 |
| 有限の非ゼロgrad | 通過 |
| 有限の全ゼロgrad | 通過。欠損とは別に集計する |
| loss.requires_gradはtrueだが一部gradがNone | 停止 |
| デバッグ無効 | 同じ必須検査を実行する |

初回はupがゼロ初期化されるため、downの勾配がゼロでも正常である。「全parameterが非ゼロ」「全weightが初回から更新」の条件を追加しない。[S9]

検査失敗時は該当stepのoptimizerを実行しない。学習関数を例外で終了させ、nodes.pyの成功保存経路へ進まない。壊れたLoRAを成功成果物として返さない。

### 6.3 集計単位

以下を明確に分ける。

| 単位 | 今回の40ブロック・attn_mlpの例 |
|---|---:|
| LoRAモジュール数 | 400 |
| 学習対象weight tensor数（up+down） | 800 |
| lora_up行列数 | 400 |

これらの値はコードへ固定しない。attn_onlyやinclude/exclude、他のブロック数では実際の注入対象から計算する。

groupはSelf/Crossのq_proj、k_proj、v_proj、output_proj、およびMLPのlayer1、layer2で分類する。他の対象が許可される場合はotherとして名前を保持する。

### 6.4 実行負荷と更新確認

- 毎stepで巨大な勾配をCPUへ転送しない。
- 各parameterごとにCUDA同期を繰り返す実装を避け、有限性の結果はdevice単位でまとめて確認する。
- 任意のデバッグsnapshotやフックと、必須の有限性確認を分離する。
- 詳細なゼロ勾配集計は初回と最終stepを基本とする。
- 最初のoptimizer.step後と最終step後に、upのゼロ／非ゼロ行列数をgroup別に記録する。全weightのコピーを毎step保持しない。
- 全ゼロupを見つけただけで一律に失敗させない。勾配がつながっていても、lr=0やゼロloss等では更新されない場合がある。
- 今回の非退化条件でQ/K/Vのupが更新されることは、別途の小型テストと実機smokeで必須確認とする。

## 7. ログ、レポート、保存metadata

### 7.1 JSONレポート

既存のキーを維持し、以下の三つを追加する。

**attention_training**

| キー | 型・内容 |
|---|---|
| schema_version | 整数1 |
| policy | 文字列force_pytorch_sdpa |
| backend | 文字列pytorch_sdpa。SDPA内部のFlash/math等まで断定しない |
| core_expected_sites | 2×実ブロック数 |
| core_covered_sites | 確認済みの中核Attention箇所数 |
| patched_modules | 重複を除いて設定したComfyAttention数 |
| changed_modules | 元の設定から実質的な変更があった数 |
| original_method_counts | 元のmethod別件数。未指定はdefault |
| scope | training_session |
| restored | 復元を確認できた成功レポートではtrue |

**lora_gradient_validation**

| キー | 型・内容 |
|---|---|
| schema_version | 整数1 |
| policy | all_selected_lora_each_step |
| expected_modules | 実際の対象LoRAモジュール数 |
| expected_weight_tensors | 期待するup/down weight数 |
| steps_checked | 検査を通過したstep数 |
| first_step / last_step | 初回／最終stepの検査summary |
| up_weights_after_first_step / up_weights_final | group別のupのゼロ／非ゼロ行列数 |

検査summaryにはstep、expected、present、missing、nonfinite、zero_grad_tensors、group別件数を含める。通常stepで省略する詳細値はnullとし、0を「未計測」の意味で使わない。異常時には具体名を最大20件程度表示し、総数は別に保持する。

**runtime**

| キー | 型・内容 |
|---|---|
| python_version | 実行中のPythonのバージョン文字列 |
| pytorch_version | 実行中のPyTorchのバージョン文字列 |
| comfy_kitchen_version | comfy-kitchenのバージョン文字列、取得不能ならnull |
| comfyui_version | 取得できたComfyUIのバージョン文字列、取得不能ならnull |
| comfyui_sha | 取得できたComfyUIのcommit SHA、取得不能ならnull |
| node_sha | 取得できたこのノードのcommit SHA、取得不能ならnull |

実際の実行環境から取得し、推測して埋めない。既存の情報取得関数があれば再利用する。パッケージ版番号とGit SHAは混同しない。

### 7.2 safetensors metadata

`nodes.py::_save_lora_and_report` の明示的なmetadata組み立てにも、次を追加する。JSONレポートへ追加しただけではmetadataへ自動転記されない。[S10]

| キー | 値 |
|---|---|
| training_attention_backend | pytorch_sdpa |
| training_attention_compat_version | 1 |
| gradient_validation | all_selected_lora_each_step |

safetensorsのmetadata値は文字列とする。既存のformat、trainer_type、optimizer_type、anima_variant、anima_block_count、lora_block_layout、target_model_signature等を維持する。テンソルのキー、shape、rank/alphaの保存規約は変えない。

### 7.3 通常ログとエラー

通常ログには、学習開始時の強制backend・対象数、初回勾配検査の集計、終了時の復元結果を出す。毎stepに全モジュール名を出力しない。

エラーは、少なくとも次の区分を識別できるようにする。RuntimeErrorのメッセージ先頭に識別子を付ける実装でよく、新しい例外階層は必須ではない。

- ANIMA_TRAINING_BUSY
- ANIMA_TRAINING_ATTENTION_UNSUPPORTED
- ANIMA_TRAINING_ATTENTION_OVERRIDE_UNSUPPORTED
- ANIMA_TRAINING_ATTENTION_RESTORE_FAILED
- ANIMA_LORA_GRADIENT_TARGET_MISMATCH
- ANIMA_LORA_GRADIENT_MISSING
- ANIMA_LORA_GRADIENT_NONFINITE

「PyTorchでComfyUIを再起動してください」だけで済ませず、今回の自動切り替えがどの条件で成立しなかったかを示す。

## 8. 変更対象ファイル

| ファイル | 責務 |
|---|---|
| anima_slider_node/autograd_compat.py | training_attention_context、対象探索、状態保存・復元、summary |
| anima_slider_node/gradient_validation.py（新規） | 期待LoRA集合の照合、勾配検査、upの集計 |
| anima_slider_node/training.py | 共通経路へのcontext統合、ジョブ排他、checkpoint状態整合、optimizer前検査、レポート |
| anima_slider_node/anima_forward.py | 実際のkwargsにある優先overrideの検査。既存のsafe_frozen_model_opsは再利用 |
| nodes.py | safetensors metadata追加。既存ノードスキーマは維持 |
| tests/test_autograd_compat.py | Attention contextのlifecycle・異常系 |
| tests/autograd_fixtures.py | Attentionを含む小型fixture、detachする偽backend |
| tests/test_gradient_validation.py（新規） | 対象集合と勾配検査 |
| tests/test_training_autograd_integration.py | QKV勾配、checkpoint、正負倍率の数値比較 |
| tests/test_training_util.py | 学習範囲、例外、排他、レポート |
| tests/test_training_debug.py | debug設定に依存しない必須検査と数値非干渉 |
| tests/test_qpola_node_schema.py | 共通経路と保存metadataの回帰検査 |
| tests/test_attention_comfy_integration.py（新規） | 実ComfyUIのdispatchを使う任意環境テスト |
| README.md | CK起動時の学習動作、速度・VRAMの意味、既存LoRAの再学習 |
| docs/validation/anima-ck-attention-validation.md（新規） | 今回の検証結果を環境・commit・証拠付きで記録 |

optimizer_factory、プロンプト、ワークフロー、LoRA形式を変更する必要が生じた場合は、まず本対応との必然性を説明する。単なる整理のために変更を広げない。

## 9. 自動テストと合格条件

### 9.1 必須の回帰テスト

| ID | 内容 | 合格条件 |
|---|---|---|
| T01 | Contextの正常動作 | 全中核箇所でPyTorchが選択され、退出後functionのidentity・method・configが復元される |
| T02 | Contextの異常系 | body例外、部分進入失敗、中断、入れ子、復元一箇所失敗を検証。他の対象の復元も試みる |
| T03 | 対象/APIの検出 | 28/40、既にPyTorch、default、モデル内CK、対象欠落、未知APIを区別する |
| T04 | 今回の症状の再現 | detachする偽Attentionで、loss.requires_grad=trueのままQ/K/Vのgrad=Noneが生じ、ガードが停止する |
| T05 | 正常な勾配 | 修正経路でSelf/Cross QKV・output・MLPの期待gradが全て存在し有限。非退化fixtureのQKV upに更新が入る |
| T06 | ゼロと欠損の区別 | 初回downのゼロ、有限ゼロgrad、lr=0を許可。None、NaN、Infは停止 |
| T07 | 対象集合 | preset・exclude・reg_dims・lr=0で実際の対象に一致。optimizerとの欠落・重複・混入を検出 |
| T08 | 更新前の停止 | 検査失敗時はoptimizer.stepと成功保存を呼ばない。前step成功後に次stepで一部が切断された場合も検出する |
| T09 | 学習範囲とoverride | initial eval、trajectory、teacher、student、backward、final evalがcontext内。skip eval時も正常。実際のkwargsにある優先overrideを検出して計算前に停止する |
| T10 | checkpoint parity | ON/OFFで出力・loss・全LoRA勾配が一致。非ゼロupと正負両branchを含む |
| T11 | safe frozen ops | checkpoint再計算中も元forwardと同じ演算を使用し、入れ子退出後とジョブ終了後に適切に復元 |
| T12 | ジョブcleanup | initial eval、backward、optimizer、final eval、cleanupで失敗しても復元を試み、ロックを解放 |
| T13 | debug非干渉 | debug=0/1でガードは有効。出力・loss・更新後重みが一致し、任意snapshotはdebug=0で動かない |
| T14 | 共通ノード・保存 | AdamW/QPOLAの共通経路を維持。JSON・文字列metadata・既存保存形式を確認 |
| T15 | 実ComfyUI dispatch | 実際のwrap_attn/ComfyAttention/container経路で、context中にCK側を呼ばずSDPAへ進み、退出後は元経路へ戻る |

CPU FP32の数値比較は、既存テストに合わせて基本をrtol=1e-5、atol=1e-6とする。テストfixtureはdropoutを無効にして再現可能なseedを使う。GPU BF16に同じ許容誤差を機械的に要求せず、使用dtypeと比較条件を検証記録に残す。

T04は「backward自体が未登録custom opで例外になる」試験だけでは満たさない。一部だけ切断され、残りの層からlossの勾配が残る現象を再現する。

T10は「upが全ゼロの最初のstep」「+1だけ」「どれか一つの重みが更新された」だけでは満たさない。全期待対象を比較する。

### 9.2 既存テストを更新するときの注意

現行 `test_train_lora_report_records_supported_anima_profile` は、LoRAに接続しない独立leafのlossを返すmockを使う。このテストは、新しいガードでは失敗して正しい。fixture側を対象LoRAへ接続したlossに変更する。本番ガードを無効化する設定を追加して通さない。

同テストのmake_fake_patcher／RichDiffusion／RichAttentionには、現状ComfyAttentionがない。各ブロックのSelf/CrossへstubのComfyAttentionを追加し、実際の構造検査を通るfixtureにする。Attention検出をmockで無効化して通さない。新しい実構造対応fixtureの出力投影名は、実Predict2に合わせてoutput_projを使う。

現行TinyBlockはLoRAとRoPEのテストであり、Attentionを含まない。既存テストのPASSをCK Attention回避の証拠にしない。Attentionを持つfixtureを追加する。[S11]

T15は実ComfyUIが必要な環境テストとして分離する。ComfyUIのimport前にbackend選択を決める。初期化済みプロセスでCLI値だけを変えて切り替えたことにしない。必要に応じて独立プロセスを使う。依存がなければ明示的にskipし、理由を記録する。

T15で未実行を確認する対象はCKの量子化・INT8 Attention本体である。CK名を持つ外側の共通wrapperへ入った後、preferred_attentionでSDPAへ進むことは正常である。wrapperの名前や入口の呼び出し回数だけで失敗とせず、prequantize_int8_attention／int8_attention_from_prequantized等のbackend本体にspyを置いて判定する。

### 9.3 実行コマンド

dotsはリポジトリの既存テスト起動方法を確認したうえで実行する。pytestを使える既存環境での対象例:

~~~bash
python -m pytest tests/test_autograd_compat.py tests/test_gradient_validation.py tests/test_training_autograd_integration.py tests/test_training_util.py tests/test_training_debug.py tests/test_qpola_node_schema.py -q
python -m pytest tests -q
python -m pytest tests/test_attention_comfy_integration.py -q
~~~

既存テストが環境依存で失敗またはskipする場合は、件数・理由・今回の変更との関係を記録する。GPUがない環境でQPOLAのCPU実行へ勝手に置き換えない。

## 10. Paperspace実機検証

### 10.1 起動条件

本修正の実機試験では、CK起動を維持する。今回の比較基準コマンド:

~~~bash
cd /notebooks

export COMFYUI_REF=82994d9cb928d3d88cbf1c0e02d87a715aca6398
export ANIMA_SLIDER_DEBUG=1
export ANIMA_SLIDER_DEBUG_SYNC=0

python /notebooks/paperspace_launch.py \
  --comfyui-dir /tmp/ComfyUI \
  --tmp-root /tmp/paperspace-comfyui-launcher \
  --listen 0.0.0.0 \
  --use-ck-attention \
  --port 6006
~~~

起動ログにUsing Comfy Kitchen attentionが出ても、学習ノード内のSDPA切り替えは別に行われる。学習ログとレポートでその適用を確認する。起動ログだけで実行中の学習backendを断定しない。

### 10.2 最小smoke

1. 修正前の既存LoRAを継続使用せず、同じベースから新規LoRAを作る。
2. まず40ブロック、AdamW、checkpoint有効、3 stepで確認する。rank/alpha、preset等は元の比較条件を記録して維持する。
3. メモリのため解像度を下げる場合は512×512を候補とし、元の解像度で確認したとは記録しない。
4. 毎stepの期待gradの存在・有限性、Q/K/V upの更新、復元を確認する。
5. 同じプロセスで続けて通常生成し、元のAttention経路へ戻っていることを確認する。
6. debug無効でも同じ短時間学習が成功することを確認する。
7. QPOLAは対応するCUDA環境で別の短時間smokeを行う。利用できなければ未実施と記録する。

full-sizeのcheckpoint OFFをA4000 16GBで必須にしない。checkpoint OFFとの厳密な数値比較は小型モデルで実施する。

### 10.3 PyTorch起動との対照試験

余力がある場合、同一コミット・seed・条件の別プロセスを `--use-pytorch-cross-attention` で起動し、修正後のCK起動＋学習内部SDPAと比較する。

比較対象は、学習経路、gradの欠損／有限性、損失、更新量、所要時間、peak VRAM。Attentionの設定以外をまとめて変更しない。GPU上の数値差はdtypeと実行条件を明記して評価する。

### 10.4 本学習と画像評価

技術的なsmoke合格後に本学習へ進む。再生成ではprompt、seed、sampler、scheduler、steps、CFG、解像度を固定し、LoRA強度0、0.25、0.5、1.0を比較する。

- 今回の格子状・融解状の全面的崩れが再現するかを確認する。
- CK生成とSDPA生成の比較を行う場合は、学習側の比較と区別して記録する。
- この修正だけで、任意の学習設定の品質や強度1.0での無破綻を保証しない。
- 勾配が正常でも画像が崩れる場合は、学習率・teacher・学習量などの別要因として結果を残す。画像が出ただけで技術的検査を省略しない。
- 既存LoRAの欠けた学習結果は、この修正を読み込むだけでは補われない。品質評価には再学習したLoRAを使う。

## 11. dots向け実装計画

以下は実装順序である。各タスクで、失敗を検出するテストを先に用意し、修正後に対象テストを実行する。

### Task 1: Attention contextと復元

**Files:** autograd_compat.py、test_autograd_compat.py、autograd_fixtures.py。

**Consumes:** 調査対象ComfyAttention APIとmodel_profileのブロック数。
**Produces:** 第4節のtraining_attention_contextとattention_training summary。

- [ ] 最新HEADと基準SHAの差分、既存AGENTS.md、テスト起動方法を確認する。
- [ ] T01〜T03のテストを追加し、未実装状態で検出できることを確認する。
- [ ] 対象探索、切り替え、入れ子、部分進入失敗の復元を実装する。
- [ ] 対象テストを実行し、既存RoPEテストが維持されることを確認する。

### Task 2: 学習範囲とcheckpointの整合

**Files:** training.py、anima_forward.py、test_training_util.py、test_training_autograd_integration.py。

**Consumes:** Task 1のcontext。
**Produces:** セッション全体のSDPA固定、再計算状態の整合、ジョブcleanup。

- [ ] T09〜T12と同時実行拒否のテストを追加する。
- [ ] initial/final evalを含む範囲へcontextを組み込み、safe frozen opsの寿命をbackwardまで延ばす。
- [ ] 非ゼロup・正負branchのcheckpoint parityを確認し、必要なreplay状態保持を実装する。
- [ ] 優先overrideの検出を実際のkwargs経路へ追加し、T09のoverride異常系を確認する。
- [ ] 正常終了・各段階の例外でAttention、forward、LoRA、ロックの復元を確認する。

### Task 3: 全LoRA勾配の検査

**Files:** gradient_validation.py、training.py、test_gradient_validation.py、test_training_util.py、test_training_debug.py。

**Consumes:** all_lora_modules、optimizer_param_groups、各stepのbackward結果。
**Produces:** 第6節の検査API、optimizer前の強制検査、group別summary。

- [ ] T04〜T08、T13の失敗例と正常なゼロ勾配のテストを作る。
- [ ] 名前付き期待集合の構築・optimizerとの照合・有限性検査を実装する。
- [ ] debugと独立して全stepへ組み込み、失敗時にoptimizerと保存へ進まないことを確認する。
- [ ] 独立leaf lossの既存mockを正しく接続したfixtureへ更新する。
- [ ] 初回・最終のup集計を加え、毎stepの大規模コピーやparameterごとの同期を避ける。

### Task 4: レポート・metadata・ドキュメント

**Files:** training.py、nodes.py、test_qpola_node_schema.py、README.md、新規検証文書。

**Consumes:** Task 1〜3のsummaryと復元結果。
**Produces:** 第7節のJSON・metadata、および利用者が追跡できる検証記録。

- [ ] T14を追加し、既存スキーマ・保存キーと新metadataを確認する。
- [ ] レポートに復元完了後の結果とruntime情報を記録する。
- [ ] READMEへ自動切り替え、再学習の必要性、学習時の速度・VRAMの扱いを追記する。
- [ ] 検証文書にPASS／FAIL／SKIP／NOT_RUNを実測に従って記録する。

### Task 5: 実dispatchと実機確認

**Files:** test_attention_comfy_integration.py、検証文書。

**Consumes:** Task 1〜4の完成コード。
**Produces:** 実ComfyUI経路の証拠、可能な環境でのPaperspace smoke結果。

- [ ] T15を実装し、CK側に入れば失敗するspy等で迂回を確認する。
- [ ] 対象テストと既存の回帰テストを実行する。
- [ ] 利用できるGPU環境で第10節の短時間試験を実施する。
- [ ] 実機を実行できない場合は、その未実施項目と利用者が実行できる手順を残す。
- [ ] 差分レビューを行い、仕様外の変更が混入していないことを確認する。

## 12. 完了条件と引き継ぎ内容

### 12.1 ソフトウェア側の完了条件

- CK起動環境でも、学習の必要経路がSDPAへ固定される。
- 対象LoRAの部分的な勾配欠損・非有限勾配を通常モードで検出する。
- checkpointのON/OFFと正負倍率で、小型モデルの出力・勾配が一致する。
- 正常終了・例外・中断・部分進入失敗で元の設定を復元する。
- AdamW/QPOLAの共通経路と既存ワークフローを維持する。
- レポートとmetadataから、この互換処理が適用された学習か確認できる。
- 実行可能な必須自動テストに合格し、環境依存の未実施を明示する。

### 12.2 実機・品質の確認状態

ソフトウェアのテスト完了、実モデルでの短時間学習成功、本学習後の画質評価は別々の状態として報告する。GPU未実施のまま「利用者環境で修正完了」「画像の崩れ解消」と記載しない。

### 12.3 dotsの最終報告

- 変更したcommitまたはレビュー可能な差分。
- 変更ファイルと、本書の要件との対応。
- 実行したコマンド、PASS/FAIL/SKIP件数、未実施理由。
- attention_trainingとlora_gradient_validationの実測例。
- 学習前後のAttention復元を確認した方法。
- 検証環境、モデルvariant、preset、rank/alpha、optimizer、steps、checkpoint設定。
- 実機が未実施なら、次に必要な最小コマンドと確認項目。
- 本学習の品質について確認済みの範囲と残る問題。

## 13. 根拠ソース

本書の要件は提案仕様であり、下記は現行実装と原因調査の根拠である。コードへのリンクは調査時のコミットに固定している。

| ID | ソース |
|---|---|
| S1 | [MOSSの学習用Attention context](https://github.com/Shiba-2-shiba/Comfy-moss-slider-node/blob/f4ff23da33b199de0e01c29362056d7853322e2c/moss_slider_node/model_adapter.py#L56-L78) |
| S2 | [MOSSの学習全体への適用](https://github.com/Shiba-2-shiba/Comfy-moss-slider-node/blob/f4ff23da33b199de0e01c29362056d7853322e2c/moss_slider_node/job.py#L83-L98)、[勾配欠損検査](https://github.com/Shiba-2-shiba/Comfy-moss-slider-node/blob/f4ff23da33b199de0e01c29362056d7853322e2c/moss_slider_node/training.py#L249-L272) |
| S3 | [Animaが使うPredict2のAttention](https://github.com/Comfy-Org/ComfyUI/blob/82994d9cb928d3d88cbf1c0e02d87a715aca6398/comfy/ldm/cosmos/predict2.py#L41-L222) |
| S4 | [ComfyUIのAttention選択順序とcontainer処理](https://github.com/Comfy-Org/ComfyUI/blob/82994d9cb928d3d88cbf1c0e02d87a715aca6398/comfy/ldm/modules/attention.py#L215-L253) |
| S5 | [CK 0.2.42の入力detach](https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/backends/cuda/__init__.py#L607-L622)、[量子化と出力の経路](https://github.com/Comfy-Org/comfy-kitchen/blob/6022b48b7e39fdd31f0124de268a8267af46d4e0/comfy_kitchen/sage_attention.py#L320-L540) |
| S6 | [Animaの既存RoPE互換処理](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/anima_slider_node/autograd_compat.py) |
| S7 | [Animaの学習・checkpoint・レポート処理](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/anima_slider_node/training.py) |
| S8 | [Animaのforwardとsafe frozen ops](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/anima_slider_node/anima_forward.py) |
| S9 | [LoRA初期化・forward・対象と保存](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/anima_slider_node/lora_network.py) |
| S10 | [共通ノード経路とmetadata保存](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/nodes.py) |
| S11 | [現行の小型autogradテスト](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/tests/test_training_autograd_integration.py)、[学習処理のテスト](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/tests/test_training_util.py) |
| S12 | [ModelPatcherとclone](https://github.com/Comfy-Org/ComfyUI/blob/82994d9cb928d3d88cbf1c0e02d87a715aca6398/comfy/model_patcher.py)、[既存の検証記録](https://github.com/Shiba-2-shiba/Comfyui-anima-slider-node/blob/fe3dc33bb0f19878106bc43e96b32066019ebfa3/docs/validation/anima-autograd-validation.md) |
