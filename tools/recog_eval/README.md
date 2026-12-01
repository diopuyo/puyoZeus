# 配信設定の認識評価

規約は [RULES.md](RULES.md)。製品の `src/` と配布既定値は変更しない。126648e2 のジョブ台にある設定解決を基に、基点 ee46f95f の配信引数を毎回実コードから解決する。

## 起動

リポジトリを作業ディレクトリにし、製品と同じ Python・依存・モデルを用意する。`--app-root` はモデルと config がある配布の app。コードは起動したリポジトリから、モデルは app から読む。成果物は新規の出力先に置く。

```powershell
python -m tools.recog_eval run --clip video_39_01 --config release --cpus 4 --app-root D:/PuyoLive/app --output D:/jobs/eval/run01
python -m tools.recog_eval run --set quick --config release --cpus 4 --app-root D:/PuyoLive/app --output D:/jobs/eval/quick01
python -m tools.recog_eval run --set full --config flags.json --cpus 4 --app-root D:/PuyoLive/app --output D:/jobs/eval/full01
```

既定の素材は `D:/puyo_analyzer/eval_clips`、キャッシュは `D:/puyo_analyzer/recog_eval_cache`。`--clips-root` と `--cache` で指定可。`--start 30 --seconds 3` は切り抜き先頭から30秒〜33秒、`--resolve-only` は設定・入力SHAの確認だけ。index未完成の場合は今日の5窓に限定する。書込みを伴う出力先の再利用は拒否する。

配布のOpenCVから動画復号DLLが省かれている場合は、ジョブ内に通常の `opencv-python` を置き `--decoder-site D:/jobs/eval/video_site` を付ける。復号だけ別プロセスでそのsiteを読み、認識用OpenCVは配布のままに保つ。復号用ファイルのSHAもキーに含める。認識器初期化のCPU設定の後に、指定した論理CPU数へ再制限する。

`flags.json` の例（明示値だけを配布既定に重ねる）:

```json
{"environment":{"PUYO_OCR_AUTO_ALIGN":"1"},"kwargs":{"enable_score_roi_alignment":false}}
```

`user_config` も指定可。`kwargs` は `recognition_config` の変換後に適用し、存在しない引数は署名検査で拒否する。環境の既存PUYO旗は引き継がず配布既定に戻す。画面エラー・再接続の診断出力先2項目だけは実行先の親/runtime_diagnosticsへ向け、配布物への書込みを避ける。この2パスも設定・キーに保存する。

## 保存とキャッシュ

実行ごとの `runs.json` に実データの場所を記す。同じキーなら保存物のSHAと全件数を確かめ、初期状態から先頭3コマを再計算する。認識出力・EX入力パケット・読む処理の戻り値を照合する。途中状態を空で再開した比較はしない。先頭標本なので区間全体の再検証を保証するものではない。

キーには切り抜きSHA、開始・終了・fps、製品と道具のPython全ファイルSHA、Git commit、全実効引数・PUYO旗、モデル/config全ファイルSHA、Python・依存版・OS・CPU数を含む。道具や製品を編集した場合は別キー。完了印と各ファイルのSHAがそろうまで再利用しない。失敗時の `.partial-*` は調査用に残し、既存保存物は削除しない。

`observations.jsonl.gz` はコマごとの認識結果、EXに渡す `notice.b3` 全体、式・段数・active_chain、実認識時間、復号画素SHA、実際に呼ばれた盤面/CNN・HSV・数字/式・NEXT読取りの戻り値を保存する。呼ばれなかった読取りは空欄・空配列。保存用の追加OCRは実行しない。

時刻・コマ番号は切り抜き基準。原動画時刻は `clip.json` の `source_time_at_clip_zero` を加えて換算する。30fps/60fps入力を固定30Hzで認識し、1080pへ拡大縮小する。ネットワーク、deviceの遅延・フレーム落ち・音声・EXの最終評価器自体はこの測りの対象外。

## 比較と目視

```powershell
python -m tools.recog_eval compare D:/cache/KEY_OFF D:/cache/KEY_ON --output D:/jobs/eval/compare01
python -m tools.recog_eval review D:/cache/KEY_OFF --count 8 --output D:/jobs/eval/review01
```

比較は `comparison.json` とCSV。有効式、得点低下、CHAIN離脱、式が見える途中完了の疑い、式の段数超過、連鎖数別の件数、発火前盤面の再現、EX入力パケットの差、1コマの時間を記録する。発火前盤面にUNKNOWNがある場合は再現を不明にする。CHAIN離脱そのものを誤りとしない。式の段数超過は一方向の疑い検出で、最終段の全一致の検証ではない。

画像は番号ごとに両側の盤面・NEXT・得点/式ROIを並べ、ルールの印を付ける。規則で選んだコマと等間隔の標本を併用する。`transcription.csv` の正解欄は空、statusは不明。ROIは製品の標準位置で、ずれそのものを目視できる。保存時と同じ復号画素SHAを確認する。

時間の `recognition_ms` は `live_bridge.recognize` の壁時計時間。EX入力構築と、内部の記録用ラッパーの処理を含む。JSON圧縮・保存全体の秒数は `complete.json`。厳密な製品単体の性能測定とは分けて扱う。

## 軽い組

5本×30秒。今日の必須窓を固定して用い、検収した候補PNGの時刻の前後15秒を切る。端では範囲をずらす。具体的な秒数・SHA・候補の理由は各実行の `selected.json` に固定保存する。

- video_39_01: cancellation_candidate の前後、連鎖途中の離脱の確認候補。
- video_oiu_znpv2drJb48_01: chain_start の前後、位置ずれ疑い「強い」。
- video_c134_01: 検収済み large_chain_10plus の前後、左側11連鎖。
- video_c121_01: cancellation_candidate の前後、式と得点読みの確認候補。
- video_oiu_4YqJFTdFhrE_01: winner_screen_candidate の前後、試合の終わりと大連鎖の表示。

評価セットは正解ラベル未付与。候補の窓に確定した誤認識が存在すると保証しない。大連鎖は検収済みPNGを窓の中央に含む。軽い組だけで合格を決めず、採否はfullと固定正解で判断する。

## 読む処理と決める処理

```powershell
python -m tools.recog_eval replay-logic D:/cache/KEY --output D:/jobs/eval/logic01
```

現段階で画像なしに再実行する範囲は `VideoChainTracker.update`。実際の入力盤面・時刻・呼出直前状態を保存し、現在のコードで判断を再実行して元の戻り値と照合する。外から変更される残おじゃまや全消し持越しも事前状態に含む。独立呼出の再生であり、変更後の判断を次の呼出やEXへ伝播する通し再生ではない。`logic_result.json` は範囲と不一致件数を明示する。

全面分離をしていない場所:

- `recognition_pipeline.py:update` の境界検出、背景指紋、ROI較正、読取りの間引きが前の判断に依存する。読む関数の戻り値だけを入れ替えると内部状態の更新が抜ける。
- `board_state_machine.py:update` はdetectorと画像を使い、`_apply_transition`・回復用履歴と一体。今回の軽い再生では再実行しない。
- `phase_j/live_b3.py:capture` は共有OCR、予告アイコン、v49f/EXの観測器に画像と状態を渡す。入力パケットの保存・差分には対応するが、パケット全体の画像なし再構築には未対応。
- `VisionRecorder` は実読取りの戻り値を記録するだけ。CNN内部の全テンソルや別経路で直接呼ばれた検出器までは記録しない。

## PC2のWindows / WSL

このジョブではPC2を使用しない。後日、同じGit差分・配布appのモデル/config・eval_clipsをローカルにそろえ、メタデータのSHAを保持する。素材は `--clips-root` 以下の相対名から解決するので、index内のPC1絶対パスを使わない。

```powershell
python -m tools.recog_eval.parallel --machine pc2 --clips-root D:/puyo_analyzer/eval_clips --app-root D:/PuyoLive/app --cache D:/puyo_analyzer/recog_eval_cache --output D:/jobs/eval/parallel01 --set quick --workers 2 --cpus 4
```

各ワーカーは4論理CPUずつ別の範囲を使う。2ワーカーなら8論理CPU以上が必要。資源不足は待機し、各区間ログと `parallel.json` に終了コードを残す。Windowsの通常Python環境では上記を使う。配布の埋込みPythonは `_pth` が作業ディレクトリを読まないため、ジョブ内の起動用Pythonで `sys.path.insert(0, リポジトリ)` の後に `runpy.run_module('tools.recog_eval', run_name='__main__')` を呼ぶ。

PC1で別ジョブのPythonがあればこの道具は終了し、既存ロックを残さない。別ジョブが「全Pythonの終了」を待つ方式と相互待ちしないためである。PowerShellなどPython以外から他ジョブの終了を確認して、新しい出力先で起動し直す。PC2並列の子プロセスは埋込みPythonにもリポジトリのパスを明示して起動する。

WSLからWindows版Pythonを呼べば、WindowsのネイティブDLLを含む同じ配布環境を利用できる。引数はWindowsパスを渡す。Linux版Pythonで直接動かす場合は依存と同等のLinuxネイティブ資産が必要。ツールのロック/CPU/空きメモリはLinuxにも対応するが、製品のLinux資産の同等性はこのジョブでは未検証。OSが違えばキャッシュキーも異なる。Linuxの `--clips-root /mnt/d/... --cache /mnt/d/...` を指定できる。

単体試験: `python -m unittest tools.recog_eval.test_harness`。製品の学習・本番設定・既存配布物には書き込まない。
