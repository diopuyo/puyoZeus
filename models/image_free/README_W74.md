# models/image_free/ui.joblib (W74、2026-11-24 user 了承)

画像を同梱しない方式の UI 判定器。配布の 0.6.6〜0.7.0 の ui.joblib (SHA256 04584a904d6015dc…、git 管理外で
作業場所 <home>/.gemini/antigravity/scratch/puyo_analyzer/models/image_free/ に置いてある物) から、
**death_0・death_1・pair_batan の 3 つだけ**を学び直した物に差し替えた。他の 14 個 (chain・match_end・ojama・
pair_yatta・panel・review_*・telop) は木・中身とも同一。

- 直した弱点: W74 (docs/KNOWN_WEAKNESSES.md)。ばたんきゅーの判定器の特徴が探索領域全体の濃淡で、学習に無いステージ
  (video_39 の遊園地) で一度も出なかった。
- 学び方: 先生 = 背景を除いた見本の照合 (0.5 以上を陽性、0.3 未満を陰性)。材料 = 学習動画 40 本 (シリーズごとに 1 本の
  真ん中 6 分、全部スタジアム) + 偽の窒息の切り抜き 15 本 + 板だけを切り抜いて変えた背景に貼った絵 (板 2,330 枚) と
  「やった!」の札を貼った陰性。本物のコマの陰性は 4 コマに 1 つ。ExtraTrees 64 本・class_weight balanced。
  台本は <work>/claude_jobs/w74_batan/ (train_w74.py・composite_w74.py ほか、型と札の画像はゲーム画面由来なので
  リポジトリに入れない)。元の名前 ui_w74_nk4_sw1.joblib。
- 確かめ: 評価 31 本 (遊園地を学習に入れていない) で試合ごとの確定 1P 遊園地 0/8 → 8/8・2P 0/2 → 2/2・組 0/10 → 10/10、
  スタジアムは全部のまま、誤り 0。認識の本体を通した 26 本 + 配信 5 本 (PC2 ccspdwX) で 39 の死亡・組の確定が立ち、
  試合途中の誤った死亡 0、連鎖の記録は今と同じ。推論 1 回 2.3〜2.6ms (今と同じ)。
