# 第三者の部品とライセンス表記

puyoZeus Live のコードは MIT License（2026 diopuyo）です。同梱する第三者の部品・由来コードは、それぞれのライセンスと著作権表示に従います。この一覧は原文に代わるものではありません。

## 0.7.3 ZIP の同梱部品と原文の場所

パスは展開先の `PuyoLive/` からの相対パスです。`LICENSES/` には、ライセンスの原文、著作権表示、入手先などの案内を含めて 183 ファイルがあります。

### Python と Python パッケージ

- Python 3.12.3 embeddable の原文と内包部品の表記は `python/LICENSE.txt` にあります。
- NumPy 2.4.4 の原文 17 ファイルは、`python/Lib/site-packages/numpy-2.4.4.dist-info/licenses/` と同じ階層で `LICENSES/numpy-2.4.4/` にあります。集約先の直下には別に `COPYING`、`LICENSE`、`LICENSE.md` があり、合わせて 20 ファイルです。OpenBLAS、LAPACK などの表記も原文を参照してください。
- ONNX Runtime 1.30.0 の `LICENSE` と `ThirdPartyNotices.txt` は `LICENSES/onnxruntime/` と `python/Lib/site-packages/onnxruntime/` の両方にあります。
- OpenCV の原文と第三者の表記は `LICENSES/opencv_python_headless-4.13.0.92/` の `LICENSE.txt` と `LICENSE-3RD-PARTY.txt` にあります。
- SciPy の同梱部品は `LICENSES/scipy-1.17.1/LICENSE.txt`、PyTorch の同梱部品は `LICENSES/torch-2.5.1+cpu/` の `LICENSE` と `NOTICE` を参照してください。
- flatbuffers 25.12.19 の Apache 2.0 原文は `LICENSES/flatbuffers-25.12.19/UPSTREAM-v25.9.23-LICENSE.txt`、入手先は `LICENSES/SOURCES.json` にあります。
- setuptools の原文は `LICENSES/setuptools-84.0.0/LICENSE`、その内包部品の原文は `python/Lib/site-packages/setuptools/_vendor/` 以下にあります。

次のフォルダにも Python パッケージの原文があります。いずれも `LICENSES/` の下です。

- `attrs-26.1.0/`、`filelock-4.0.7/`、`fsspec-2026.9.0/`、`jinja2-3.1.6/`、`joblib-1.5.3/`、`jsonschema-4.26.0/`、`jsonschema_specifications-2025.9.1/`、`markupsafe-3.0.3/`
- `mpmath-1.3.0/`、`networkx-3.7/`、`packaging-26.3/`、`pandas-3.0.2/`、`pillow-12.2.0/`、`protobuf-7.36.2/`、`python_dateutil-2.9.0.post0/`、`referencing-0.37.0/`
- `rpds_py-2026.6.3/`、`scikit_learn-1.8.0/`、`six-1.17.0/`、`sympy-1.13.1/`、`threadpoolctl-3.7.0/`、`typing_extensions-4.16.0/`、`tzdata-2026.4/`

### カメラ・通知領域・設定ウインドウ

- カメラ一覧と OBS 連携に使う部品の原文は `LICENSES/cv2_enumerate_cameras-1.4.0/` と `LICENSES/websocket_client-1.8.0/` にあります。
- pystray 0.19.5 の原文は `LICENSES/pystray-0.19.5/` の `COPYING` と `COPYING.LGPL`、ソースの入手先と差し替え方法は `LICENSES/PYSTRAY_SOURCE.md` にあります。
- 設定ウインドウに使う部品の原文は `LICENSES/` の `pywebview-6.1/`、`bottle-0.13.4/`、`pythonnet-3.2.1/`、`clr_loader-0.3.1/`、`cffi-2.1.1/`（libffi の表記を含む）、`pycparser-3.12/`、`proxy_tools-0.1.0/` にあります。
- WebView2 SDK 1.0.2957.106 の原文と第三者通知は `LICENSES/Microsoft.Web.WebView2-1.0.2957.106/` の `LICENSE.txt` と `NOTICE.txt` にあります。

### ネイティブ部品・フォント・画像

- `puyo_core` の由来コードの原文 4 ファイルは `LICENSES/puyo_core/` にあります。ama は `ama-MIT.txt`、puyoai は `puyoai-MIT.txt`、rapidhash は `rapidhash-BSD.txt`、LLVM は `LLVM.txt` を参照してください。
- Rust 依存部品の原文は `LICENSES/rust/` にあります。51 パッケージのフォルダ内に 102 ファイルあり、`Cargo.lock` と原文の取得元を記録した `sources.json` を含めて 104 ファイルです。
- Microsoft Visual C++ ランタイムの DLL は展開先直下、`python/`、各 Python パッケージの付属フォルダにあります。適用される条件は Microsoft の再頒布条件です。
- Dela Gothic One と Noto Sans JP は `app/src/phase_j/fonts/` にあります。SIL Open Font License 1.1 の原文は同じフォルダの `DelaGothicOne-Regular-OFL.txt` と `NotoSansJP-OFL.txt` です。
- ゼウスくんとロゴの画像はルートの `LICENSE` に従います。認識に使うゲーム素材の権利は各権利者に帰属します。

## 旧版の調査記録（2026 年 11 月）

2026 年 11 月の試験版と 0.6.1 の記録です。0.7.3 の記述は同版の ZIP のファイル一覧に基づきます。

2026-11-02 に、11月1日の OBS 試験版の Python 環境と `LICENSES/` を、10月22日の棚卸しと照合しました。0.6.1 の配布形式は ZIP で、第三者部品は 0.6.0 と同じでした。調査には、常駐版に加わる部品と、試験版で原文を確認できなかった部品の記録も含まれます。パスは特記のない限り展開先からの相対パスです。試験版の起動ファイルは利用手順の根拠にしていません。

### Python と Python パッケージ

Python 3.12.3 embeddable: Python Software Foundation License（PSF-2.0）。原文は `python/LICENSE.txt`。Pythonが内包する部品の記載もこのファイルを参照してください。

2026 年 11 月の調査では、試験版の `python/Lib/site-packages/` で下記 31 件のパッケージ情報を確認しました。dist-info 内に原文があった 28 件は、試験版の `LICENSES/` にも原文がありました。NumPy の原文の一部は集約先に揃っておらず、ONNX Runtime の原文はパッケージ本体にありました。

- attrs 26.1.0: MIT。原文: `LICENSES/attrs-26.1.0/LICENSE`。
- filelock 4.0.7: MIT。原文: `LICENSES/filelock-4.0.7/LICENSE`。
- flatbuffers 25.12.19: Apache 2.0。原文: `LICENSES/flatbuffers-25.12.19/UPSTREAM-v25.9.23-LICENSE.txt`（後述）。
- fsspec 2026.9.0: BSD-3-Clause。原文: `LICENSES/fsspec-2026.9.0/LICENSE`。
- Jinja2 3.1.6: BSD-3-Clause。原文: `LICENSES/jinja2-3.1.6/LICENSE.txt`。
- joblib 1.5.3: BSD-3-Clause。原文: `LICENSES/joblib-1.5.3/LICENSE.txt`。
- jsonschema 4.26.0: MIT。原文: `LICENSES/jsonschema-4.26.0/COPYING`。
- jsonschema-specifications 2025.9.1: MIT。原文: `LICENSES/jsonschema_specifications-2025.9.1/COPYING`。
- MarkupSafe 3.0.3: BSD-3-Clause。原文: `LICENSES/markupsafe-3.0.3/LICENSE.txt`。
- mpmath 1.3.0: BSD-3-Clause。原文: `LICENSES/mpmath-1.3.0/LICENSE`。
- networkx 3.7: BSD-3-Clause。原文: `LICENSES/networkx-3.7/LICENSE.txt`。
- numpy 2.4.4: BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0。原文: `python/Lib/site-packages/numpy-2.4.4.dist-info/licenses/` 以下（後述）。
- onnxruntime 1.30.0: MIT License。原文: `python/Lib/site-packages/onnxruntime/LICENSE` と `ThirdPartyNotices.txt`。
- opencv-python-headless 4.13.0.92: Apache 2.0。原文: `LICENSES/opencv_python_headless-4.13.0.92/LICENSE-3RD-PARTY.txt`、`LICENSES/opencv_python_headless-4.13.0.92/LICENSE.txt`。
- packaging 26.3: Apache-2.0 OR BSD-2-Clause。原文: `LICENSES/packaging-26.3/LICENSE`、`LICENSES/packaging-26.3/LICENSE.APACHE`、`LICENSES/packaging-26.3/LICENSE.BSD`。
- pandas 3.0.2: BSD-3-Clause。原文: `LICENSES/pandas-3.0.2/LICENSE`。
- pillow 12.2.0: MIT-CMU。原文: `LICENSES/pillow-12.2.0/LICENSE`。
- protobuf 7.36.2: 3-Clause BSD License。原文: `LICENSES/protobuf-7.36.2/LICENSE`。
- puyo_core 0.1.0: 自作コードはMIT、由来コード・依存crateは後述。由来コードの原文はリポジトリの `native/puyo_core/licenses/` にあります。2026 年 11 月に調べた試験版にはこれらの原文がありませんでした。0.7.3 の ZIP では `LICENSES/puyo_core/` に収録されています。
- python-dateutil 2.9.0.post0: Apache-2.0 / BSD-3-Clause。原文: `LICENSES/python_dateutil-2.9.0.post0/LICENSE`。
- referencing 0.37.0: MIT。原文: `LICENSES/referencing-0.37.0/COPYING`。
- rpds-py 2026.6.3: MIT。原文: `LICENSES/rpds_py-2026.6.3/LICENSE`。
- scikit-learn 1.8.0: BSD-3-Clause。原文: `LICENSES/scikit_learn-1.8.0/COPYING`。
- scipy 1.17.1: BSD-3-Clause（内包部品は原文参照）。原文: `LICENSES/scipy-1.17.1/LICENSE.txt`。
- setuptools 84.0.0: MIT。原文: `LICENSES/setuptools-84.0.0/LICENSE`。
- six 1.17.0: MIT。原文: `LICENSES/six-1.17.0/LICENSE`。
- sympy 1.13.1: BSD-3-Clause。原文: `LICENSES/sympy-1.13.1/LICENSE`。
- threadpoolctl 3.7.0: BSD-3-Clause。原文: `LICENSES/threadpoolctl-3.7.0/LICENSE`。
- torch 2.5.1+cpu: BSD-3-Clause。原文: `LICENSES/torch-2.5.1+cpu/LICENSE`、`LICENSES/torch-2.5.1+cpu/NOTICE`。
- typing_extensions 4.16.0: PSF-2.0。原文: `LICENSES/typing_extensions-4.16.0/LICENSE`。
- tzdata 2026.4: Apache-2.0。原文: `LICENSES/tzdata-2026.4/LICENSE`、`LICENSES/tzdata-2026.4/LICENSE_APACHE`。

### 内包する部品・ネイティブコード

- 2026 年 11 月の調査では、試験版の `python/Lib/site-packages/numpy-2.4.4.dist-info/licenses/` 以下の NumPy の原文を 16 件と数えました。`LICENSES/numpy-2.4.4/` は同名ファイルをまとめる作りで、ハッシュが一致した原文は 16 件中 4 件でした。0.7.3 の ZIP の集約先には、NumPy 本体と内包部品の原文 17 ファイルが元と同じ相対パスで入っています。OpenBLAS、LAPACK、GCC ランタイムなどの条件は原文に記載されています。
- SciPy の内包部品は `LICENSES/scipy-1.17.1/LICENSE.txt`、PyTorch の内包部品は `LICENSES/torch-2.5.1+cpu/LICENSE` と `NOTICE` に記載されています。BSD、MIT、Apache などの条件は内包部品ごとに原文に記載されています。
- OpenCV の第三者表記は `LICENSES/opencv_python_headless-4.13.0.92/LICENSE-3RD-PARTY.txt` にあります。2026 年 11 月に調べた試験版で、ファイル名に `ffmpeg` を含むものは 0 件でした。0.7.3 の ZIP のファイル一覧でも 0 件でした。
- setuptoolsの内包部品は `python/Lib/site-packages/setuptools/_vendor/` 内の各原文も参照してください。これらは `LICENSES/setuptools-84.0.0/LICENSE` だけでは網羅されません。
- `puyo_core` は本プロジェクトの Rust 拡張です。参照・移植した citrus610/ama は MIT、puyoai は MIT、rapidhash は BSD-2-Clause、LLVM 由来部分は Apache-2.0 WITH LLVM-exception。リポジトリ内の原文は `native/puyo_core/licenses/ama-MIT.txt`、`puyoai-MIT.txt`、`rapidhash-BSD.txt`、`LLVM.txt` です。2026 年 11 月に調べた試験版の `LICENSES/` にはこれらの原文がありませんでした。0.7.3 の ZIP の `LICENSES/puyo_core/` には 4 ファイルがあります。
- 2026 年 11 月の試験版には `app/src/phase_j/puyo_live_exact.dll` がありました。当時の調査では、由来コードとビルドに含まれるランタイムの MIT・LLVM 等の原文が、最終ビルドに対応する形で収録されているかは未確認でした。0.7.3 の ZIP には同 DLL と `LICENSES/puyo_core/` の由来コードの原文があります。
- 2026 年 11 月の試験版には `app/models/ama_plain/ama_reference.exe` がありました。棚卸しでは puyoai/ama（MIT）、jsoncpp（MIT / Public Domain）、glog（BSD-3-Clause）、libstdc++・libgcc（GPL-3.0以降と GCC Runtime Library Exception）、mingw-w64 / winpthreads の表記が挙げられています。当時は試験版の `LICENSES/` で原文一式を確認できず、フォークの由来や権利者表記を含めて最終バイナリのビルド材料と照合するところまでは済んでいませんでした。0.7.3 の ZIP に ama_reference.exe はありません。
- Rust 依存 crate には MIT / Apache-2.0、unicode-ident の Unicode-3.0 等が含まれます。2026 年 11 月に調べた試験版に `LICENSES/rust/` はありませんでした。0.7.3 の ZIP の `LICENSES/rust/` には `Cargo.lock` と原文の取得元の記録を含めて 104 ファイルがあります。
- 2026 年 11 月の試験版には Microsoft Visual C++ ランタイム（`vcruntime140*.dll`、`msvcp140*.dll`、`concrt140.dll` 等）がありました。Microsoft の再頒布可能コードの条件が適用されます。当時は試験版の `LICENSES/` に条件文書が見当たらず、配布元と版に対応する条件や原文の収録状況は未確認でした。0.7.3 の ZIP には、上記の名前に該当する DLL が 8 ファイルあります。

### 常駐版で加わった部品

当時の `packaging/build_release.py` は、次の 3 件の wheel を加える構成でした。この 3 件は 2026 年 11 月に照合した試験版の 31 パッケージには含まれていませんでした。版とライセンス名は当時の棚卸しと組立処理の記録に基づきます。下記の原文の格納先は 0.7.3 の ZIP で確認したものです。six 1.17.0 は上の一覧に含まれています。

- cv2-enumerate-cameras 1.4.0: MIT。0.7.3 の ZIP では、追加 wheel の原文は `LICENSES/cv2_enumerate_cameras-1.4.0/` にあります。
- pystray 0.19.5: LGPL-3.0。0.7.3 の ZIP では、`COPYING.LGPL` と関連する原文・著作権表示は `LICENSES/pystray-0.19.5/` にあります。同じ版のソースの入手先と差し替え方法は `LICENSES/PYSTRAY_SOURCE.md` にあります。純 Python の独立したパッケージとして `python/Lib/site-packages/pystray/` に入っています。2026 年 11 月の調査では、利用者が差し替えられる構成で、差し替え時の完全性検査の扱いは未確認でした。
- websocket-client 1.8.0: Apache-2.0。0.7.3 の ZIP では、追加 wheel の原文は `LICENSES/websocket_client-1.8.0/` にあります。

Inno Setup はインストーラーの作成に関係する別の部品です。0.7.3 の配布形式は ZIP で、ファイル一覧に setup.exe はありません。2026 年 11 月の調査では、Inno Setup License の原文と同梱条件はインストーラーを作る場合の確認項目でした。

#### 専用の設定窓（2026-11-02、常駐版の設定窓）

`distribution_app_window` 用の部品は、以下の固定版 8 パッケージでした。typing_extensions は既存部品と共通です。2026-11-02 に wheel と原文を確認しました。当時の `build_release.py` は、wheel を展開して `LICENSES/` に原文を集め、不足する原文を `packaging/licenses/app_window/` から補う構成でした。0.7.3 の ZIP には、下記の格納先に原文があります。

- pywebview 6.1: BSD-3-Clause。`LICENSES/pywebview-6.1/LICENSE`。
- bottle 0.13.4: MIT。`LICENSES/bottle-0.13.4/LICENSE`。
- pythonnet 3.2.1: MIT。`LICENSES/pythonnet-3.2.1/LICENSE`。
- clr_loader 0.3.1: MIT。`LICENSES/clr_loader-0.3.1/LICENSE`。
- cffi 2.1.1: MIT-0。`LICENSES/cffi-2.1.1/LICENSE`。2026 年 11 月の記録では、Windows x64 向けの libffi 部分には別の MIT 系の原文があり、同版 sdist のソースヘッダー 6 件を `LICENSES/cffi-2.1.1/libffi-NOTICES.txt` にまとめていました。このファイルは 0.7.3 の ZIP にもあります。
- pycparser 3.12: BSD-3-Clause。`LICENSES/pycparser-3.12/LICENSE`。
- typing_extensions 4.16.0: PSF-2.0。`LICENSES/typing_extensions-4.16.0/LICENSE`（上記と共通）。
- proxy_tools 0.1.0: ソースにBSDと記載され、上流の `LICENSE.txt` は2条項BSDの原文です。パッケージ metadata の MIT 表記とは異なります。0.7.3 の ZIP にある原文は `LICENSES/proxy_tools-0.1.0/LICENSE.txt` です。2026 年 11 月の調査では公開されている wheel がなく、固定版の sdist から純 Python の wheel を作る構成でした。

2026 年 11 月に確認した pywebview の wheel には、Microsoft.Web.WebView2 SDK 1.0.2957.106 の Core/WinForms DLL と 3 アーキテクチャの WebView2Loader.dll が入っていました。5 ファイルとも同版の公式 NuGet パッケージ内のバイナリと SHA-256 が一致しました。0.7.3 の ZIP では、SDK の BSD-3-Clause 原文と第三者通知は `LICENSES/Microsoft.Web.WebView2-1.0.2957.106/LICENSE.txt` と `NOTICE.txt` にあります。取得元と SHA-256 は `packaging/licenses/app_window/README.md` に記録しています。

2026 年 11 月に確認した追加 wheel 群には、WebView2 Runtime 自体と .NET Framework は含まれていませんでした。当時の構成は、Windows に導入済みのものを使い、利用できない場合は通常のブラウザに戻るものでした。当時の調査では SDK のライセンスを確認しており、Runtime を別途再頒布する場合の条件は未確認でした。

### 画像・フォントなど

ゲーム認識用の切り抜きテンプレートはゲーム権利者の素材で、コードの MIT の対象ではありません。得点の数字・勝敗のロゴ・×の印・全消しのテロップを同梱する方針です。ゲーム全体の画面切り出し・検証用画像を公開リポジトリや配布物に入れる方針ではありません。本ソフトは非公式です。

独自のマスコット（ゼウスくん）とロゴの画像の著作者は diopuyo です。2026-11-02 の記録では、これらの画像にはコードと同じ MIT License（ルートの LICENSE）が適用されます。0.7.3 の ZIP には、次の 2 つの Web フォントと、各字体の SIL Open Font License 1.1 の原文が同じフォルダに入っています。

- Dela Gothic One: `app/src/phase_j/fonts/DelaGothicOne-Regular.woff2`、原文 `DelaGothicOne-Regular-OFL.txt`。
- Noto Sans JP: `app/src/phase_j/fonts/NotoSansJP.woff2`、原文 `NotoSansJP-OFL.txt`。

元ファイルと変換元の記録はソースの `src/phase_j/fonts/README.md` にあります。

### 0.6.1 ZIP の照合結果

0.6.1 の照合に使った ZIP では、ライセンス 183 ファイル中 183 ファイルが比較対象と一致しました。フォント 2 つと対応する OFL 原文 2 つも同梱されていました。

### 旧版の収録内容（11/2）

11/2 の記録では、C2 に既存の 3 シードのアンサンブル、EX に区切りの版（milestone 150）の 3 シードのアンサンブル（s1003/s1004/s1005）が使われていました。参照用の ama_reference.exe は収録せず、Rust の処理に使う共用 Python は収録しました。ネイティブ部品の SHA は d631e3d40cb493eeaf1ad58ce97f5e2d0db2a8823407d5f00617cd15744c136f です。ソース 7d19831b、Rust 1.97.1、同じ機能フラグを使い、ビルドパスの文字列だけを調整しました。旧版との照合では、指紋 9 項目が一致し、乱数で作った 200 盤面と見本 40 盤面の評価結果も一致しました。

11/2 の記録では、NumPy の原文は 17 ファイルでした。以前の 16 件という集計では、名前の先頭一致で数えたため dragon4_LICENSE.txt の 1 件が漏れていました。0.7.3 の ZIP には、このファイルを含む 17 ファイルが元と同じ相対パスで `LICENSES/numpy-2.4.4` に入っています。ONNX Runtime の原文 2 件は、パッケージ本体と `LICENSES/onnxruntime` の両方にあります。

0.7.3 の ZIP には、pystray の `COPYING` と `COPYING.LGPL`、同版ソースの入手先と差し替え方法を記録した `LICENSES/PYSTRAY_SOURCE.md` があります。常駐版に加わった wheel の原文と、設定窓のために補った原文も入っています。

11/2 の記録では、そのビルドの Cargo.lock にある registry 由来の 51 パッケージに対し、原文 102 ファイルを `LICENSES/rust` に集めました。Cargo.lock にはリンクされない部品も含まれうるため、この 51 部品は原文を集めた範囲を表します。0.7.3 の ZIP でも `LICENSES/rust` の 51 パッケージのフォルダに 102 ファイルがあり、`LICENSES/puyo_core` に由来コードの原文 4 ファイルがあります。

flatbuffers の同梱版は 25.12.19 です。11/2 の記録にある上流 v25.9.23 の LICENSE（Apache-2.0）を、0.7.3 の ZIP に収録しています。取得元と SHA は `LICENSES/SOURCES.json` にあります。2026 年 11 月の記録では、Microsoft VC ランタイムの DLL は Python と wheel に含まれる分を収録し、System32 から取り出した分は収録していませんでした。不足時に使う Microsoft 公式の X64 再頒布可能パッケージは、当時の起動前検査と README に案内されていました。

### 上流バイナリに含まれる公開ビルドパス（2026-11-03）

上流の配布物にもともと含まれる作者・CIのパスは、そのまま保持しています。該当バイナリを書き換えたり再ビルドしたりしていません。PythonのBarneyは説明文の例です。以下の件数はASCII文字列の出現数です。

- `python/Lib/site-packages/clr_loader/ffi/dlls/amd64/ClrLoader.dll` — 1件: `/home/benedikt`
- `python/Lib/site-packages/clr_loader/ffi/dlls/x86/ClrLoader.dll` — 1件: `/home/benedikt`
- `python/Lib/site-packages/rpds/rpds.cp312-win_amd64.pyd` — 35件: `C:\Users\runneradmin`
- `python/Lib/site-packages/scipy/_cyutility.cp312-win_amd64.pyd` — 1件: `C:/Users/RUNNER~1`
- `python/Lib/site-packages/scipy/cluster/_hierarchy.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/cluster/_optimal_leaf_ordering.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/cluster/_vq.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/fftpack/convolve.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/interpolate/_rgi_cython.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/io/matlab/_mio5_utils.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/io/matlab/_mio_utils.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/linalg/_decomp_interpolative.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/linalg/_decomp_lu_cython.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/linalg/_decomp_update.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/ndimage/_cytest.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/ndimage/_ni_label.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/optimize/_bglu_dense.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/optimize/_moduleTNC.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/optimize/_trlib/_trlib.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/signal/_peak_finding_utils.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/signal/_sosfilt.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/signal/_upfirdn_apply.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/_csparsetools.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_flow.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_matching.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_min_spanning_tree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_reordering.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_shortest_path.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_tools.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/sparse/csgraph/_traversal.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/spatial/_ckdtree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/spatial/_hausdorff.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/spatial/_qhull.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/spatial/_voronoi.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/spatial/transform/_rigid_transform_cy.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/spatial/transform/_rotation_cy.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/special/_ellip_harm_2.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/special/_specfun.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/special/_ufuncs.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/special/_ufuncs_cxx.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_ansari_swilk_statistics.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_biasedurn.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_qmc_cy.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_rcont/rcont.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_sobol.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_stats.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/scipy/stats/_unuran/unuran_wrapper.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/_cyutility.cp312-win_amd64.pyd` — 1件: `C:/Users/RUNNER~1`
- `python/Lib/site-packages/sklearn/cluster/_hdbscan/_linkage.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/cluster/_hdbscan/_reachability.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/cluster/_hdbscan/_tree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/ensemble/_gradient_boosting.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/feature_extraction/_hashing_fast.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/manifold/_barnes_hut_tsne.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/metrics/_dist_metrics.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/metrics/_pairwise_distances_reduction/_radius_neighbors.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/metrics/_pairwise_distances_reduction/_radius_neighbors_classmode.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/neighbors/_ball_tree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/neighbors/_kd_tree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/neighbors/_quad_tree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/tree/_criterion.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/tree/_partitioner.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/tree/_splitter.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/tree/_tree.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/tree/_utils.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/Lib/site-packages/sklearn/utils/_vector_sentinel.cp312-win_amd64.pyd` — 1件: `C:/Users/runneradmin`
- `python/python312.dll` — 2件: `C:/Users/Barney')`


#### 配布版の映像入力と FFmpeg

Windows 配布版は OBS 仮想カメラを DirectShow で読み取ります。
OpenCV の FFmpeg プラグイン DLL は、動画ファイル入力を配布版に持たせない方針と
ライセンス・容量の整理のため意図的に同梱していません。
DirectShow の入力にこの DLL は必要ありません。開発用の動画再生には別途 FFmpeg
プラグインを用意します。配布版で動画ファイルの読込・書出しを保証するものではありません。
