# VRAMDISK: Create VRAM disk on Windows

[English](README.en.md) | 日本語

VRAMDISKは、GPUのVRAMを独自のファイルシステム経由でWindowsにマウントできるアプリです。

<img width="928" height="472" alt="image" src="https://github.com/user-attachments/assets/42a44f7e-3a8c-4ab4-a85b-dad7a1769782" />

VRAM上にはオブジェクトストレージのような構造でデータを保存しているため、GPUの高い並列計算性能を活用してGPU上でそのままファイルを圧縮したり、ハッシュ値を求めたり、エンコードしたりすることができます。

マウント中は次のGPUツールが使えます（GUIのツールパネル、または `$VRAMDISK` 内部APIから）。

| ツール | 内容 |
|---|---|
| ハッシュ計算 | MD5 / SHA-1 / SHA-256 / FNV-1a 64 をGPU/CPU自動振り分けで計算 |
| 圧縮・展開 | tar.zst / tar.lz4 / tar.gz / zip をGPU上で作成・展開（要 nvCOMP） |
| エンコード | Base64 / hex（16進テキスト）のエンコード・デコードをGPU上で実行 |
| 全文検索 | ドライブ上の全ファイルをGPUで横断検索（VRAM帯域で走査するのでPCIeを通りません） |

※VRAM上のデータはアンマウント/プロセス終了で消えます。GUIからアンマウントまたは終了するときは、ドライブの内容をZIPとしてPCに保存するか選べます。

## 導入方法

前提条件: Windows (10 || 11) && NVIDIA GPU: > Maxwell (sm_50, CUDA 12.8)

### Step1. WinFspをインストール

まず初めに、[こちら](https://github.com/winfsp/winfsp/releases/download/v2.1/winfsp-2.1.25156.msi)からWinFspのインストーラーを入手して導入してください。

### Step2. 本体をダウンロード

[Releases](../../releases) から `vramdisk.zip` を入手して展開してください。

### Step3. VRAMディスクをマウント

`vramdisk.exe` を起動し、GPUデバイス / マウント先（ドライブレター || フォルダ）/ サイズを選んで「マウント」を押します。

<img width="405" height="446" alt="image" src="https://github.com/user-attachments/assets/67bdbd04-631a-4fae-8ac1-0a5cadbcf293" />

無事にマウントできました！

### （オマケ）Step4. 圧縮機能を有効化（任意）

nvCOMPのランタイムDLLを導入すると、GPU上でファイルを圧縮できるようになります（マウント画面の「データを圧縮」が押せるようになるのと、マウント後にファイル圧縮ツールが使えるようになります）。

nvCOMPは以下から入手できます。

[nvCOMP 5.3.0 Windows x64](https://developer.nvidia.com/nvcomp-5-3-0-download-archive?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_local)

## （実験的機能）GPU ページファイル

GUI の「GPU ページファイル」タブでは、VRAM 上に WinSpd のディスクを作って M: に初期化し、そこへ Windows のページファイルを追加できます。使うには次の準備が要ります。

- [WinSpd](https://github.com/winfsp/winspd/releases) を導入する
- [LTRData](https://ltr-data.se/opencode.html) の `swapadd.exe` または `swapadd64.exe` を、`vramdisk.exe` と同じフォルダ、`C:\ProgramData`、PATH のどれかに置く
- `vramdisk.exe` を管理者として起動する

WinSpd を通した Windows のページングの安全性は検証されていないため、C: のページファイルは必ず残してください。追加したページファイルと M: のディスクは、Windows をシャットダウンまたは再起動するまで残ります。詳しくは [WinSpd / VRAM pagefile audit](docs/WINSPD_PAGING_AUDIT.md) を参照してください。

## 導入時のエラーについて

### 「VCRUNTIME140.dll が見つからないため、コードの実行を続行できません」と表示された場合

以下から、Microsoft Visual C++ 再頒布可能パッケージ（VC++ ランタイム）を導入してください。

https://aka.ms/vc14/vc_redist.x64.exe

### 「Could not find the WebView2 Runtime」と表示された場合

以下から、WebView2ランタイムを導入してください。Evergreen Standalone Installerで大丈夫です。

https://developer.microsoft.com/en-us/microsoft-edge/webview2?form=MA13LH#download

## ビルド方法

Visual Studio Dev Shell環境が必要です。以下のコマンドでビルドできます。

```powershell
npm install            # 初回のみ（@tauri-apps/cliを取得）
.\build-gui.ps1        # リリースビルド → src-tauri\target\release\vramdisk.exe
.\build-gui.ps1 dev    # 開発起動（devtools付き）
```

細かい開発仕様は [DEV.md](DEV.md)をLLMに投げてください。

## ライセンス

このプログラムは The MIT License の下で公開されています。

© 2026 ActiveTK.
https://github.com/ActiveTK/VRAMDISK/blob/main/LICENSE
