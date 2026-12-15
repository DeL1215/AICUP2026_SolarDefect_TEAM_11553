# AI CUP 2026 太陽能板瑕疵檢測與根因分析｜TEAM_11553

EO 原彩影像用於面板與裂紋偵測，IR 轉灰用於面板與熱斑偵測。先定位整板，再裁切辨識異常，將多邊形映回原圖。完整流程可接 DINOv2 案例檢索及 VLM 生成原因。

## 重現最終提交（Private 0.8622892，2026-12-03 09:22:12）

**環境**　Windows 11、Python 3.11.17、NVIDIA GPU（驗證機 RTX 4060 Ti 16 GB，CUDA 13.2 驅動）。

```bat
conda env create -f environment.yml
conda activate aicup-solarpanel
copy .env.example .env
```

`.env.example` 已是最終提交的設定。只有原因生成要填 `OPENROUTER_API_KEY`；DINOv2 首次使用時由 `torch.hub` 下載固定版本（`facebookresearch/dinov2@85a2460`）。

**資料**　官方資料放在 `aicup_data/`：`9_16_train_set/train/{EO,IR}`、`9_30_test_set/test/{EO,IR}`、`SolarDefectDataset_supplement/train_groups.csv`。

**權重**　權重與最終提交檔放在本 repo 的 GitHub Release `v1.0-final`。執行下列腳本會下載到下表路徑並逐一核對 SHA-256（加 `--include-holdout` 另取三個留出版權重）。部署設定 `outputs/training/ir_hotspot_peer_ensemble_20261203_bright_halo_deep_rim_local/` 與 RAG 知識庫 `inference/vlm/knowledge_bases/` 已在 repo 內。推論前會再次比對 SHA-256，不符即停止。

```bat
python scripts/download_assets.py
```

| 模型 | 權重路徑 | SHA-256 前 12 碼 |
|---|---|---|
| EO Panel | `outputs/training/eo_panel_20261116_035130_local/weights/best.pt` | `c6dcc6b06f22` |
| IR Panel | `outputs/training/ir_panel_20261121_110507_local/weights/best.pt` | `731f5a7e4907` |
| EO Crack | `outputs/training/eo_crack_20261013_01/weights/best.pt` | `74d03b2b1fd7` |
| Hotspot 灰階成員 1（peer v2） | `outputs/training/ir_hotspot_peer_final_20261129_010305_local/weights/best.pt` | `573fb7bfe850` |
| Hotspot 灰階成員 2（合成熱點） | `outputs/training/ir_hotspot_peer_synth_final_20261129_201337_local/weights/best.pt` | `f5cf10c927a1` |
| Hotspot 彩色專家（亮環合成） | `outputs/training/ir_hotspot_peer_bright_halo_final_20261203_deep_rim_local/weights/best.pt` | `d9f757261474` |

**推論**

```bat
python run_pipeline.py --stage all --modality both --debug-every 0 --output-dir outputs/predictions/reproduce
```

`--stage detect` 只做偵測、不呼叫付費 API。輸出的 `submission.json` 即上傳檔；最終提交原檔 SHA-256 為 `1c2c6bac651052f74b69db0ac2bf6d8d156750e1308941291244f515ad6533fb`。

**變異範圍**　偵測與 Hotspot 分類為確定性推論，同一環境重跑時 Panel、Crack、Hotspot 輪廓逐項相同。原因文字由 VLM（temperature 0.1）生成，逐字可能不同；最終提交中 1,646 則原因沿用 12/01 版相同影像、類別與輪廓的結果，僅 289 個新增 Hotspot 新呼叫 VLM。重新訓練時抽樣亂數含時間戳記，權重不會逐位元相同。

**訓練程式版本**　EO Panel、IR Panel、EO Crack 與 Hotspot 彩色專家可用現行 `training/` 重訓（命令見[指令](docs/指令.txt)）。三個 Hotspot 分類器當時的逐位元訓練原始碼保存在 [`training/hotspot_peer/legacy/`](training/hotspot_peer/legacy/README.md)，與各 Run `train_manifest.json` 的 `sources_sha256` 一致。EO Panel 是由已刪除的父模型 `eo_panel_20261013_01`（SHA-256 `13a7b8f6…`）續訓，重訓需改由 COCO 預訓練的 `yolo26l-seg.pt` 起訓，結果會不同。

分階段推論、續跑與訓練命令見[指令](docs/指令.txt)。

## 文件

| 文件 | 內容 |
|---|---|
| [推論流程](docs/推論流程.md) | 正式四模型、權重 SHA、門檻、推論及輸出 |
| [訓練與資料方案](docs/訓練與資料方案.md) | 四模型的資料來源、切分、前處理、增強、超參數、選模與重現證據 |
| [實作歷程與報告依據](docs/實作歷程與報告依據.md) | 報告索引、重要決策與限制 |
| [提交紀錄](docs/提交紀錄.md) | 官方分數、排名、上傳綁定及費用 |
| [Hotspot 實驗紀錄](docs/experiments/Hotspot實驗紀錄.md) | Hotspot 歷史試驗、判讀研究與逐輪證據 |
| [Panel 與 Crack 訓練紀錄](docs/experiments/Panel與Crack訓練紀錄.md) | 兩種 Panel 與 EO Crack 的歷史配方、指標及推論變更 |
| [提交範本](docs/sample_submission.json) | 格式參考 |

本 repo 只收錄重現最終提交所需的程式、設定與訓練紀錄（各 Run 的 `args.yaml`、`train_manifest.json`、`results.csv`、門檻檔）。官方資料不隨 repo 散布；`docs/experiments/` 為開發期間的實驗紀錄，其中提到的部分中間產物已不在本 repo。
