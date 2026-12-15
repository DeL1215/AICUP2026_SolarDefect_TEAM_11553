# Hotspot 訓練原始碼快照

最終提交的三個 Hotspot 分類器分別訓練於不同程式版本。這裡保存當時的逐位元原始碼（`train.py` 與共用的 `peer_input.py`），對應各 Run `train_manifest.json` 的 `sources_sha256`（以 CRLF 換行計算時一致；`peer_v2` 以 LF 計算）。

| 目錄 | 模型（全量 Run） | 原開發 repo commit | 原檔路徑 |
|---|---|---|---|
| `peer_v2_b81dc54/` | 灰階成員 1 `ir_hotspot_peer_final_20261129_010305_local` | `b81dc54` | `training/train_ir_hotspot_peer.py` |
| `synth_ddd24cc/` | 灰階成員 2 `ir_hotspot_peer_synth_final_20261129_201337_local` | `ddd24cc` | `training/hotspot_peer/train.py` |
| `bright_halo_736eb85/` | 彩色專家 `ir_hotspot_peer_bright_halo_final_20261203_deep_rim_local` | `736eb85` | `training/hotspot_peer/train.py`、`bright_halo.py` |

彩色專家的配方也可直接以現行 `python -m training.hotspot_peer.train`（留出）與 `--final-from <留出 Run>`（全量）重訓，現行程式在收斂時已驗證固定種子抽樣逐像素一致。快照是當時檔案的原樣紀錄：`ROOT` 依原檔位置計算，並從 `inference/detectors/peer_input.py` 匯入。要執行時，把 `train.py` 放回上表原檔路徑、`peer_input.py` 覆蓋到 `inference/detectors/`（彩色專家另放 `bright_halo.py` 到 `training/hotspot_peer/`），並把 `SHORT_EDGE_REVIEW`、`V3_CORRECTIONS` 改成 `training/hotspot_peer/labels/` 下的同名檔（內容與當時相同）。抽樣亂數含時間戳記，重訓權重不會逐位元相同。
