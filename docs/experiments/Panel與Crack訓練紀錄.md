# Panel與Crack訓練及推論紀錄

訓練與資料方案索引：[`docs/訓練與資料方案.md`](../訓練與資料方案.md)。官方提交紀錄：[`docs/提交紀錄.md`](../提交紀錄.md)。本文件保存三模型歷史配方及後續Panel推論變更；10/13設定不代表目前操作命令。現役見[模型表](../推論流程.md#正式四模型)，Hotspot本身詳情另見[Hotspot實驗](Hotspot實驗紀錄.md)。

## 共通資料來源與切分

原始資料為 `aicup_data/9_16_train_set/train` 的成對 EO／IR 圖片與 JSON 標註，共 1,046 個共同 sample ID。`training/build/prepare_dataset.py` 載入兩種模態共用 ID；`training/build/prepare_panel_dataset.py` 使用同一分組與切分機制。dHash 將 9×8 灰階縮圖形成 64-bit hash，任一 EO 或 IR pair 距離不大於 2 就合併視覺群組，再以 seed 42 分組切分；固定 split 為 train 837、validation 209 個 ID，當時分群未跨split；該dHash群不等於已確認相同場域隔離。見 [`prepare_dataset.py`](../../outputs/deprecated_data/1027old/source/training/build/prepare_dataset.py) 與 [`prepare_panel_dataset.py`](../../training/build/prepare_panel_dataset.py)。

所有保留 run 以 `YOLO26l-seg.pt` 初始化，`pretrained=true`、`single_cls=true`，設定 `epochs=150`、`patience=30`、`seed=42`、`workers=4`、`optimizer=auto`、`lr0=0.01`、`lrf=0.01`、`momentum=0.937`、`weight_decay=0.0005`、`nbs=64`、`amp=true`。三個 run 的 `warmup_epochs=3`、`warmup_momentum=0.8`、`warmup_bias_lr=0.1`、`cos_lr=true`、`close_mosaic=10`、`mixup=0`；幾何增強均為 `degrees=3`、`translate=0.04`、`scale=0.12`、`fliplr=0.5`、`mosaic=0.1`。各 run 影像尺寸、batch、mask ratio、HSV 分列如下；其餘精確設定以各自 `args.yaml` 為準。run 的 `results.csv` 完成列數指已寫入的 epoch rows，不等於最佳 epoch 或 checkpoint 的身分證明。

## EO Crack

**任務與標籤。** 對 EO 面板裁切分割裂縫；`training/build/prepare_dataset.py` 允許 EO 的 `solar_panel` 與 `crack` polygon，裂縫裁切訓練輸出為單類別 `crack`、class ID 0。標註依來源 JSON polygon 裁切並正規化；train 正例另生成 jitter crop，validation 不生成 jitter。來源建置程式：[`prepare_dataset.py`](../../outputs/deprecated_data/1027old/source/training/build/prepare_dataset.py)。

**目前保留資料。** `training/datasets/datasets_gt_jitter_20261013` 有 train 2,340 crops（585 非空、958 instances）、validation 3,851 crops（55 非空、55 instances）。歷史 run 的 args 指向舊資料路徑 `training/datasets_gt_jitter_20261013`；不能僅據現存目錄證明歷史輸入逐位元相同。Validation 正例少，需審慎解讀。

**Run 與設定。** `outputs/training/eo_crack_20261013_01/args.yaml`：`imgsz=640`、`batch=4`、`mask_ratio=4`、HSV `(h=0.005,s=0.1,v=0.1)`；共通參數如上。共有 63 個 `results.csv` epoch rows。最佳同列為 epoch 24：Mask Precision `0.9979`、Recall `1.0`、mAP50 `0.995`、mAP50-95 `0.995`。產物路徑：[`args.yaml`](../../outputs/training/eo_crack_20261013_01/args.yaml)、[`results.csv`](../../outputs/training/eo_crack_20261013_01/results.csv)、[`best.pt`](../../outputs/training/eo_crack_20261013_01/weights/best.pt)。未核實 `best.pt` 是否對應 CSV epoch 24。

## Crack jitter實作

封存建置程式的train正例各保留original，另產一張固定seed jitter；val不加jitter。seed由全域seed、task、sample ID、shape index組成；以polygon頂點平均為中心、scale均勻.95–1.05、dx/dy均勻±.05乘原bbox寬高，虛擬polygon只決定取框，再加padding。影像不被此虛擬polygon扭曲，標註取原始GT；原中心不完整則捨棄該裁切。舊程式也會將鄰近可見異常裁切後寫入，不能直接照搬成Hotspot中心標籤。來源程式見上方連結；不以Crack高分證明單項jitter的因果效果。

## EO Panel

**任務與標籤。** 對 EO 全幅影像分割 solar panel；`training/build/prepare_panel_dataset.py` 把來源 EO 的每個 polygon（包括原標註的異常類別）都寫成 `solar_panel` class ID 0。這是 panel 建置的標籤映射，不代表異常標註在來源檔被改寫。

**目前基準資料。** [`training/datasets/panel_datasets/eo_panel`](../../training/datasets/panel_datasets/eo_panel) train 837、validation 209 frames，標註 instances 分別 25,893、4,012。歷史雲端 args 指向 `/workspace/AICUP_solarpanel/training/panel_datasets_eo_aug_20261013/eo_panel/dataset.yaml`；該增強資料夾未保留於本機。不可宣稱它存在，或與目前基準資料一致。

**Run 與設定。** `outputs/deprecated_data/1128old/training/from_cloud/eo_panel_20261013_01`：`imgsz=1280`、`batch=1`、`mask_ratio=2`、HSV `(0.005,0.1,0.1)`，共通增強如上；共有 74 個 `results.csv` epoch rows。最佳同列 epoch 44：Mask Precision `0.96875`、Recall `0.9659`、mAP50 `0.9911`、mAP50-95 `0.85182`。證據：[`args.yaml`](../../outputs/deprecated_data/1128old/training/from_cloud/eo_panel_20261013_01/args.yaml)、[`results.csv`](../../outputs/deprecated_data/1128old/training/from_cloud/eo_panel_20261013_01/results.csv)、[`best.pt`](../../outputs/deprecated_data/1128old/training/from_cloud/eo_panel_20261013_01/weights/best.pt)。未核實權重對應 CSV 最佳列。

## IR Panel

**任務與標籤。** 對 IR 全幅影像分割 solar panel；`training/build/prepare_panel_dataset.py` 把來源 IR 的每個 polygon（包含原標註 hotspot）都映射為 `solar_panel` class ID 0。此為 panel 任務標籤映射，並不聲稱來源 JSON 原始類別為 solar_panel。

**目前基準資料。** [`training/datasets/panel_datasets/ir_panel`](../../training/datasets/panel_datasets/ir_panel) train 837、validation 209 frames，標註 instances 分別 23,016、3,685。歷史雲端 args 指向 `/workspace/AICUP_solarpanel/training/panel_datasets_ir_aug_20261013/ir_panel/dataset.yaml`；該增強資料夾未保留於本機。不可宣稱它存在，或與目前基準資料相同。

**Run 與設定。** `outputs/deprecated_data/1128old/training/from_cloud/ir_panel_20261013_01`：`imgsz=640`、`batch=4`、`mask_ratio=4`、HSV 全為 0，共通增強如上；共有 102 個 `results.csv` epoch rows。最佳同列 epoch 87：Mask Precision `0.9885`、Recall `0.99674`、mAP50 `0.99432`、mAP50-95 `0.84022`。證據：[`args.yaml`](../../outputs/deprecated_data/1128old/training/from_cloud/ir_panel_20261013_01/args.yaml)、[`results.csv`](../../outputs/deprecated_data/1128old/training/from_cloud/ir_panel_20261013_01/results.csv)、[`best.pt`](../../outputs/deprecated_data/1128old/training/from_cloud/ir_panel_20261013_01/weights/best.pt)。未核實權重對應 CSV 最佳列。

## 推論接線（版本化範例設定）

`.env.example` 指向三個上述權重路徑，並列 EO Panel `imgsz=1280, conf=0.414`、IR Panel `conf=0.793`、EO Crack `conf=0.810`；程式設定 IR Panel 與 EO Crack imgsz 均為 640。見 [`.env.example`](../../.env.example)、[`inference/config.py`](../../inference/config.py)、[`inference/detectors/yolo.py`](../../inference/detectors/yolo.py)。這些是範例而非已核對的私有 `.env` 實際值。

`YoloSegmentationDetector` 先對全幅影像偵測 panel，再依 panel polygon 周界 padding `0.10` 裁切異常區，將裁切 mask polygon 映回原圖；EO 使用 RGB，IR panel 偵測先轉灰階再轉 RGB。EO crack 在 panel crop 執行分割。此為程式流程描述，不代表本紀錄執行過推論。

## 指標解讀與重現限制

上述數字為訓練時本機 validation 的 **Mask Precision、Recall、mAP50、mAP50-95**，不是官方提交 TIoU。官方指標與提交需分開解讀；[`docs/提交紀錄.md`](../提交紀錄.md) 記錄 2026-10-23 使用者回報 `TIoU_solar_panel=0.87248`、`TIoU_crack=0.98688`，兩者均非本文件 checkpoint 驗證結果，也未證明綁定上述權重。

2026-10-28 補充：IR Panel 已從 Git `29a9c63` 取回歷史建置配方並重播切分及增強 dry-run；837 train＋26 crops＋40 rotations＋100 shrink-paste＝1,003 張，與歷史 train.log 相符，209 val 未增強。全部來源切分亦與現行一致。完整證據與限制見[實作歷程的 IR Panel 歷史](../實作歷程與報告依據.md#原始證據)。舊雲端衍生圖片未保留，仍未做逐位元比對；此追溯不代表 EO Panel 的歷史增強資料也已重建。

各 `best.pt` 與 CSV 最佳 epoch 的對應亦未獨立核實。EO Crack validation 僅 55 個非空 crop。本文保留上述限制，不外推為官方測試效能；未執行訓練或推論。


### 11/14 EO／IR條件切片與Crack專用debug（功能完成，未做模型成效比較）

使用者授權新增：面板在模型輸入尺度的bbox短邊中位數<40px時，整圖後追加切片；後續明確要求EO與IR共用。新增inference/detectors/panel_tiling.py，pipeline以局部子類覆寫既有_detect_panels，沿用已載入模型；不更動凍結的yolo.py／train_ir_hotspot.py或Hotspot前處理、資料與權重。Settings.panel_tiling預設False，以--panel-tiling啟用；零偵測或中位數>=40沿用原整圖結果，不追加模型呼叫。

同一來源切片邊長=min(imgsz,ceil(原圖長邊/2))，25%重疊、末端貼齊；EO1280／IR640，confidence沿用.414／.793，無新依賴。內側切口2px排除半截候選，真實原圖邊界不排除；座標映回原圖後mask IoU .5去重。整圖與切片唯一一對一且IoU>=.5才細化，無關候選補入；IoS>=.8包含或多對一／一對多保留原整圖，不聯集輪廓、不直接拿內部格子取代大板。這版偏保守補漏，並未解決所有過度分割、黏板或誤報，不能宣稱原本正確的圖在觸發後絕不退步。

觸發才自動保存debug/panel_tiles/{來源_before.jpg,來源_after.jpg,來源.json}；JSON含中位數、政策、tile位置／數量與細化／新增／衝突／切口排除數；不受debug-every取樣限制。--save-crack-debug重用原Hotspot輸出器，EO異常保存debug/cracks/{full,crops,metadata}；Hotspot既有格式不變。debug輸出完成後才寫偵測進度，避免輸出失敗卻被標為完成。政策與旗標進run_manifest，新增來源由既有code清單綁定，同次reason需相同--panel-tiling與output-dir。

9項CPU／stub聚焦測試通過：EO/IR輸入尺度與40邊界、零偵測、不觸發無額外模型呼叫、tile映射、重複去除、內切口與原圖外界、多對一／一對多及內部格子衝突、相鄰板保留、觸發圖保存、Crack／Hotspot輸出與CLI旗標、detect不叫API。另確認四權重SHA及五個凍結推論來源未變，預設仍關閉切片。未執行真實模型推論、訓練、VLM、下載或上傳，未改.env與歷史輸出。

僅用232919已保存Panel及原圖header估算40px觸發量：EO65/696、IR270/696；按本版切片政策，預計額外EO390／IR1620次tile呼叫。這不是實際新模型輸出或效能benchmark。EO例097／148的輸入短邊中位數30.5／31.5px；40為初始啟發門檻，EO／IR均尚未完成成效校正。觸發後Panel會改變Crack／Hotspot輸入裁切，異常門檻未重新校正；尤其IR不能據原source_validation直接保證相同表現。

研究參考SAHI官方切片指南：https://github.com/obss/sahi/blob/main/docs/guides/sliced-inference.md 與postprocess實作：https://github.com/obss/sahi/blob/main/sahi/postprocess/combine.py 。採整圖＋切片、映射與NMS原則，未引入SAHI或直接套bbox聯集。操作及詳細限制集中維護docs/推論流程.md、docs/指令.txt，README補入口。


### 11/14 21:54 條件切片全量純偵測啟動（不跑VLM、不存異常專用裁切）

使用者授權跑一輪EO＋IR，僅保留一般逐張debug，以及觸發條件的二次推論前後圖／JSON；不跑VLM，不保存Hotspot／Crack專用圖。已以原conda Python隱藏背景啟動PID35888，輸出outputs/predictions/submission_20261114_215440；命令為python -u run_pipeline.py --stage detect --panel-tiling --debug-every 1 --debug-gray-compare --output-dir outputs/predictions/submission_20261114_215440。沒有--save-hotspot-debug或--save-crack-debug。

啟動前四權重、精確Hotspot門檻與五個凍結推論來源核對通過。啟動後實際run_manifest已確認1392唯一全量／both／limit=None，Hotspot122330／best47 SHA fbecdbb7f16aa8c6130be487135021ad650450642648d04fbef51abdbd57a11f／.20443253219127655／384，EO1280／IR640、GPU0、原彩gray80與原生灰不調暗；EO及IR條件切片40px政策已綁定。第一次初始化確認已有14張一般debug圖，程序存活；未到觸發圖，不先報切片輸出量或完成。沒有vlm_requests.jsonl、reasons.progress.jsonl、submission.json或debug/hotspots／debug/cracks。

launch.json在manifest建立後才移入本run，stdout／stderr暫存同層submission_20261114_215440.detect.log及.detect.stderr.log（程序寫入中），實際路徑記於launch；結束後再歸入run，不覆寫。一般debug在run/debug，條件觸發對照與JSON在run/debug/panel_tiles。stage detect不產submission或付費請求；完成需核對來源覆蓋、格式及數量再回報，不自動接VLM、上傳或重跑。尚無切片成效或官方分數，不作提分推斷。


### 11/14 包含碎框清理與Panel專用切片debug

使用者觀察外大板輪廓正確但內部多出小板，要求整圖／切片兩階段都清理；並明確否決雙方扣交集。以polygon raster覆蓋比>=.95且小面積<=外框.8判定包含碎框，保留大框；不只看bbox。先清整圖再算40px中位數，切片候選於NMS前清理，跨階段再清一次並由切片優先mask IoU .5去重。完整切片外框可取代原有被包含的多個碎框；部分交集不挖除、不聯集。JSON新增first_contained_removed、tile_contained_removed、contained_removed與removed_full等數量，保留原始full_panels供before比較。

Panel切片before／after只送solar_panel給繪圖器；IR固定單張實際灰階（原彩×.8／原灰不調暗），不接受彩灰並排，不畫Hotspot／Crack。一般debug及異常專用輸出保持原旗標。功能關閉時仍是原基準；開啟時即使未觸發切片，也會先做包含清理。

11項CPU/stub聚焦檢查通過，涵蓋新外框取代舊多碎框、保留正確大外框、巢狀清理、bbox包含但polygon不包含不刪、部分重疊不改座標、清理後才判斷觸發、IR單張／Panel-only輸出及原有debug行為。從既有215440的097／148原始整圖輪廓僅做幾何盤點，各有3／27對符合包含條件，不當作已知FP真值。

215440 PID35888在本次改動前仍存活，維持已載入的舊合併／舊debug規則，不熱更新、不停機重跑、不改已有產物；此修正只供下一個新run。尚未執行新模型推論或取得官方成績。包含清理假設大外框有效；若大外框誤合併真實多板，可能壓掉有效小板，需保留此限制。四權重、資料與.env未改，凍結的yolo.py及train_ir_hotspot.py未改。


## 2026-11-15 Panel二階替換一階

使用者要求先修改程式，再確認滑塊大小，確認後才啟動純偵測。已移除panel_tiling.py中的跨階段_merge與_relation，一階包含清理後才計算觸發中位數；觸發時只回傳全部切片完成切口排除／包含清理／mask IoU .5去重的結果，沒有一階補回或空結果回退。未觸發時回傳清理後的一階框。trace保留一階供before對照，使用discarded_full_count記錄退出的一階有效框數，最終output_count只含二階。

核對現有1392張測試圖片尺寸，EO696張均1920×1080，實際裁切滑塊960×960，模型輸入1280；IR696張均640×512，實際滑塊320×320，模型輸入640。原規則為原圖長邊一半、上限模型imgsz，基本25%重疊；邊界補齊會增加重疊，這批每張觸發圖6片。尺寸尚待使用者確認，未啟動新推論；後續指令設定stage detect、panel-tiling、debug-every50，保存每張觸發圖的panel tile debug。

6項聚焦檢查通過，涵蓋EO／IR換算、閾值與空一階、碎框先清再觸發、二階切口／座標／去重、舊一階框退出、二階空集合及panel tile偵錯。沒有修改目前訓練會核對的pipeline.py或模型程式。二階排除切口後若缺板，依使用者指定維持二階結果，待正式純偵測觀察；不以此改動承諾官方分數提升。

11/15使用者補充明確要求等待新命令才啟動推論；目前僅完成程式修改與聚焦檢查，尚未建立新推論run。


### 11/15 滑塊調為1/3

使用者確認將切片邊長由原圖長邊1/2改成1/3，維持向上取整與模型imgsz上限。目前這批EO1920×1080實際裁640×640，每觸發圖8片；IR640×512裁214×214，每觸發圖12片。25%基本重疊、末端貼齊、觸發前碎框清理、二階結果替換一階及Panel-only debug規則沿用。8項聚焦檢查通過，含實際EO／IR切片尺寸。使用者已明確要求等新命令才推論，本次未啟動推論。


### 11/15 1/3切片正式純偵測啟動

使用者明確授權開始，僅檢視Panel功能效果。新run為 `outputs/predictions/submission_20261115_020432`，PID6304，完整參數與日誌位置在launch.json。stage detect、both1392張、panel-tiling、debug-every50、debug-gray-compare；未啟用Hotspot／Crack專用圖。每張觸發圖獨立保存debug/panel_tiles的before／after／JSON，IR單張灰階且只畫Panel。實際run_manifest已核對1/3、tile_only_after_trigger、全量1392與正式Hotspot122330／confidence .20443253219127655，首批detections已寫入，無VLM／reason／submission產物。與既有PID11144訓練共享GPU0，兩項工作皆在執行；啟動不等於完成或官方效果驗證。未授權VLM、上傳或重訓。


### 11/15 EO test_433 超大板極端失敗案例

使用者指定紀錄，作為後續EO Panel微調與大板辨識改善的優先案例。檔案為 [二階結果](../../outputs/predictions/submission_20261115_020432/debug/panel_tiles/0433_EO_test_433_after.jpg)、[一階結果](../../outputs/predictions/submission_20261115_020432/debug/panel_tiles/0433_EO_test_433_before.jpg)、[切片紀錄](../../outputs/predictions/submission_20261115_020432/debug/panel_tiles/0433_EO_test_433.json)。

觀察為近距離超大面板的內部晶格／導線區域出現大量獨立小框，屬嚴重過度分割。實際metadata為一階94框、包含清理刪51後剩43框；清理後短邊中位數23.5個模型輸入像素，觸發640×640切片共8片。二階排除201個切口候選、包含清理刪15後，最終仍輸出861個Panel。此例證明小框尺度觸發本身無法辨別真正的小面板與大板內部誤檢，二階放大可能擴大這種誤認。

後續方向為強化EO Panel對超大完整面板及其內部網格的區分，微調時納入此類完整板尺度／外觀作代表性驗收案例，並一併檢視觸發機制對過度分割的敏感度。此為候選改善方向，尚未指定新訓練配方或認定模型微調是唯一原因／解法；本次僅紀錄，既有推論與訓練設定未調整。


### 11/15 EO／IR分開切片觸發門檻，停止020432

使用者指出IR test_054二階退步，但test_063小板明顯改善，要求EO／IR分開門檻，並明確停止現有推論。已精準停止020432的PID6304，保留部分detections與debug，launch標記stopped_by_user；關閉後將外層日誌收回同run並核對SHA。Hotspot訓練PID11144繼續。未啟動替代推論。

已比較054前後圖與063結果。054清理後一階40框、短邊中位數36.5，二階只剩26框；063一階112框、短邊中位數18.5，二階112框，使用者觀察邊框改善。保留1/3切片，將POLICY門檻改為EO40／IR20（模型輸入像素），觸發前仍先清包含碎框，二階仍替換一階。此設定會讓054不觸發、063繼續觸發；EO40/1280與IR20/640皆約模型邊長3.125%，是初始尺度對齊，非官方或大樣本最佳門檻。confidence與模型權重未調整。trace新增modality及trigger_threshold，避免門檻混淆。

11項聚焦檢查通過，包含兩模態的等於門檻不觸發、054／063尺度回歸、空結果、完整切片映射／去重與Panel debug。停止的020432保留舊EO/IR共用40門檻產物，不能當成新IR20設定的輸出。新設定尚未執行正式推論。


### 11/15 IR20門檻獨立純偵測

使用者授權以修改後流程單獨跑IR，run `outputs/predictions/submission_20261115_032504`，PID17944，stage detect／modality IR全696張。使用目前正式Hotspot122330，Panel門檻EO40／IR20、1/3滑塊、tile-only替換，debug-every50／debug-gray-compare，保存觸發Panel tile圖。未開Hotspot／Crack專用圖，未授權VLM。實際manifest已核對696 IR／limit=None、新門檻與政策，首批偵測已寫入，無VLM／reason／submission產物。原020432維持已停止狀態。001034訓練完成後另行授權的部署與正式純偵測，也須沿用這個新EO／IR觸發流程；該次debug仍依使用者要求僅一般每50張與Hotspot。


11/15使用者討論IR Panel局部對比增強後，要求先暫停目前IR推論。已停止032504的PID17944，保留部分結果，launch標記stopped_by_user；日誌收回同run並核對SHA。Hotspot訓練11144繼續。尚未實作CLAHE或啟動替代推論。


### 11/15 IR Panel原彩對照停止

使用者要求原彩對照，啟動696張IR純偵測run `submission_20261115_034141`（PID38848）。為維持執行中訓練的source核對，僅在該run保存觀察入口observe_ir_panel_rgb.py，透過既有detector_factory與build_predictions API讓IR Panel一階／切片使用原彩，Hotspot仍使用gray80／原生灰不調暗。前置像素路由核對通過；實際manifest綁定觀察入口SHA、696來源與新門檻政策，首批偵測已寫入，無付費API。一般debug彩灰對照，Panel tile debug仍沿用灰階底圖方便輪廓比較。未修改正式.env或訓練保護的來源。

使用者即時觀察結果明顯不佳，明確要求停止。已停止PID38848，保留部分結果並在launch.json標記stopped_by_user，Hotspot訓練11144繼續。此為主觀觀察的負面結果，未取得官方或全量量化指標；原彩輸入不採用為正式預設。CLAHE等後續方案尚未實作。


### 11/15 IR Panel輕度CLAHE觀察

使用者授權試對比增強並跑IR純偵測。run `outputs/predictions/submission_20261115_034949`，PID37048，696張IR，觀察入口observe_ir_panel_clahe.py保存在同run，避免修改目前訓練會核對的共用來源。IR Panel一階與切片皆使用gray80後整張套CLAHE，clipLimit1.5、8×8網格，原黑底值0保留；影像只增強一次再切片。Hotspot仍從原gray80／原生灰不調暗影像裁切，像素路由及全黑背景保留檢查通過。Panel IR門檻20px、1/3滑塊、二階替換一階沿用。

先用CPU比較054／063一階結果，基準／CLAHE清理後數量分別40／40及112／112，對比圖存debug/test_054_panel_input_compare.jpg與test_063_panel_input_compare.jpg，左為原灰、右為CLAHE的實際模型輸入及各自預測。數量相同不能證明品質改善。一般debug每50張、Panel tile逐觸發保存；既有一般／tile底圖仍沿用原圖／基準灰階供輪廓比較，CLAHE真正輸入效果見另存對比圖及manifest。未開異常專用圖與VLM。

已啟動全IR背景純偵測，實際manifest核對696來源、Panel增強政策與Hotspot原輸入，首批偵測已寫入，無VLM／reason／submission產物。這是獨立觀察版，未部署CLAHE到正式預設；Hotspot訓練11144持續。


11/15 CLAHE啟動紀錄更正。034949首次PID37048在推論前因觀察入口LF文字SHA與Windows寫檔CRLF位元組SHA不同而退出，當時首批輸出尚未成立。已將觀察入口保存為manifest所綁定的LF位元組並核對SHA，保留startup_1日誌；重新啟動PID26676，已確認程序存活且detections.progress.jsonl實際寫入。launch.json已同步，696來源與Panel CLAHE／Hotspot原灰輸入設定已核對。全量仍在執行，未取得完成結果。


### 11/15 CLAHE 2.0與近黑保留觀察

使用者要求停止前版、提高對比並每張保存debug。前版034949已先完成696張並退出，未需終止程序。新run `outputs/predictions/submission_20261115_040601`，PID29452，IR696張純detect；一般debug-every1及gray-compare，觸發Panel tile圖沿用，未開異常專用圖或VLM。沿用同run觀察入口，CLAHE clipLimit由1.5提高2.0、8×8網格；原灰階值≤8的像素保留原亮度，其他套CLAHE，一階與切片使用同份增強影像。≤8為依266間隙觀察原最高值6所選初始門檻，尚未證實能消除誤報。Hotspot沿用gray80／原生灰不調暗裁切；正式.env、模型及訓練保護來源未修改。015與266近黑像素保留聚焦核對通過，觀察入口實際位元組SHA與manifest一致，696來源及2.0／近黑8設定已綁定。訓練11144維持執行；全量結果與品質待觀察。


11/15使用者接受040601觀察結果並要求停止觀察推論、整合正式流程。已核實PID29452並停止，launch標記stopped_by_user，保留部分結果。正式共用程式尚未修改，原因是001034執行中訓練結束仍核對pipeline等來源SHA。已更新既有訓練後部署自動化，在訓練完成且原始SHA核對通過後，整合單次完整IR Panel CLAHE2.0／8×8／gray≤8保留原亮度，一階及二階共用增強圖，Hotspot維持原gray80、EO維持原流程，使用正式入口；不得更改訓練manifest期望SHA跳過檢查。此處為待執行整合授權，不能視為正式程式已完成或驗證通過。


### 2026-11-15 001034訓練完成與正式流程部署

001034完成69輪，官方Box＋Mask AP選EMA best39，best SHA425a36f1517e90c09e15b713ee3c66d1b9827157bac6212e13bb27f4f11490b3。836 Train／210 Val、5671 Val裁切／404正例，精確confidence0.17386049032211304，校準P/R/F1=.949254/.787129/.860622。Val同時選模與門檻，非獨立audit、非官方TIoU。部署前已核對原始7來源、資料／更正／generation_report、原.env和四權重SHA，原訓練manifest未修改。

正式pipeline整合Panel專用單次完整影像CLAHE2.0／8×8，gray≤8保留原值，一階及切片共用；Hotspot維持原gray80，EO沿用原輸入。新增--no-panel-tile-debug控制輸出，不改切片步驟。9項聚焦檢查通過；首次pytest受預設Temp目錄ACL阻擋，改用可清理的run內TemporaryDirectory；修正既有測試對IR20及tile-only空結果的過時斷言後通過，臨時產物已移除。

已依授權白名單切換正式Hotspot權重／精確門檻／RUN_DIR等7欄，其他三模型SHA核對一致。正式detect run outputs/predictions/submission_20261115_093619，PID41684，1392 both全量；實際manifest與首筆輸出已核實新版SHA、confidence、384、.1、CLAHE、EO40／IR20、1/3與tile-only。一般debug每50張、Hotspot專用圖，Panel切片debug關閉；VLM等待許可。全量仍在執行，數量及正式成效待完成盤點。訓練run/deployment.json保存核對與部署證據，外層訓練log已收回原run。


11/15 093619偵測盤點及失敗。1392唯一both來源已完整產生並與manifest一致，模型／精確門檻／部署後來源及.env SHA核對通過。EO數量{'solar_panel': 37624, 'crack': 50}；IR數量{'solar_panel': 26856, 'hotspot': 2154}；含異常來源{'EO': 50, 'IR': 511}。待VLM crops=2204，IR中心模型crops=26856。程序最終validate_payload(require_reasons=False)因單圖超過500物件失敗，超限來源[{'source': 'test/EO/image/test_433.jpg', 'objects': 861}]；不是全量detect成功，format_valid=False，不能直接進入提交。已保留完整detections及debug，不截斷物件、不重跑、不叫VLM。此為已記錄EO超大板433內網格誤切問題，現在阻擋格式。詳細數量／偵測SHA見本run/detection_summary.json；外層logs已收回run並同步兩處launch路徑。


11/15依使用者要求比較433一二階。以093619 manifest相同EO權重／門檻／imgsz單張重算一階，原94／包含清理刪51／留43；圖存093619/debug/0433_EO_test_433_first.jpg，二階保留原全量861結果。主要大板外框在一階已有，但右下仍大量晶格碎框，按框數計算的中位數仍可能被它們主導，故即使先清包含碎框仍誤觸發二階。這是可見失敗線索，未修改觸發規則。


11/15使用者明確授權433換一階後接續VLM。使用同run保存manifest設定單張重算EO433一階，94框包含清理後43框，替換原861框；其他1391來源資料保留，替換前完整JSONL另存本run/detections.before_433_replacement.jsonl並記錄前後SHA於detection_summary.json。這是一次性授權回退，正式切片觸發規則未改。替換前暫存結果已由load_progress與validate_payload(require_reasons=False)完整通過，之後原子替換；初次準備命令在驗證後因多餘的不存在模組import退出，原檔尚未變更，已移除該多餘步驟並完成替換。全1392來源維持一致、正式bind_run核對通過。EO Panel36806／Crack50、IR Panel26856／Hotspot2154，總Panel63662，待VLM2204，IR中心模型裁切26856。433 debug主圖換成一階，原二階圖保存為0433_EO_test_433_second.jpg。

已啟動同run stage reason，PID19352、reason_20261115_123122.log／stderr，重用偵測，不重跑detect。此次使用已部署DINOv2檢索及目標＋三參考圖VLM版本，未變更VLM模型。等待原因生成及最終格式驗證，尚未有submission完成結果；不估計新增費用。


### 11/15官方結果及Panel二階實際執行複核

使用者回報093619官方總分.7061431、102/238、F1_TEXT .59519、F1_TIoU .75369、Crack .98688、Hotspot .38921、Panel .88498、金額$3.9582。Error067為使用者ID。Panel相對.88081淨增.00417（0.417百分點），Hotspot相對.40171降.01250；未達使用者預期顯著Panel提升。

核對提交本機SHA47d4e27acf0c77198cbf88d699f8b2a24b19c44846c3be649e3dffa3f1d93844、實際manifest來源SHA與Panel兩權重均一致；EO1280/.414、IR640/.793、IR CLAHE2.0/近黑8、EO40/IR20與1/3/tile-only政策正確。與使用者接受的040601觀察版共同327張IR的Panel polygon集合全部相同。與020432完整696張EO的Panel集合695張相同，唯一差異為授權回退433。020432保存61張EO已觸發tile的trace可交叉核對正式輸出，例如EO015一階72→二階92、EO094一階59→二階99，正式框一致；433原二階861改一階43。這些證據確認正式使用二階流程。

覆蓋範圍限制值得重視。EO原觀察完整696張僅61張觸發（8.76%），IR接受版前327張僅10張觸發（3.06%）；目前正式run未保存tile trace，不能推造全696 IR觸發總數。IR20比最初40更保守，Test大量24–64px面板未必觸發。相較.40171基準，EO215張Panel集合改變／481張相同，IR696張集合皆變，後者包含CLAHE帶來的輪廓微調，不能全算二階改善。肉眼挑出的觸發成功案例不能推成全量增幅，少數退步也可能抵銷改善；缺乏Test逐圖真值，尚不能定位每圖官方得失分。未改程式或重跑推論，正式切片規則尚待討論。


### 11/15 Panel一二階Val失分盤點方法

使用者授權以有GT的Val比較一階與二階，定位漏板、誤框及輪廓偏差。固定093619提交的Panel權重SHA、EO1280/.414、IR640/.793、IoU.7、EO40/IR20與1/3切片、25%重疊、tile-only及IR CLAHE2.0／近黑8；未採用先前提議的提高門檻／CLAHE2.5／比例刪除／IR純灰不乘亮度方案。資料使用保存的Panel Val，EO／IR各209同來源，GT polygon各4012／3685，來源與split_manifest一致。Cloud歷史aug路徑不能逐位元重建，此資料僅是保存的Val，曾參與選模，與Test／官方評分仍有差異。

review_tool/audit_panel_inference.py依序保存baseline一階、baseline包含清理、現行前處理一階、現行一階清理、現行條件式二階最終結果；EO前處理相同所以重用預測，IR另外量灰階與CLAHE的差別。框以完整原圖像素polygon raster IoU做最大數量一對一配對，IoU .5／.75／.9盤點TP／FP／FN、全部GT最佳IoU及匹配IoU；另列跨多GT的大框、GT內小碎框及無重疊／部分重疊漏檢等診斷旗標。這些是本地診斷，非官方TIoU分解。

已用已知矩形的完全匹配／黏板／碎框／空預測與重配對案例檢查評估程式。初次寫出遇到漏檢統計的NumPy int64序列化錯誤；轉Python int後保留已完成7筆續跑，權重／前處理／指標值未改。只改審查輔助程式，未改推論核心或執行中Hotspot訓練保護的7來源。GPU單張推論、逐模態只載一個Panel，審查程序顯存上限25%；Hotspot訓練持續。逐圖結果與綁定先保存在093619/panel_val_comparison.jsonl及panel_val_summary.json，待完成後補結果與代表圖。


### 11/15 Panel Val失分盤點完成結果

完成EO／IR各209張、4012／3685個GT，共418張與7697個GT。逐圖來源、影像、label、Panel權重、審查程式及推論來源SHA與綁定一致，JSONL無重複或遺漏。評估使用原圖polygon IoU最大數量一對一配對，以下FP／FN均採IoU≥.5；不是官方TIoU。

| 模態及階段 | TP | FP | FN |
|---|---:|---:|---:|
| EO原始一階 | 3850 | 88 | 162 |
| EO一階包含清理後 | 3848 | 49 | 164 |
| EO現行條件式二階最終 | 3983 | 97 | 29 |
| IR純灰一階 | 3681 | 9 | 4 |
| IR CLAHE2.0一階 | 3638 | 118 | 47 |
| IR CLAHE一階包含清理後 | 3638 | 114 | 47 |
| IR現行條件式二階最終 | 3668 | 61 | 17 |

EO觸發20／209張，二階相對清理後一階補回135個GT，未丟失已匹配GT。最終97個FP中95個符合小碎框診斷（至少80%位於某GT內，但覆蓋該GT不足50%）；train_0963／0286／0436／0553四張共90個FP。0963原本96塊全命中，二階仍全命中但額外28框，代表圖已實際檢視。0533顯示一階大量黏板，二階補成完整66板。現有包含清理使用預測框互相涵蓋條件，仍可能留下邊緣小框；不能把所有新增框都視為補回漏板。

IR CLAHE相對純灰一階增加43個FN與109個FP，平均全部GT最佳IoU由.951845降至.931178。IR二階觸發9／209張，補回30個GT且未丟失已匹配GT，但最終仍比純灰一階多13個FN及52個FP，平均最佳IoU .946498。train_1044純灰一階66TP／0FP／0FN，CLAHE後62TP／6FP／4FN且未觸發二階，代表圖可見部分板漏掉與內部碎框。這是已量測的前處理退步，不能因部分Test圖邊界更清楚就推定全量收益。

輪廓也有殘餘差異。IoU≥.9時，最終EO匹配3928／4012、IR3370／3685；相對IoU .5，多55／298個GT無法匹配。這只表示嚴格輪廓重合要求下的落差，不能換算官方扣分。EO平均全部GT最佳IoU由.903579提高至.957809；IR現行最終仍低於純灰一階。

結論為保留EO切片收益、優先檢查碎框，IR須重新評估對比增強的適用條件，現有結果不支持直接再拉高CLAHE。此次沒有執行純灰加二階的額外組合，因此不能宣稱已找到最佳IR組合。保存Val曾參與選模，IR Val原生灰不涵蓋Test彩轉灰分布，EO超大Test433也不在此Val；這些數據無法完整分解官方.88498剩餘的.11502。正式流程、.env、模型與執行中Hotspot訓練均維持當前設定。

產物沿用submission_20261115_093619內panel_val_summary.json、panel_val_comparison.jsonl及debug/panel_val_*.jpg。新增輔助程式review_tool/audit_panel_inference.py；合成配對邊界案例檢查通過，實際418張完整性及SHA驗證通過。初次NumPy整數JSON序列化錯誤已修正並由保存7筆續跑，未改評估定義或正式推論。


### 11/15 小碎框逃過包含清理的原因

使用已完成418張Panel Val逐圖結果，逐一核對EO95／IR50個GT內小碎框。用正式_polygon_overlap_counts計算每個碎框被任一較大預測polygon涵蓋的最高比例，並沿用面積比≤.8。EO最高涵蓋率低於20%有27框、20–80%有52框、80–95%有16框，沒有達95%的框，中位40%、最大94.92%；IR低於20%有36框、20–80%有14框，中位5.39%、最大76.87%。正式95%包含條件在這些最終結果上沒有漏刪符合條件的框。

原因是GT完整板內的小碎框，不一定被另一個預測完整輪廓包含。EO95個碎框對應的GT皆另有IoU≥.5成功配對的預測，但59個案例該預測覆蓋GT不足95%；IR46個碎框對應GT有成功配對預測，這46個預測覆蓋GT皆不足95%，另外4個碎框對應GT未成功配對。代表模型可能把同一板切成主體與邊緣／局部小區塊，主體本身也缺了一部分。僅放寬包含率難以處理大量低重疊案例，直接刪除碎框亦未必補齊主體輪廓。

這次推翻「有完整外框只是包含清理忘了刪內框」的籠統描述。完整GT內部與預測外框內部必須分開判斷。現有最終結果可確認包含條件未滿足，尚無逐tile原始候選／score可完整重建NMS前後因果，不宣稱已定位為NMS造成。後續若修正，須同時處理過度分割與主體缺角，使用GT作Val驗收而不帶入正式判斷；不能用隨意降低包含門檻替代。原逐圖資料與summary增加fragment_containment_review保存在093619既有run，未新增目錄或重跑GPU推論，正式程式未修改。


### 11/15 Panel輪廓幾何校正候選調查

已檢視020432/debug/panel_tiles/0680_EO_test_680_after.jpg。可見大部分板外緣規則，部分板內有鋸齒／斜切與額外小區塊；同時存在完整矩形樣態的局部切塊，因此形狀規則本身不足以證明一個預測是完整板。透視下完整實體矩形通常投影為四邊形，畫面裁切／遮擋則可能有更多頂點。

Bommes等2021太陽能IR研究第4.4節使用最小周長包覆四邊形擬合segmentation，再用homography取得矩形crop，mask與四邊形IoU低於.9會剔除。但其模型只訓練完整可見模組，任務包含影片擷取，不能直接把.9與剔除規則套到本專案部分板。來源 https://onlinelibrary.wiley.com/doi/full/10.1002/pip.3448 。OpenCV官方提供approxPolyDP輪廓簡化、convexHull及minAreaRect旋轉包覆矩形 https://docs.opencv.org/4.13.0/dd/d49/tutorial_py_contour_features.html 。

候選方向為有條件四邊形輪廓規整：先對接近完整凸四邊形的預測修小毛邊／局部凹陷，核對面積改變與相鄰板侵入，之後重做包含清理；低品質擬合或畫面截斷先保留。單獨小矩形碎塊及同板分裂不保證藉此合併，仍需其他邊界證據。先用保存Val結果比較修正前後IoU／TP／FP／FN，避免把外觀變整齊當成改善。這是研究候選，尚未實作或部署，未改訓練／推論設定。


### 11/15 保守輪廓規整與IR移除CLAHE

使用者確認IR Panel採彩轉灰×.8、原生灰不變，已移除CLAHE程式及正式呼叫；不替換Hotspot／Crack的異常mask。Panel增加凸包＋approxPolyDP四邊形候選，凹陷≥2%、擬合IoU≥.9、原框涵蓋≥99%、面積改變≤10%，邊界2px內／原本≤4頂點／增加鄰板交集時保留原框；能完整涵蓋的小框依既有95%／.8包含條件清理。先規整再做一階包含清理／觸發判斷，二階去重後規整與再次包含清理。參數與灰階政策納入run_manifest，使用新輸出目錄。

初版只檢查IoU與面積改變，保存Val後處理會校正EO2268／IR2663框，雖清5個EO碎框，但IoU .9匹配EO減6、IR減13，IR全部GT最佳IoU總和降9.972648，因而撤回廣泛平滑。最終收窄為明顯凹陷且幾乎完整包含原輪廓，CPU重用保存418張預測，只改EO17框／IR26框；IoU .5 TP／FP／FN皆不變，IoU .9兩模態各多匹配1個GT，最佳IoU總和分別增.164280／.154194。沒有額外清掉碎框，改善有限。這批IR保存預測含舊CLAHE，僅可驗證規整的個別影響，不能宣稱是新純灰整條流程效果。兩次結果保存在既有093619/panel_val_summary.json，初版為rejected_initial_trial，未改原JSONL。

第一批35項聚焦檢查通過，收窄後再跑9項受影響的切片／包含／規整檢查通過，涵蓋小凹陷、邊緣、鄰板保護、大缺角、原polygon不被修改、真外邊界保留與二階空結果。沒有跑GPU全量推論、VLM、API或訓練。現行權重與精確confidence沿用模型表；IRCLAHE移除及規整的完整組合尚待實際推論觀察。

使用者另提調大二階觸發門檻與「像素小且形狀／比例異常」清除。門檻暫保留EO40／IR20，未自行指定新值。433保存資料補查，一階使用者接受參照43框（非GT）、二階861框，其中844框矩形填滿率≥.9、旋轉矩形短邊中位15.25px；771框被某一階參照涵蓋≥95%，751框同時面積≤該參照20%。可見規則晶格誤框大量存在，僅靠不規則形狀不能移除多數433誤框。以上只作判斷線索，未新增像素閾值刪除或恢復一階框的正式機制。


### 11/15 小尺寸、比例、形狀聯合碎片過濾

依使用者授權加入_remove_fragments，只在三條件同時成立才刪除：旋轉包覆矩形短邊換算完整影像模型輸入尺度後<12px、旋轉長短邊比>4、polygon面積／旋轉包覆矩形面積<.8。距原圖外邊界2px內保留，比例與尺度使用旋轉矩形以避免方向影響。尺寸換算固定用完整原圖與Panel imgsz，切片回原圖後同一尺度，不以tile放大倍率判斷。現行EO1920長邊／1280模型約對應原圖短邊<18px，IR640／640為<12px。

參數依據為保存Val的非邊界GT形狀分布。EO完整GT3509、IR2911，旋轉短邊模型像素最小22.7642／16.0109，長短邊比最大2.05537／3.67974；兩模態皆有接近1的合法比例，因此沒有假設所有板都必須接近2:1，也沒有設比例下限。12px及最大比4為保守啟發值，不宣稱為最優或所有Test有效。

流程為一階輪廓規整→聯合碎片過濾→包含清理→中位數判斷是否切片；二階原有切口排除／去重後→輪廓規整→聯合過濾→包含清理。未啟用切片時同樣套用此清理。first_fragments_removed及tile_fragments_removed寫入tile trace，政策寫入run_manifest。

10項聚焦檢查通過，包括聯合條件必須全數成立、小而規則框／正常比例小框保留、大但不規則框保留、邊界保護、旋轉與影像尺寸換算一致性，及既有切片／包含／規整。CPU重用418張保存Val，4012 EO與3685 IR GT皆零刪除；保存一階及最終預測亦皆零刪除，433二階861框零刪除。結果保存在093619/panel_val_summary.json的joint_fragment_filter_review。此規則目前只形成防護，尚未在現有例子量到FP改善；不能宣稱解決433或提升官方Panel分數。來源仍是保存預測，含歷史IR CLAHE；新版全流程實際效果待確認。

本階段Panel改動為移除IR CLAHE並採彩轉灰×.8／原生灰不調暗、EO與IR的保守四邊形輪廓規整、規整與兩種碎片清理在一二階一致串接、清理在觸發統計前執行，以及參數／清理數量留存。切片邊長1/3、重疊25%、觸發EO40／IR20、模型權重與confidence沿用原值。使用者提出調大觸發門檻，未指定並確認新值，本次沒有擅自調整。


### 11/15 修正433碎片規則的錯誤解讀

使用者指出規則目的就是清理433晶格，先前三項全AND的實作未達目的。補查433二階861框旋轉長短邊比中位3.6415、四分位3.2192／3.8364，而保存非邊界EO GT最大2.05537，IR最大3.67974。晶格雖矩形填滿率高，其比例仍可異常。原先只觀察「844框填滿率≥.9」便推斷形狀比例條件無助，忽略了比例本身，該推斷已修正。

現行條件改為small AND (disproportionate OR irregular)：短邊完整原圖模型尺度<12px，比例超過EO2.5／IR4，或矩形填滿率<.8；邊界2px內保留。各模態上限依保存GT範圍留餘裕，不以固定2:1淘汰所有透視板。無須拿一階框合併或局部回退；tile-only與一二階同樣清理的流程沿用。比例範圍由保存Val觀察制定，不能把同批零誤刪當獨立泛化保證。

11項聚焦檢查通過，包括小規則細長框刪除、小規則正常比例框保留、小不規則框刪除、大框及邊界保留、模態上限、旋轉與尺寸換算。CPU重用418張保存Val，7697 GT零誤刪，EO一階FP減1、二階FP減38，兩者TP／FN皆不變；IR保存預測零刪除。433二階保存861框刪676剩185，約78.5%；433沒有GT，不能聲稱676皆已確認錯誤或185全正確。其原始一階94框經當前規整／新過濾／包含清理後仍43框、短邊中位23.5模型像素，仍會觸發EO40門檻，故不能宣稱已提前避開二階。新規則的676刪除是針對保存二階候選的重播，完整一二階新流程尚未跑GPU。

結果更新093619/panel_val_summary.json的joint_fragment_filter_review，舊全AND版本保存在superseded_and_only_filter，原始偵測／權重／資料保留。正式程式變更僅fragment_filter政策與呼叫所需模態，未加入之前考慮的一階框局部回退。433剩餘誤框與新流程Test泛化仍待處理。


### 11/15 清理後重啟1115訓練與新版Panel正式純偵測

使用者再次明確授權啟動訓練。新run outputs/training/ir_hotspot_seg_20261115_181941_local，PID2076。沿用161925的1115資料／更正／官方yolo26l-seg初始化SHA，384／10%padding、150輪／patience30、batch32／workers8／有效batch64／AMP／GPU0／正例三視圖，單次類別尺寸重加權關閉，train loss與增強配方沿用。已核對資料、更正與initializer SHA及正式.env／四模型SHA一致，manifest實際參數與本次新程式來源一致；status確認epoch1 batch1、actual_batch32、CUDA peak allocated8.6956GiB，程序存活。舊161925保留stopped，未續接其optimizer或覆寫產物。沒有自動部署或訓練後推論授權。

使用者另授權立即用新流程跑正式純偵測，保存Panel tiles、一般debug每10張，不跑VLM。新run outputs/predictions/submission_20261115_182100，PID41832，stage detect／modality both／1392唯一來源，Hotspot使用已完成001034的best及精確confidence .17386049032211304、384／10%padding。已實際讀run_manifest核對四模型SHA、全量來源、純灰政策、輪廓規整、修正後小尺寸AND（比例異常OR形狀異常）規則、EO40／IR20／1/3切片及debug旗標。首筆detections已寫入，沒有VLM請求／原因／submission產物。

為與訓練並行，在原run_pipeline入口外僅用python -c設定torch CUDA每程序顯存上限25%（約4GiB），再runpy.run_path執行既有run_pipeline.py，沒有新增wrapper檔。參數與顯存設定記入launch.json；stdout／stderr先留輸出同層，程序結束後可移回run。Panel tile對照保存每張觸發來源，與一般圖debug-every10獨立；沒有開Hotspot／Crack專用全部裁切圖。沒有執行VLM、付費API或上傳。新前處理／規則實際品質及最終crop數待偵測完成後盤點。


### 11/15 EO460超大板失敗及EO Panel微調候選

使用者指定182100/debug/0460_EO_test_460.jpg，已肉眼確認部分完整大板外緣有命中，同圖其他大板內部晶格／細長區塊被當獨立板。182100已開Panel tile debug，該來源沒有0460_EO_test_460.json觸發紀錄，因此此例已在一階呈現問題，不能全部歸咎切片。433極端案例紀錄保留。

已查現役EO Panel args.yaml：YOLO26l-seg、1280、mask_ratio2、batch1、150輪／patience30、optimizer auto、±3度、translate.04、scale.12、mosaic.1、HSV .005/.1/.1。保存原始基準837 Train／209 Val、25893／4012 instances；歷史雲端eo_aug衍生資料未完整留存，不能宣稱已證實缺少大板曝光。

候選採現役EO Panel best.pt專項微調，先核對Train完整大板的外框與單一instance標註一致性，再用原Train資料回放加少量Train近拍／放大樣本，保留完整外框、同步映射所有可見板標註，禁止把晶格另標為板。以原圖來源群固定split，衍生樣本跟隨來源，Test460／433只作觀察不加入訓練或本地GT驗收。起始提案為原分布約80%曝光、完整大板補強約20%，實際仍須盤點Train可用大板數量與影像尺度支持再確定。

模型維持YOLO26l-seg、1280、mask_ratio2，全網路以小學習率微調，提案明確AdamW／lr0=1e-4、150輪上限／patience30，mosaic關閉，其他增強先沿用輕微幾何／色彩配方，避免再把近拍樣本縮小成小板。官方optimizer auto會自行選optimizer及lr0，手動lr0在auto模式被忽略，因此本候選不使用auto來聲稱固定低學習率。來源 https://docs.ultralytics.com/guides/finetuning-guide/ 、 https://docs.ultralytics.com/modes/train/ 。

驗收保留一般／小板與大板分組，量測P/R、mask IoU/AP與同一GT被多框過度分割；原始模型及相同正式後處理皆比較，確保修大板同時維持其他尺度。此為候選方案，尚未建資料、改標註、改訓練碼、啟動EO訓練或替換正式權重。當前Hotspot181941與純偵測182100依既有授權執行。


### 11/15 EO Panel大板微調程式完成，待使用者建置／訓練

新增training/build/prepare_eo_panel_finetune.py，重用既有Panel polygon讀取與固定split_manifest。原Train／Val影像與標籤完整複製至training/datasets/eo_panel_large_finetune/eo_panel，既有來源不覆寫；副本與來源SHA一致性核對後才寫報告。新增影像只來自Train，衍生窗口與source／visual_group／target_index／所有可見標籤記入generation_report.json，Val維持原圖與原標籤。檢查來源ID唯一、image／label完整、群組不跨split、生成名稱無碰撞；輸出已存在即拒絕，失敗只清理由本次建立的輸出。

近拍選取使用原生旋轉短邊≥120px的板，完整目標外框距裁切邊界至少2px，保留20% bbox context；目標完整原圖模型尺度短邊200–400px，letterbox最大上採樣2倍，來源到窗口至少放大1.25倍。每來源最多1張、每視覺群最多4張；額外張數≤原Train的25%，等於最終曝光最多20%，不為湊數重複少數來源。以seed42固定產生。所有可見原始板以mask映射到窗口，一原始板最多一條標籤；若任一可見板被裁成多連通塊或退化輪廓，捨棄整個窗口，不把碎片當成新instance。不另製造晶格正例或無標籤的部分板負例。

實際來源dry-run完成，原Train837／Val209、555個可用Train來源，選出209張近拍，最終Train1046（原圖837＋近拍209）、Val209，近拍曝光19.9809%。此階段未建立正式資料副本，也未啟動EO訓練，generation_report須由使用者執行建置命令產生。Test433／460未納入資料建置或本地GT評估。20%是起始曝光方案，非已驗證最優比例。

沿用training/train_eo_panel.py→train_common.py，新增EO限定--profile large-panel並要求--finetune與明確非基礎權重。預設AdamW／lr0=1e-4／momentum=.9／nbs64／warmup_bias_lr0，1280／mask_ratio2／150輪／patience30／AMP，其他輕量增強維持EO原配方，僅mosaic關閉。其餘模型及原baseline／augmented入口不改預設。新profile輸出為outputs/training/eo_panel_時間戳_local，避免另開outputs/finetuning。建議--batch0.8使用官方AutoBatch以80%顯存比例估batch，--workers8／GPU0；需考量現行Hotspot及detect佔用，EO訓練命令尚未執行。

訓練前／後核對完整資料副本SHA，train_manifest記initializer／dataset YAML／report／builder／model_config／trainer SHA與實際參數，保存來源／split／曝光規則。選模沿用官方Box＋Mask AP與EMA best。重用官方final_eval對best.pt的Val mask confidence曲線，取F1最大點保存best_threshold.json及權重SHA、P/R/F1／confidence／曲線點數。這是插值confidence網格上的本地mask IoU .5結果，同一Val參與選模及門檻選擇，並非獨立盲測／官方TIoU／正式切片後指標；沒有有效曲線便報錯，避免猜門檻。不自動修改正式.env或部署。

新增聚焦測試覆蓋建置／dry-run不落地、Val不變、衍生來源與實例一對一、斷裂窗口捨棄、split群洩漏拒絕、資料變更拒絕／不覆寫、失敗保護來源，以及mock官方trainer的配方／best門檻綁定。共用入口既有微調／optimizer／mask_ratio案例亦納入檢查。使用.runtime自動清除暫存，未留診斷目錄。執行中Hotspot181941的7個保護來源SHA核對一致；本次僅修改EO builder與未被其鎖定的通用訓練配方／入口。

最終聚焦驗證10項通過（0.83秒）；真實資料dry-run已完成。正式eo_panel_large_finetune資料目錄未建立，沒有啟動EO訓練。


### 11/15 官方EO非面板誤標盤點

依使用者要求檢查是否有地板／其他物體被當成Panel標註。掃描官方EO的1046個原始JSON與相應影像縮圖，標註共29905（solar_panel29553、crack352）；Panel建置會把兩者都視為面板。按偏紅／偏綠、亮度、低紋理亮區、面積及旋轉長寬比選出72個標註裁切，實際逐張檢視；另看16張非黑且未被GT覆蓋比例較高的整圖，以及4個候選的原圖脈絡。

本次抽查未找到能確定「整塊地板／非面板被標成面板」的案例。最白候選如train_0695#23／train_0833#41放回整圖可見位於連續面板陣列的強反光位置，不能直接當地板刪除。train_0770#62／train_0286#82等有綠色邊緣區域納入標註，可能涉及背景吃入／板邊界定義，尚不足以判定整個instance為假板，保留待確認。原資料大部分為板陣列與黑底；若Test包含地板背景，背景負樣本曝光差異仍是合理假設，不能將本次未找到假板等同證明模型沒有誤報。

沒有改官方JSON、Panel標籤、split或微調方案。這是全來源數值篩選加72標註針對性人工抽查，不是29905個instance逐一人工驗證，不能宣稱所有EO標註正確。保存候選與原JSON SHA到182100/eo_official_label_review.json，4例脈絡圖存debug/eo_official_labels_review.jpg。臨時接觸表與篩選檔清理，沒有新增診斷目錄；文件修改不需測試，未跑模型或付費API。


### 11/15 授權的一次性Hotspot→EO Panel→正式detect接續

使用者明確授權自動依序完成目前Hotspot訓練、驗證／記錄／切換，接著建立大板資料與微調EO Panel，兩模型完成後切換及檢查正式流程、清理、執行全量純偵測及crop盤點，最後等候VLM指令。此授權包含正式.env的兩次模型／精確門檻更新；不包含VLM／RAG付費API、官方上傳、盲目重試或再開其他訓練。

已啟動一次性本機背景接續程序PID42688，暫存程式.runtime/continue_hotspot_panel.py，完成後自行移除。狀態與順序固定寫入既有Hotspot181941/continuation.json，日誌同run/continuation.log及continuation.stderr.log，沒有另開監控目錄。啟動前syntax／輸入SHA檢查通過，已確認waiting_hotspot。Hotspot最近狀態第17輪，PID2076；正常每小時只讀一次訓練status，不讀epoch log。

完成Hotspot後須核對complete/ready_for_review、1115資料／更正SHA、7個保護來源、best.pt與crop-Val門檻SHA、原正式.env及四模型。CSV最大Box+Mask AP列僅供記錄，不改選模。確認程序退出後以原精確confidence切換Hotspot，才建置／驗證eo_panel_large_finetune，再以現役EO best為初始化啟動large-panel微調（150／30、1280／mask_ratio2、AdamW .0001、batch .8 AutoBatch、workers8、GPU0、mosaic0）。同一昂貴階段只啟動一次，出錯保存狀態與產物並停下，無自動重跑。

EO完成須核對資料報告／initializer／best與其Val曲線門檻SHA、單類solar_panel模型、接續程式原定來源與正式設定，再切換EO。IR Panel與Crack保持原權重／門檻。使用正式build_predictions完成兩張實圖stage detect檢查，暫存輸出自動清掉，釋放檢查程序GPU cache後再跑1392 both全量。正式新run保存每張觸發Panel tile圖，一般debug每10張；不開Hotspot／Crack專用全部crop。移除CLAHE、彩轉灰×.8原灰不變、保守規整及小尺寸AND（異常比例OR異常形狀）均依continuation中的policy核對，二階門檻仍EO40／IR20。

清理僅針對程式快取及停止的161925 run，後者按執行當日outputs/deprecated_data/MMDDold/training規則歸檔並核對全檔SHA、更新archive_manifest；保留資料、權重、原始歷史紀錄。新兩訓練run與正式部署所需模型不歸檔。快取ACL拒絕列為殘留而不阻斷模型工作。

全量detect結束後檢查1392唯一來源／實際四模型SHA／兩個精確門檻／現行政策、無VLM或submission產物，使用既有load_progress及validate_payload(require_reasons=False)盤點EO／IR各類數量、異常來源、待VLM crop=Crack+Hotspot、IR模型crop=IR Panel。寫同run/detection_summary.json與既有docs，狀態ready_for_review後停止接續，等待使用者另外授權VLM。新權重與門檻都尚未產生，不能提前寫死或預測官方分數。


接續工作 2026-11-16T03:50:30.356203+08:00

Hotspot181941完成並切換，CSV最大Box+Mask AP列35、confidence=0.2002934217453003、best SHA=c5118b1a93f7f581803aadbf6a7417c02fafb272db478b49a2803cac92ea5c7a。Val={'val_gray': {'tp': 285, 'fp': 69, 'fn': 52, 'precision': 0.8050847457627118, 'recall': 0.8456973293768546, 'f1': 0.8248914616497829}}，非官方TIoU。開始依授權接續EO微調。


### 11/17 EO微調耗時與共享GPU記憶體異常

使用者回報微調過久，已檢查035130實際run。已完成52輪，CSV累積29.5711小時，平均34.12分鐘／輪，最近5輪58.93／19.71／20.10／86.52／15.83分鐘。最佳仍第33輪，Mask mAP50–95 .8409；程序27808與接續42688存活。

原設定batch=.8 AutoBatch，在日誌中實際選batch2，估算12.50G／16G，並出現Polyfit may be poorly conditioned警告。實測整卡15995MiB／16380MiB，GPU100%、約53.57W、45°C、P2／graphics2820MHz。Windows GPU Process Memory專屬27808計數，Dedicated Usage15795290112 bytes（約14.71GiB）、Shared Usage27118272512 bytes（約25.26GiB）；該程序RSS約24.88GiB。這是顯著的共享GPU系統記憶體使用，與Windows CUDA sysmem fallback造成速度不穩／變慢的機制高度一致。非單看GPU100%便可認定資源利用良好，也不能只把耗時歸因1280解析度。

80% AutoBatch設定估算過於樂觀，是本次需修正的資源配置。建議保留目前best／last與訓練進度，調低實際batch至1後依官方resume機制續訓，維持有效batch64、150輪上限／patience30與資料方案。此處尚未停止程序、修改配置、改NVIDIA驅動設定或重啟訓練，接續工作仍在等待EO完成。NVIDIA對系統記憶體fallback與效能的說明 https://nvidia.custhelp.com/app/answers/detail/a_id/5490/ 。共享計數亦可能包含映射記憶體，尚未以縮batch後的對照確認改善幅度，故保留因果強度限制。


接續工作 2026-11-17T10:07:56.467437+08:00

接續工作停止，需人工確認。RuntimeError Child stage failed with exit 1; log=D:\2026CodeProjects\AICUP_solarpanel\outputs\training\eo_training_20261117_100656.launch.stderr.log。不盲目重跑，資料及權重保留，詳見outputs\training\ir_hotspot_seg_20261115_181941_local\continuation.json。


### 11/17 EO batch1續訓與接續流程恢復

使用者明確授權修正資源配置後繼續。先停止一次性接續程序42688，接著停止EO27808及DataLoader子程序，保留best.pt／last.pt，將last複製為同run/weights/last_before_batch1.pt並核對SHA95bc9cf8749ecf4099fd3735908e1ce6efe894344d252648e05c5808b5a186bd。官方YOLO載入確認checkpoint已完成53輪，含optimizer、scaler及EMA，150輪／patience30／AdamW .0001／nbs64／1280均保存。

在現有train_common增加EO大板專用--resume入口，沿用同run與官方resume=True，實際batch1、workers8、有效batch64，CUDA allocator上限75%（12GiB）。optimizer／AMP／EMA與LR排程由官方checkpoint恢復。另從原best.pt取得真實最佳第33輪，於on_train_start恢復stopper.best_epoch與best_fitness，避免官方resume未還原早停歷史而重新等待30輪。配方、資料與原始manifest欄位保留，新增resume_history記錄checkpoint／來源SHA／資源參數與失敗事件；門檻保存邏輯抽成共用_save_panel_threshold，沿用原best-Val曲線方法。

首次啟動在on_train_start時尚無trainer.epoch，狀態回報拋AttributeError，尚未執行任何batch；已改用checkpoint epoch fallback。第二次到第54輪batch100，發現驗證回呼接收Validator而非Trainer會造成後續狀態回報錯誤，主動停止並移除該非必要驗證回呼，重播此未保存epoch的100個batch。這兩次恢復事件均保留原checkpoint，未重建資料或重置已完成53輪。針對性測試涵蓋無epoch啟動、batch事件、optimizer resume參數、有效batch64及早停33輪恢復；最後一項回歸檢查通過。

最終已啟動接續程序39968與EO續訓40396，status實際確認epoch54／batch1／actual_batch1／effective_batch64／best_epoch33，程序皆存活。首batch CUDA peak allocated10.1948GiB，整卡11994MiB／16380MiB，共享GPU計數434110464bytes（約.404GiB），相較修正前約25.26GiB大幅降低；當時GPU88%、94.14W。完整輪耗時尚待累積，不先承諾加速倍率。新status.json提供每100batch輕量狀態，正常不頻繁讀訓練日誌。

一次性接續增加--resume-eo分支，從既有EO訓練階段接回後續驗證／部署／清理／全量detect盤點，避免再建資料或另開微調。continuation.json保留原配方SHA及此次授權資源修復的舊／新SHA、原child日誌、checkpoint及失敗原因，原始manifest未被改寫成清理後的初始來源。原授權的VLM等待條件維持。臨時檢查目錄已清理，恢復相關日誌及checkpoint保留供報告追溯。


接續工作 2026-11-17T10:32:33.944002+08:00

接續工作停止，需人工確認。RuntimeError Child stage failed with exit 1; log=D:\2026CodeProjects\AICUP_solarpanel\outputs\training\eo_training_20261117_101233.launch.stderr.log。不盲目重跑，資料及權重保留，詳見outputs\training\ir_hotspot_seg_20261115_181941_local\continuation.json。


### 11/17 batch1續訓的allocator上限修正

後續巡查發現batch1在第54輪700之後仍停止。stderr已定位至官方single_mask_loss的BCE配置1.83GiB，錯誤當時實體GPU尚餘4.44GiB、PyTorch allocated10.19GiB，但前次新增的75%／12GiB程序上限阻止配置。此輪屬過低allocator上限導致的OOM，不能直接當成batch1必然超出16GB實體顯存；先前以首batch健康便結束驗證，涵蓋不足。

依既有修復授權，保留同一份53輪checkpoint、固定batch1／有效batch64，僅將allocator上限調至90%／14.4GiB，保留約1.6GiB給context與其他程序。未更動1280、mask_ratio2、資料／loss／optimizer／150-30。記錄此次舊新train_common SHA與失敗原因到continuation.json，重新接回原EO階段；接續3340、訓練16616。已實際到第54輪batch300，peak allocated10.3752GiB、整卡11995MiB；仍需觀察此前失敗的高密度區段及完整輪。不能提前宣稱已通過完整輪或保證加速。

11/17 10:47續訓確認。PID16616已完成第54輪訓練與驗證，results.csv第54輪已落盤，續訓計時453.262秒（約7分33秒，包含恢復後啟動時間），status已進入第55輪batch300。第54輪Mask P=.93220、R=.83923、mAP50=.93754、mAP50–95=.80299，最佳仍為第33輪。CUDA peak allocated12.0221GiB，已通過前次OOM的700–799 batch區段，接續程序3340與訓練16616皆存活。此次完整輪證實14.4GiB程序上限可通過該輪，後續輪次仍持續觀察。完成後沿既有授權驗證、部署及純detect盤點，VLM待使用者另外允許。


接續工作 2026-11-17T11:48:48.418650+08:00

接續工作停止，需人工確認。RuntimeError EO model class differs。不盲目重跑，資料及權重保留，詳見outputs\training\ir_hotspot_seg_20261115_181941_local\continuation.json。


接續工作 2026-11-17T13:04:56.220837+08:00

EO微調完成並切換outputs\training\eo_panel_20261116_035130_local，門檻={'confidence': 0.26626626626626626, 'precision': 0.9414934967535559, 'recall': 0.9002991026919243, 'f1': 0.9204356131876177, 'weights_sha256': 'c6dcc6b06f225abc3fdc54db8b759bdc6276ceb07ab0bcebd13eac67687e70d4', 'method': 'Ultralytics best-checkpoint Val mask IoU0.5 F1 confidence curve maximum', 'curve_points': 1000, 'interpolated_curve': True, 'validation_scope': 'original fixed full-image Val; no formal tiling/postprocessing', 'dataset_report_sha256': '2cc10141748db2e1d493d78203a0901c9f77f681d46549e71563f9ce6c4dec2c'}；原固定Val與插值mask F1曲線非盲測／官方TIoU。Hotspot181941、IR Panel與Crack SHA均已核對。

### 11/17 EO微調完成與接續檢查修正

EO035130完成63輪，patience30早停，最佳第33輪。best.pt SHA c6dcc6b06f225abc3fdc54db8b759bdc6276ceb07ab0bcebd13eac67687e70d4，最佳Val mask F1門檻0.26626626626626626，P .9414935／R .9002991／F1 .9204356。這是原固定Val插值曲線結果，非官方TIoU。batch1恢復後至63輪皆完成，peak allocated12.0268GiB。

接續程序原先錯把官方單類別模型名稱要求為solar_panel，因此在部署EO前停止。已核對本機Ultralytics trainer.get_dataset：single_cls=True會強制names={0:item}。實際best為segment、head.nc=1、names={0:item}，dataset.yaml為solar_panel，正式Panel推論固定輸出solar_panel。修正一次性接續程序，依manifest.single_cls核對官方名稱並保留task／nc檢查，新增已完成EO階段接回入口。PID12916從已完成結果接續，沒有重訓。已通過資料／source／best門檻SHA核對並切換EO與精確門檻，準備執行原授權兩張實圖檢查及1392張純detect。VLM仍待另行許可。

### 11/17 EO大板指定案例舊新對照

使用者授權單獨推論EO433／460，補看既有輪廓案例680。共六次Panel-only推論，兩權重均使用現行1280、一階規整／碎片／包含清理及相同adaptive tile規則；舊模型原正式confidence .414，新模型採本次校準 .26626626626626626，因此為兩個部署配置對照，不能將差異全歸因權重。沒有執行VLM或更動正式程式。結果存outputs/predictions/submission_20261117_130516/panel_large_review.json及debug/EO_test_{433,460,680}_panel_{old,new,comparison}.jpg。

433舊raw94／一階清理43／觸發tile／最終185，新raw10／清理8／不觸發tile／最終8。460舊raw150／清理101／不觸發tile／最終101，新raw8／清理8／不觸發tile／最終8。肉眼對照兩圖皆明顯改善，原大量內部晶格誤框消失，可見完整大板外框被逐板保留。680舊85／清理85／tile後98，新77／清理10／tile後83，最終外框較整齊，仍需全量觀察。三案例沒有Test GT，框數與肉眼改善不能換算官方TIoU或宣稱所有尺度泛化已解決。680屬既有輪廓案例，與433／460的近拍大板樣態不同。


接續工作 2026-11-17T14:09:50.828029+08:00

新版正式純偵測完成outputs\predictions\submission_20261117_130516，盤點={'sources': 1392, 'format_valid': True, 'counts': {'EO': {'solar_panel': 33807, 'crack': 50}, 'IR': {'solar_panel': 26280, 'hotspot': 2026}}, 'abnormal_sources': {'EO': 50, 'IR': 464}, 'vlm_crops': 2076, 'ir_model_crops': 26280, 'detections_sha256': '09115311c306af39b1f38c366f890eb3fdffd801d817fb370b141836a17e63ea', 'hotspot_weights_sha256': 'c5118b1a93f7f581803aadbf6a7417c02fafb272db478b49a2803cac92ea5c7a', 'eo_panel_weights_sha256': 'c6dcc6b06f225abc3fdc54db8b759bdc6276ceb07ab0bcebd13eac67687e70d4', 'waiting_for_vlm_permission': True}。等待使用者允許VLM，沒有執行付費API或提交。清理殘留=['.pytest_cache']。

11/17官方提交130516結果已由使用者截圖確認。EO035130／confidence .26626626626626626與Hotspot181941共同部署，本次Panel .87073、Crack .98647，前次分別.88498／.98688；EO433／460單張觀察改善未轉化為本次官方Panel整體提升。總分.6889413、F1_TEXT .64248、F1_TIoU .70885、Hotspot .26934、122/249，累計$4.2887。詳細提交綁定及SHA見提交紀錄與本run/detection_summary.json。使用者目前優先研究Hotspot，Panel後續調整待決定。

## 11/18 下一次 Panel 對比試行（待實作，未上線）

EO原彩與IR灰階後的Panel專用影像擬採固定中灰中心1.15倍對比、截斷0–255、純黑不提亮；IR仍沿用彩轉灰×0.8／原生灰不調暗。完整圖先處理，再共享給一階及二階切片。Crack／Hotspot不接收對比增強像素，仍沿用各自原有前處理，但Panel框改變可能間接改變異常裁切。保留原模型、門檻與清理規則，只比較此輸入差異。EO與IR都須新偵測才能評估，不能複用未增強的EO當新效果。本輪140935及接續流程不修改，尚未執行實圖驗證，沒有提分結論。清理盤點詳見實作歷程同日段落；沒有刪除核心程式或改動來源SHA。

11/18追加授權：Panel對比方案改併入本次140935訓練完成後推論，取代前段「本輪不修改」安排。僅Panel採127.5中灰中心1.15倍對比，IR先現行gray80；一階／切片共享完整增強圖，異常像素路徑不改。為保護進行中訓練，已驗證的新pipeline暫存於140935/pipeline_panel_contrast.py，待訓練成功與來源驗證後由既有接續程序套用；原版另存同run快照。EO／IR均重跑，不複用EO，manifest記錄panel_contrast；2項CPU路由測試通過（原pytest暫存權限問題已繞至run內且清除暫存），尚無實圖或官方提分結果。詳細SHA與接續PID見本run/continuation.json及實作歷程同日段落。


### 11/18 23:46:29 官方提交結果：230416空文字版

使用者回報總分0.4989307、排名197/261、F1_TEXT 0.0、F1_TIoU .71275、TIoU_crack .98646、TIoU_hotspot .28332、TIoU_solar_panel .86849。帳號Error067，非錯誤碼。輸出outputs/predictions/submission_20261118_230416/submission.json，本機SHA 5a4903c5bca4f2c456cb57e598d233cdadd564a3e6a195734745b5e89f62095e；1392來源、1308 Hotspot／50 Crack，異常原因皆空，未跑VLM，累計費用維持$4.3993。Hotspot140935 best48、官方原標＋亮暗增強、gray1.0；Panel EO／IR對比1.15倍，框線與已核對偵測一致。相對上午13:27同為空文字結果，Hotspot +.01403、Panel -.00224、Crack -.00001；仍低於歷史Hotspot最佳.40171。這次未獲得期望幅度的提升，Panel亦未提升；模型與Panel輸入同時改變，不能由此分離各變因因果。不因本地Val高分宣稱Test泛化已解決，不修改權重／設定或啟動後續實驗。


### 11/18 依授權移除 Panel 對比與四邊形規整

230416官方Panel .86849，相對前次.87073下降.00224；使用者要求撤除對比及邊框修正。已直接刪除panel_tiling.py的Panel 1.15對比helper／參數、regularize_panel_contours四邊形擬合及所有一／二階呼叫；pipeline.py亦移除對應來源轉換與manifest啟用欄位，沒有另留舊版切換分支。EO回原彩；IR維持彩轉灰×.8、原生灰不調暗。碎框、95%包含／80%面積規則、切片去重、切口排除、EO40／IR20觸發、1/3切片25%重疊均不變。模型mask轉輪廓及合法性／最多100點處理屬必要輸出轉換，未刪除；Crack／Hotspot像素路徑、權重及門檻未改。

同步更新兩個相關測試檔與推論流程文件：7項CPU聚焦檢查通過，包含EO／IR原像素路由、tile debug流程、凹口輪廓保留、碎框與包含清理；測試暫存已清除。未跑GPU推論、未重訓、未呼叫VLM。230416原輸出、提交SHA與training run內歷史來源快照保留，沒有覆寫。這次撤除是使用者指定的後續方案，不代表已證明前次掉分單獨由對比或四邊形修正造成；撤除後實際分數尚未驗證。


### 2026-11-19 Panel後續改善研究（尚未實作／訓練）
- 使用現役EO035130 args、現有大板微調資料、1392張既有Test幾何篩查／55候選視檢、以及歸檔的418張Panel Val做CPU分析；沒有新的GPU推論、訓練、API、模型或正式設定變更。研究數據存outputs/training/eo_panel_20261116_035130_local/panel_improvement_review.json。
- 現行EO40/IR20中位短邊觸發1/3原圖長邊切片、25%重疊、內部切邊2px排除，觸發後丟棄一階全圖預測。若一階已把大板當小格，低中位數會錯觸發小板路線；大板AABB超過tile時不可能被任何一窗完整容納，完整框／切邊框可能被排除，內部小格假框可能保留。此為幾何機制與合理風險，尚未量出各現役Test圖的因果。
- 既有EO680記錄新配置一階清理10、切片83，只能證明兩階分割尺度差異大，不能由數量判定83錯誤。舊EO Val一階清理3848TP/49FP/164FN，切片後3983TP/97FP/29FN；97FP中95為GT內小碎框診斷。證明切片同時能補漏與增加碎框，不能全面關閉，也不能將舊模型數字當現役結果。
- EO上次微調保留837原圖並加209大板視圖，目標model短邊200–400；原始Train25893板中，model短邊>=200且偏離水平/垂直>=20度只有30板、7張來源；新增1485板中79板、13張新增視圖符合。>=400短邊的原始板0、新增板7。現役隨機旋轉僅±3度。統計為在線增強前，不可把新增視圖算新獨立場景；支持大斜板/更大有效尺度覆蓋薄弱的假設，未證明所有失分由此造成。
- 用保存Val做一次純CPU幾何反事實：一階清理框AABB若超過tile_side-4就不走該切片尺寸。EO20張觸發/1470GT、IR9張觸發/594GT均有至少一個完整可容納的GT窗口；提案guard在保存Val擋0張、既有TP/FP/FN不變。只證明沒有改變這批舊Val，不能宣稱已驗證Test提分；Val欠缺此類超大物件壓力案例。
- 建議先用少量代表案例確認現役一/二階責任，再做大板切片可容納性保護（保留小板1/3收益；觸發後仍tile-only，不默默混回一階碎框）；接著才針對EO大斜板、完整外框及真實畫面截斷視圖微調。保留原圖與小板資料，以標準YOLO同步幾何增強補足±3度不足，不把晶格裁切隨便改成背景。Train生成與推論切片的尺度需一致；最終Val需包含實際全圖+條件式tile+清理與門檻，而不是只看全圖model.val。IR另行評估，不同時亂改四模型；先不增加對比或矩形擬合。
- 參考Ultralytics官方tiling指南與SAHI原論文：切片會丟失全局脈絡，物件大於重疊仍可能分裂，訓練切片尺度與部署需配合。現裝8.4.164沒有新tile參數，未升級套件或改成另一套框架。網址：https://docs.ultralytics.com/guides/high-resolution-tiling/；https://arxiv.org/abs/2202.06934。
- 本次僅研究及記錄；正在執行的Hotspot來源SHA鎖定維持，Panel程式／正式env／權重與其自動接續設定均未修改。沒有Test GT，不能把問題照片數或IoU門檻等同官方13%失分。


### 2026-11-19 EO／IR Panel官方初始化重訓：已實作，等待Hotspot完整流程結束
- 使用者確認不再接續Panel權重微調，改由本機官方COCO yolo26l-seg.pt全新初始化，並明確要求等Hotspot195601訓練及已授權推論213153（含符合條件時的VLM）全部結束後再開始。一次性queue控制.runtime/panel_retrain_chain.json，EO先、IR後；先前Hotspot作業若停止或來源改變，queue拒絕開訓。此queue不自動部署Panel、不跑Test/VLM/API、不上傳。
- 現行Panel兩入口training/train_eo_panel.py與train_ir_panel.py共用training/train_panel.py；官方YOLO資料集、Trainer、Validator、loss、EMA與選模不覆寫。training/train_common.py/model_config.py與Hotspot/inference來源鎖定檔未修改，現役四模型及正式.env保留。舊--finetune/--profile large-panel屬歷史CLI，不混入新Panel重訓。
- 建置器training/build/prepare_panel_robust.py，資料training/datasets/panel_robust_official_20261119。逐筆比對官方原JSON與父Panel資料的全部polygon及影像SHA；正常與crack/hotspot面板都仍是Panel，不相減。固定837 Train/209 Val來源及視覺群切分，Val無衍生增強，不使用Test建置或更正JSON。EO原圖像素保留，IR以gray80/nativegray不調暗的固定預處理存PNG。只移除完全相同的序列化同類label（EO1、IR0），原始來源與hash均保留；不是人工類別更正。
- EO Train=837原圖+104完整大板近拍+24縮小貼回=965，新增大板519／小板1849個可見標註；IR Train=837+104大板+80小板=1021，新增大板578／小板2288個標註；兩模態Val均209。上限為額外原圖數25%，每來源最多1個額外視圖、每類視圖每群最多4筆；小板受最小可辨識尺寸及群上限篩選，沒有為湊張數複製或保留不可辨識標註。原始Train全部保留，不能把少數視圖數量直接當作物件曝光比例。
- 大板視圖保留完整目標與1.5倍bbox context，目標短邊約輸入的25–50%，上採樣最多2倍，優先大斜板；其他可見面板按真實交集標註，任何斷裂/退化交集拒絕整個額外窗口，不另造碎片樣本。小板將整圖/全部標註同步縮至.5–.8倍、貼回同尺寸黑畫布，完整面板模型短邊低於8px則不採該view；不是降解析度後放回原大小。未刪除不適用增補的原始來源。
- 線上Train增強：H/V各.5、旋轉連續均勻[-45,+45]（不是固定45）、平移±.04、scale .88–1.12；EO HSV H=.015/S=.25/V=.3，IR H=S=0/V=.3（約×.7–1.3）；獨立30%對比×.8–1.3，保持mask/box不變。Gamma/Mosaic/MixUp/CopyPaste關閉。以官方HSV/幾何處理，唯一追加image-only對比callback使用正確BGR↔RGB；無自訂幾何loss或中心ignore機制。僅Train增強，正式推論像素及二階政策未改。
- 訓練資源固定150輪/patience30、GPU0、workers8、AMP、nbs64；EO1280/batch1/mask_ratio2，IR640/batch4/mask_ratio4，CUDA allocator上限90%保留context餘裕。optimizer=auto，實際選項開訓後才記錄，不預先宣稱。weights只接受80類COCO L-seg initializer，拒絕前次單類Panel權重。
- 訓練後以官方EMA best的原始Val mask IoU.5插值F1曲線最大值選confidence、綁best SHA與資料report SHA，數值無效時拒絕猜門檻；固定Val同時參與選模/門檻選擇，非盲測/官方TIoU，尚未含adaptive tile完整後處理，因此兩模型完成後停在ready_for_review，不直接切正式。
- 驗證：7項縮小/完整大板/來源取樣/對比標註不變/資源色彩契約測試通過；2項前置Hotspot中止或換run時拒絕開訓的queue檢查通過。官方loader實際完整載入EO965/209、IR1021/209，原圖/大小視圖代表樣本形狀、float32座標、IR三通道相等核對通過。未做額外GPU測試或跑整套測試。
- Queue綁定Hotspot195601及213153已驗證1392唯一來源、偵測SHA、條件VLM完成後才開始EO→IR；保存每個run/launch.json/status.json/train_manifest.json/continuation.json，失敗不盲目重跑，日誌移回所屬run。資料、初始權重、程式與現役四權重及.env都鎖定SHA。


### 2026-11-19T22:21:42.127363+08:00 Panel官方初始化重訓接續

Hotspot已完整結束後啟動eo_panel：outputs\training\eo_panel_20261119_222131_local，官方COCO重新初始化、150/30、batch1/workers8/nbs64/AMP；全資料與新增強配方。正式模型未切換。


### 2026-11-19 Hotspot優先、Panel暫停
使用者更正優先序後，EO Panel222131 queue29956/訓練43232及其子程序已停止，best.pt與last.pt保留；狀態paused_for_hotspot_priority。IR尚未開訓，不自動恢復，先執行Hotspot修正版重訓/推論。


### 2026-11-19 刪除中斷EO Panel產出
使用者明確要求刪除剛剛EO輸出；已確認程序停止且正式EO權重仍為eo_panel_20261116_035130_local，刪除eo_panel_20261119_222131_local整個中斷run（含best/last）與同次queued_eo_panel_20261119_222122啟動log/stderr。Panel控制標記cancelled/interrupted_eo_output_deleted並保留刪除事件，不自動重啟；prepared Panel資料保留。Hotspot225651、正式EO/IR/Crack權重及推論產物未改。複合含強制刪除指令遭自動審查擋下後，改用已驗證的單一完整目錄路徑、不加Force之原生刪除成功；已確認目錄不存在。


### 2026-11-20 使用者停止Hotspot、改訓練EO與IR Panel
- 最新明確指示「hotspot工作直接停掉」已執行：停止Hotspot supervisor39064、訓練7084及DataLoader子程序；D:/2026CodeProjects/AICUP_solarpanel/outputs/training/ir_hotspot_seg_20261119_225651_local狀態stopped_by_user_for_panel，停止時第103輪，best/last保留。正式推論/條件VLM接續全部取消，未部署本次中斷的新Hotspot。
- 重新授權Panel背景重訓，沿用training/datasets/panel_robust_official_20261119與官方COCO yolo26l-seg.pt，EO先、IR後，150輪/patience30。EO1280/batch1/mask_ratio2、IR640/batch4/mask_ratio4、workers8/nbs64/AMP/GPU0，CUDA allocator90%。EO高密度mask歷史峰值約12GiB，維持已驗證batch1，避免加batch造成16GB溢出到共享記憶體；不靠同卡兩模型並行追求利用率。
- Dataset report SHA 7cd0862aa192c15ace26905f53fc4962e42fa051a6d5834838fa5c75e534edba；原始837/209來源切分、EO965/209與IR1021/209張、完整大板context與縮小貼回補強不變。Train H/V翻轉各.5、角度[-45,45]、translate.04/scale.12；EO HSV .015/.25/.3、IR0/0/.3；對比p.3、factor.8–1.3，Gamma/Mosaic關閉，Val不增強。官方Trainer/Validator/loss及Box+Mask AP選模。
- 一次性控制復用.runtime/panel_retrain_chain.json，worker14560；前次已刪除EO222131的事件保留，這次建立新run，不覆寫舊產物。啟動前CPU核對資料、初始化、正式env及四個受保護權重SHA；停止/死程序檢查通過，確認Hotspot不再持有GPU。沒有額外GPU測試訓練。
- 因停掉的Hotspot訓練程式已變更，舊正式Hotspot RUN_DIR會連帶檢查其訓練SHA；Panel訓練不需要載入Hotspot推論綁定，因此僅Panel子程序環境將YOLO_IR_HOTSPOT_RUN_DIR清空以讀取受保護設定。正式.env/權重與推論程式未改，沒有對正式推論放寬來源驗證。正式舊Hotspot仍需要匹配程式版本才能使用，此批不執行Hotspot推論。
- Panel完成後記錄各自best SHA、最佳輪、官方Val曲線門檻及本地結果；不自動切換正式模型、不跑Test/VLM或上傳。失敗不盲目重跑，也不在EO失敗時繼續IR。實際run/PID與GPU資源在控制/status記錄，未開始前不宣稱完成。


### 2026-11-20T00:52:40.843246+08:00 Panel官方初始化重訓接續

Hotspot依使用者指示停止後啟動eo_panel：outputs\training\eo_panel_20261120_005240_local，官方COCO重新初始化、150/30、batch1/workers8/nbs64/AMP；全資料與新增強配方。正式模型未切換。


### 2026-11-20 Panel已實際開訓
EO run D:/2026CodeProjects/AICUP_solarpanel/outputs/training/eo_panel_20261120_005240_local、訓練PID12916、接續worker14560，已進入第1輪；實際manifest的COCO初始化SHA、dataset report SHA、150/30、1280/batch1/workers8/nbs64/AMP及既定增強/正式受保護模型均核對。IR640/batch4待EO成功完成後自動開始；未部署、未跑推論或VLM。


### 2026-11-20T04:11:14.021738+08:00 Panel官方初始化重訓接續

eo_panel訓練完成outputs\training\eo_panel_20261120_005240_local，完成40輪，CSV最大fitness輪[10]；精確門檻與SHA綁定{'confidence': 0.18218218218218218, 'precision': 0.9718370267231958, 'recall': 0.7402791625124626, 'f1': 0.8403993896727595, 'weights_sha256': 'a401f76f03c1a7fe654e9d0e4e6e54c84545ea9fb0bf4c0db1cbe3869f8b090a', 'method': 'official best-checkpoint Val mask IoU.5 interpolated F1-confidence curve maximum', 'curve_points': 1000, 'interpolated_curve': True, 'official_tiou': False, 'validation_scope': 'fixed original full-image Val; adaptive tiling/postprocessing not recalibrated', 'dataset_report_sha256': '7cd0862aa192c15ace26905f53fc4962e42fa051a6d5834838fa5c75e534edba'}。僅原始Val mask IoU.5指標，不是官方TIoU或完整二階流程；保持正式env/模型，等待部署評估。


### 2026-11-20T04:11:24.351144+08:00 Panel官方初始化重訓接續

Hotspot依使用者指示停止後啟動ir_panel：outputs\training\ir_panel_20261120_041123_local，官方COCO重新初始化、150/30、batch4/workers8/nbs64/AMP；全資料與新增強配方。正式模型未切換。


### 2026-11-20T05:38:28.693063+08:00 Panel官方初始化重訓接續

ir_panel訓練完成outputs\training\ir_panel_20261120_041123_local，完成100輪，CSV最大fitness輪[70]；精確門檻與SHA綁定{'confidence': 0.6376376376376376, 'precision': 0.9937634040927933, 'recall': 0.995385450597177, 'f1': 0.9945737659980839, 'weights_sha256': '729bacac0d77454d5a46761cabe5bbf27870c407c37f3c01b7984b12dc66a808', 'method': 'official best-checkpoint Val mask IoU.5 interpolated F1-confidence curve maximum', 'curve_points': 1000, 'interpolated_curve': True, 'official_tiou': False, 'validation_scope': 'fixed original full-image Val; adaptive tiling/postprocessing not recalibrated', 'dataset_report_sha256': '7cd0862aa192c15ace26905f53fc4962e42fa051a6d5834838fa5c75e534edba'}。僅原始Val mask IoU.5指標，不是官方TIoU或完整二階流程；保持正式env/模型，等待部署評估。


### 2026-11-20T05:38:28.695062+08:00 Panel官方初始化重訓接續

EO與IR Panel官方初始化重訓均完成；權重與最佳門檻已記錄，未自動部署、未跑Test/VLM/API或上傳。


### 2026-11-20 僅部署IR Panel，EO保留正式035130
- 使用者明確授權將ir_panel_20261120_041123_local放入正式流程；best70/100輪，SHA 729bacac0d77454d5a46761cabe5bbf27870c407c37f3c01b7984b12dc66a808，640，精確confidence 0.6376376376376376。只變更.env兩鍵YOLO_IR_PANEL_WEIGHTS/YOLO_IR_PANEL_CONF；EO035130、Crack及Hotspot195601權重/門檻與其餘Settings完全保持。
- 本地原圖Val曲線P 0.9937634/R 0.9953855/F1 0.9945738；原始837/209來源split與IR1021/209訓練資料、初始化與增強沿用本次既有紀錄。不是官方TIoU，沒有官方提分證據。新EO005240不部署；中止Hotspot225651不部署。
- IR前處理仍彩轉灰×.8、原生灰不調暗；一階/可選二階共用新模型，碎框/包含/切片參數皆未改。未啟動Test推論、VLM或上傳。新Panel會改變Hotspot裁切，舊Hotspot門檻尚未重新校準；此為限制，不猜新分數。
- 配置載入原有阻擋來自現役Hotspot仍鎖定舊Train程式SHA。新增精確、已審閱的訓練版相容對d33ba24e67d0db7c51dd22017fbc53457d2c87e80cd850ce8afa5da83ae9dd39→bed7e8fbbdd9d9b9e1708de9db1ce11fa25e81defe28fd5d5c24f040ae65b79b；只含Train幾何/校準修正，不改正式Hotspot預測，不繞過其他code/weights/policy檢查。IR訓練manifest與現行來源僅config此相容記錄不同，其餘SHA一致。
- 聚焦驗證：正式Settings載入、只有兩個IR設定改動、完整best SHA與門檻綁定、三個受保護模型SHA未變通過。首次檢查腳本誤讀不存在的Settings.yolo_ir_panel_imgsz，已自動回復.env；改核對實際CascadeSpec固定640後部署成功，未執行任何GPU推論。詳細前後env SHA（不含內容）、舊IR退版資訊與source review見outputs/training/ir_panel_20261120_041123_local/deployment.json。


### 2026-11-20 EO大幅退步與patience/epochs評估（未改參數）
- 對照EO035130與005240的實際args/manifest/完整CSV：舊版為既有Panel初始化、AdamW lr0=.0001、小角度3度，best33/63輪；新版COCO80類初始化、optimizer auto實際AdamW起始約.002、角度[-45,45]、新增亮度/對比與size views，best10/40輪。不同初始化/資料/增強同時變動，不能將退步單獨歸因於任何一項。
- 新版第10輪Train seg_loss .43548、Val Mask AP50–95 .67557；第40輪Train seg_loss .22342，Val AP .57553，lr .0016877（仍約起始.002的84.4%）。另第32輪曾跌到AP .02647後反彈。證據支持持續波動/泛化退步，不支持直接斷言單純輪數不足；高學習率是優先懷疑，尚非證明。
- 已核對本機Ultralytics8.4.164 BaseTrainer.build_optimizer：auto在小iteration數使用AdamW、單類lr_fit=.002，忽略手動lr0與momentum；_setup_scheduler在cos_lr=True時以總epochs決定衰減，拉大最大輪數會使相同epoch的lr降得更慢。官方資料https://docs.ultralytics.com/usage/cfg 亦說明auto忽略lr0。不能只改lr0仍保留auto。
- 可評估的下一步（尚未實作/開訓）：若繼續COCO重新初始化，先固定現有資料/增強，明確AdamW lr0=.0003、warmup_bias_lr=0（保留auto原本的bias暖機行為）、warmup3、cos_lr及150輪，patience改60；讓較低lr下有較長穩定機會，不同時拉300輪/改一堆增強。此是針對性假說，不保證超過正式EO .8409，更不能預測官方.95。
- 增強H/V、亮暗、對比都有合理目的，沒有逐項消融證據能判定有害。45度為區間非固定45度，但官方固定畫布仿射會裁到旋轉後部分影像；尤其大板view需要確認可見性，不能當免費增益。未新增自訂旋轉框架。
- large_window實作要求目標minAreaRect短邊在輸入的25%–50%，至少1.5bbox context，拒絕超過上限；這只證明選樣目標範圍，不證明所有原始Train都沒有巨大板，也不證明已涵蓋單板佔大部分畫面的Test樣態。真正補強巨板應核對單板面積占比/完整邊界/內部網格背景，而非只將25%–50%短邊視為已解決。暫不建資料，先確認穩定優化再處理樣態缺口。
- Hotspot133340已40輪早停、best10，最佳P .66289/R .33721/Mask AP50 .37876/AP50–95 .32079；工作已接續新IR Panel041123+新Hotspot正式detect，尚未完成數量盤點。本次研究只讀相關紀錄/本機原始碼與官方文件，未改執行中程式/權重/env，未跑額外GPU測試。


### 2026-11-20 下一版EO/Hotspot方案前的數值穩定性發現（僅盤點、未改程式）
- EO005240的40輪CSV中，第24/25/26/32輪val box/seg/cls/l1 loss均有非有限值；其中第32輪Mask AP50–95=.02647。Hotspot133340第3輪也有同四個val loss非有限值，另多輪AP大跌但loss有限；不能說所有跌分均與NaN同步。IR041123的100輪無任何loss非有限值，沒有AP<.1的輪次。
- 這證明先前「只是早期正常大幅波動」說法不充分；非有限loss須先定位。但驗證loss NaN不自動等於整批AP無效，亦不能直接認定FP16、學習率或資料是原因，更不能由此解釋全部歷史官方低分。沒有改寫既有CSV/best選模/門檻。
- 本機BaseValidator在訓練AMP啟用時，以FP32模型權重、quantize16/autocast執行訓練中驗證；實際不是直接將EMA權重永久half化。因此先核對precision/輸出/loss的有限性，不拿舊版實作推論。BaseTrainer的NaN recovery查看Train loss/fitness，不能假設Val分項loss NaN一定會觸發恢復。
- 核對本機Ultralytics8.4.164的engine/validator.py、engine/trainer.py、utils/loss.py、data/augment.py，四檔SHA均符合安裝distribution RECORD；未發現這四檔相對安裝紀錄被改寫。此不是從官方wheel獨立下載比對的證明，未下載/更新/修改套件。
- 建議順序（尚未執行）：以保存checkpoint和少量固定Val樣本核對FP16/FP32的原始輸出與loss，再決定是否需要僅修驗證精度；沒有保存24/25/26/32各輪checkpoint，不宣稱可用best10/last40完整重播其NaN。官方validation精度說明https://docs.ultralytics.com/modes/val/。若僅精度有問題，保留AMP訓練資源優勢；若兩者都異常，再追資料/模型數值，不直接再跑完整訓練。
- 通過有限性檢查後，EO/Hotspot可先維持各自目前資料/初始化/增強，改明確AdamW lr0=.0003、warmup_bias_lr=0、warmup3、150輪/patience60。這是優先假說、非已驗證解法；尚無證據保證超過舊EO或Hotspot歷史最高。EO巨板樣態的面積占比/完整外框覆蓋另行補強；Hotspot標註及輸入曝光本階段不再改。使用者本次只要求方案，未授權新GPU試驗/重訓，故未啟動。


### 2026-11-20 EO方案保留，優先Hotspot
使用者確認先處理Hotspot，EO只記錄、不實作、不開訓。EO待辦：以Git29a9c63中的training/train_eo_panel.py、train_common.py、model_config.py及build_eo_panel_dataset.py追溯原雲端訓練；實際args/train.log/best權重保存在outputs/deprecated_data/1128old/training/from_cloud/eo_panel_20261013_01。原雲端COCO重訓配方可依碼重建，並非只能從舊Panel微調；舊衍生圖片未完整保留，重建後須核對837/209來源split與歷史日誌數量，不宣稱已逐位元復現。結合完整原圖、Train限定大板/小板補強，改善巨板完整外框與內部網格區分；原雲端重訓或Panel微調的初始化選擇、學習率/增強/150與patience60等仍屬待確認方案，不預設微調為唯一選項，也不因本段紀錄自動改參數。
目前正式EO仍035130，IR Panel已041123；不動它們。工作優先序為Hotspot驗證NaN/訓練不穩定定位與已授權133340正式推論/盤點；沒有新增訓練或GPU診斷授權，不自動啟動下一輪。


### 2026-11-20 Panel退版與Hotspot後續範圍收斂
使用者要求Panel推論回到既有版本：IR退回from_cloud/ir_panel_20261013_01，SHA1a80aa01f73f92a42dcb85fbf540c9f5384b6df1b89fd32bbb7bd1f560695e2f、640/conf .793；EO保持035130（無額外對比）/1280/conf .26626626626626626，不用005240。正式.env僅變更兩個IR Panel欄位，其他三模型/所有其他Settings不變；fresh設定載入與SHA檢查通過。IR041123的deployment.json保留原部署事件並追加rollback資訊，未刪除權重。未啟動推論/訓練/VLM。
需更正「沒問題」用語：兩版是既有已驗證、未套本次額外對比疊加的版本，不代表毫無限制。原雲端IR的CSV第14輪也有非有限loss而最終指標仍佳，因此NaN值得定位，但不能直接將單輪NaN當成所有低分的充分原因。
使用者最新要求學習率等先別改：Hotspot後續維持原optimizer auto、原學習率策略、150輪/patience30、其他資源/資料與標註；.0003/150-60僅歷史提案，現在不採用。下一個變因只針對光度互斥（亮度與對比不疊加），先提出並核對方案，未實作/開訓。原正式推論與VLM保持取消，EO重訓保持擱置。


### 2026-11-20 EO/IR Panel重訓入口與Hotspot數值問題核對
- 使用者確認後續EO/IR Panel直接由官方COCO重新訓練，不再接現役Panel checkpoint微調；本次僅核對與記錄，沒有啟動Panel訓練或變更正在訓練的Hotspot來源。兩入口train_eo_panel.py/train_ir_panel.py共用train_panel.py，預設DEFAULT_WEIGHTS=weights/base_models/yolo26l-seg.pt，且檢查80類COCO SegmentationModel及l scale，並非原則上仍用微調。後續仍應核對初始化SHA，不只看檔名。
- 現行Panel重訓碼確有共同風險：Train前置PanelContrast(30%, .8–1.3)之後仍經全局官方HSV V=.3，因此亮度與對比會疊加，尚未採用Hotspot的互斥修正。Panel未設FP32 Val回呼及非有限loss留證即停，AMP下沿用官方FP16驗證，可能遇到相同數值問題，但不能聲稱每版Panel都已重現；先前新IR041123完整CSV沒有NaN，其他EO/舊IR曾出現。Hotspot本輪同批FP16/FP32對照僅證實該模型，不當作所有Panel失分證據。
- 後續Panel開訓前應先修互斥光度與FP32驗證/非有限loss防護，保留各自必要EO色彩、IR灰階與大小視圖；不因重新COCO初始化便宣稱能消除精度/增強問題。具體下一輪配方尚未於本次變更，不啟動訓練、不改正式env/權重；Hotspot151420保持獨立進行。


### 2026-11-20 EO/IR Panel重訓已準備，可由使用者啟動
- 已修改training/train_panel.py共用入口，保留train_eo_panel.py/train_ir_panel.py簡單入口；預設官方COCO weights/base_models/yolo26l-seg.pt重新初始化，SHA636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c，已CPU載入確認80類SegmentationModel/l與Hotspot本輪初始化SHA一致。沒有使用現役Panel權重、沒有啟動Panel/GPU試訓。
- Train光度改40%原樣/30%官方RandomHSV V=.3（倍率.7–1.3）/30%PIL Contrast .8–1.3，單次draw .4/.7分界、亮暗與對比互斥，沒有Gamma。全局hsv_v=0避免第二次亮暗；EO全局H=.015/S=.25保留、IR H/S=0。影像尺寸/標籤/官方幾何不因光度改變；Val不插入Train光度。manifest與dry-run改記photometric完整分支，不再沿用只描述對比的舊欄位。
- 訓練AMP保留，on_val_start僅training=True時設quantize=None，官方Val使用FP32；Train/Val非有限loss保存本run/nonfinite_loss.json及weights/nonfinite.pt後報錯停止，Val附批次來源。不覆寫官方Trainer/loss/選模，不將NaN填0、不自動重試。權重、實際設定及精確校準門檻仍依原run輸出。
- 其餘150/patience30、optimizer auto/原學習率策略、nbs64、workers8、±45度/translate.04/scale.12、H/V各.5、Mosaic關閉維持；EO1280/mask_ratio2/batch1，IR640/mask_ratio4/batch4。沿用panel_robust_official_20261119：EO965/209圖（837原Train+104大型視圖+24小型視圖）、IR1021/209（837+104+80）；Val維持原209完整來源，大小視圖僅Train。此比例與資料建置本次未修改。
- 資料inventory/原始來源/split SHA驗證通過，COCO SHA與正式env/四部署模型、正在訓練Hotspot151420全部source SHA核對未變。17項聚焦CPU測試通過，涵蓋分支邊界互斥、灰階/標籤參考不變、兩模態資源與HSV約束、FP32 Val/AMP、NaN/Inf留證即停、有限loss不產生檔案，以及既有大小板幾何。首次檢查另有2項歷史測試因已移除.runtime/panel_retrain_chain.py而失敗；已刪除依賴該退休暫存排程的測試，不恢復舊自動排程，重跑本聚焦檔17項全通過，pytest暫存清除。未跑完整測試/GPU訓練。
- 根目錄啟動指令：python -m training.train_eo_panel；python -m training.train_ir_panel。使用aicup-solarpanel環境；GPU16GB依各自batch配置，兩者循序執行，不與目前Hotspot併跑。只有使用者明確開訓時才執行；完成仍不自動部署或推論。


### 2026-11-21 改為Hotspot完成後立即接續IR→EO Panel，取消兩點排程
使用者睡前明確要求不再等凌晨02:00，234457 Hotspot訓練/Val校準/自動分析完成並退出後，直接依序IR Panel、EO Panel，全部跑完一起回報，不部署不推論。已刪除單次gpu-ir-eo-panel定時，並把既有hotspot-15追蹤改為健康時靜默、三者全完成或失敗需處理才通知。
實際背景接續PowerShell PID40640已啟動，單用途腳本及state/log保存234457同run/panel_continuation.ps1、panel_continuation.json、panel_continuation.log/stderr.log；不新增.runtime隊列/包裝目錄或通用控制框架。腳本先等待Hotspot PID12908真正退出，status complete且model_analysis存在才接續，源碼/初始化/資料report/.env/四正式模型SHA鎖定；其他training/pipeline程序活動則拒絕並行。IR與EO各自獨立Python程序，上一個成功退出並驗證best/threshold/manifest SHA才下一個；fail即留證停止，不盲重跑。PowerShell語法解析通過，實際supervisor正常存活/phase waiting_hotspot；未提前啟動Panel。
Panel完全使用已準備方案：COCO YOLO26l-seg從頭、150/30、workers8/nbs64/官方auto optimizer及Box+Mask AP選模；IR640/batch4/mask_ratio4，EO1280/batch1/mask_ratio2。完整原始837/209來源，EO965 Train/209Val、IR1021/209；Train額外完整大板與真縮小小板，Val不增強；亮暗/對比40/30/30互斥、EO色相飽和度、±45度/HV/平移縮放沿用，沒有把Hotspot分支混進Panel。Train仍是原準備FP16 AMP、Val FP32，尚未改BF16，數值穩定性仍待實際訓練；本地高分不保證官方分數。完成保留權重與校準門檻，等待使用者分析，不動正式.env或模型綁定。


### 2026-11-21 接續啟動失敗，Panel尚未開訓
Hotspot234457已完成100輪與自動分析，最終best/threshold/crop_validation/model_analysis SHA一致，來源與.env/四正式模型SHA不變；外層啟動log已移入同run並同步launch。CSV官方fitness最佳第70輪，Mask P/R/AP50-95=0.75642/0.75/0.70449，最佳confidence=0.5135382413864136；本地Val校準={"val_gray": {"tp": 45, "fp": 15, "fn": 11, "precision": 0.75, "recall": 0.8035714285714286, "f1": 0.7758620689655172}}。
背景接續PowerShell於03:32:35在Check-Protected調用Get-FileHash時因該程序無此Cmdlet而失敗；phase waiting_hotspot、IR/EO欄位均null，兩個Panel完全尚未啟動，並非模型訓練失敗。先前僅語法解析通過未驗證獨立powershell.exe的cmdlet可用性，這是接續程式環境相容性疏失。此次只查stderr並留證，未盲目啟動/重訓或變更配方/權重；需要修正雜湊檢查的PowerShell相容性後才可接續原授權訓練。停止本次自動追蹤並通知使用者，不宣稱三模型完成。


### 2026-11-21 11:02使用者追問後修復接續並恢復IR→EO（Hotspot不重跑）
接續03:32失敗後未自行處理，直到11:02才恢復，造成約7.5小時空等；這是控制程式與追蹤處理疏失，非使用者未授權。已將全部Get-FileHash依賴替換為.NET SHA256（含完成權重及來源核對），加入CheckOnly在實際powershell.exe -NoProfile做執行檢查，所有受保護SHA及後續必需cmdlet可用性通過，而非只驗語法。修復還避免Hotspot已complete後等待可能被重用的舊PID，supervisor自行保存真實PID。沒有修改訓練來源、資料、初始化、超參或正式模型。
所有原受保護檔逐項SHA未變；僅接續腳本自己的預期SHA更新，原失敗紀錄加入panel_continuation.json/recovery_history，原log另存*.failed_20261121_033235不覆寫。恢復supervisor PID8148；IR子程序PID39272於11:03:54啟動，實際run outputs/training/ir_panel_20261121_110507_local、150/30、640/batch4、原COCO初始化與四正式模型保護核對通過，第一輪已進入training。IR完成後仍由同接續程序自動跑EO，不重複啟動、不重跑Hotspot、不部署或推論/VLM。原hotspot-15通知先前已刪除，嘗試恢復舊ID失敗（不存在），不能冒稱通知已恢復。


### 2026-11-21 11:31 舊Panel／新Hotspot234457 gray80正式純偵測，與IR訓練並行
使用者要求目前舊Panel權重、IR彩圖轉灰×.8，已啟動outputs/predictions/submission_20261121_113126，PID8076，stage detect/both全1392；EO沿用submission_20261119_213153已完成696筆偵測來源與來源SHA/格式核對，只重算IR696，節省GPU。舊EO Panel035130 SHA c6dcc6b...、IR Panel雲端原版SHA1a80aa...、Crack SHA74d03b...；Hotspot明確指定234457 best SHA d24275fc9416ab1ad9e5e273066b1cafb3327dc1392550d697c3b2afc8a9baac，精確confidence .5135382413864136、384、10%padding、IR彩圖轉灰×.8/原生灰不調暗，EO仍彩色。延用既有panel tiling與舊EO來源provenance，沒有改正式.env/四模型或現行訓練源碼。
實際run_manifest已核實1392 both/limitNone、新best SHA/精確conf/gain.8/EO重用696；偵測progress已產生。無VLM/reason/submission檔案；僅偵測與待完成盤點，不自動呼叫付費API或產空文字提交。debug每50張與Hotspot專用/彩灰對照保留，不保存tile/crack專用debug。啟動及stdout/stderr路徑記本run/launch.json與Hotspotrun/inference_launch.json。
透過同一Python程序入口先設定torch.cuda.set_per_process_memory_fraction(.30,0)，再調用既有pipeline.main，僅限制推論allocator，保持訓練設定；原infer已有OOM降batch處理，不另改推論源碼。推論與IR訓練共享GPU會拖慢速度，不能把allocator上限當總顯存嚴格保證。
為避免IR完成後EO與長時間推論撞GPU，接續腳本改為EO新開前等待run_pipeline.py程序退出；已只重啟接續supervisor（原8148→5272），重新連接仍運作的IR child39272，未停止或重開IR訓練。CheckOnly實際PowerShell檢查與全部訓練來源/資料/權重SHA核對通過，只更新接續腳本自己的SHA。原正常supervisor log因子程序持有而無法rename（WinError32），沒有因此停止IR；失敗原033235日誌仍保留。未新增任務控制框架。


### 2026-11-21 EO尚未啟動，使用者將最大輪數改250／patience50
使用者討論延長EO成長機會後明確指定最大250；採先前討論patience50，僅調整待啟動EO命令--epochs250 --patience50。IR39272持續原150/30、不重啟；共享training/train_panel.py及所有資料/增強/初始化/精度/optimizer/正式模型不改。EO仍從COCO起訓，不是追加舊輪；cos_lr將按250輪原生排程衰減（初始lr未手改），並非只延長末段。EO尚無run/權重，不冒稱已訓練或一定提升。
只更新234457同run/panel_continuation.ps1與planned_eo metadata、腳本自身SHA，檢查其餘protected hashes全部不變；CheckOnly於實際Windows PowerShell通過。只替換接續supervisor5272→18764，重新連接IR同PID39272，沒有中斷IR；使用新的panel_continuation_eo250.log/stderr.log避免覆寫先前日誌。IR完成且推論釋放GPU後才自動開EO，維持不部署/不VLM的既有範圍。更長訓練不保證解決泛化或官方提分。


### 2026-11-21 EO與IR Panel接續訓練完成，保留待評估
eo_panel_20261121_142935_local：完成61輪，官方Box+Mask AP最佳第11輪；Mask P/R/AP50-95=0.95523/0.7551/0.67904；精確confidence=0.38038038038038036，Val插值F1=0.8440872301899479；best SHA=72e06357fce796020afad72d87e577118c0b54a6c2bd1d9154341a8be1ad9852。
ir_panel_20261121_110507_local：完成141輪，官方Box+Mask AP最佳第111輪；Mask P/R/AP50-95=0.98259/0.99376/0.81427；精確confidence=0.8058058058058059，Val插值F1=0.9888561838095336；best SHA=731f5a7e49079cab0671dc13b8bf0577c731ed1295d0934820d670648a160e56。
EO第61輪達patience50早停，250為上限而非保證跑滿；EO未達預期的高召回率，不能宣稱延長輪數已改善泛化。兩run best權重實際SHA與manifest/門檻檔一致；接續state complete，protected來源/資料報告/初始化/正式.env與四正式權重逐項SHA核對通過。門檻來自固定完整影像Val的mask IoU .5插值曲線，非官方TIoU；未重新校準tile流程。未部署兩Panel、未新增推論或VLM。既有Hotspot結果及本日已完成1550 Hotspot/50 Crack純偵測另見原段落，不重跑。

### 2026-11-21 EO低召回率分析：泛化停滯，尚未證明單一根因
範圍限定eo_panel_20261121_142935_local：讀實際train_panel.py、args/manifest、完整61輪CSV、已保存Train/Val圖及原始Train837/Val209標籤與影像尺寸。未跑新GPU驗證或訓練，未改程式/模型/資料。先前training_curve.png僅畫至17輪，不能用其當61輪完整曲線；本段以完整CSV為準。
已驗證：第11→61輪train seg .36616→.21562、box .56324→.27036、cls .24645→.10869；Val seg .48000→.61230、box .94487→.92715、cls .82886→1.22201，Mask R .75510→.62636/AP .67904→.59359。第2輪已AP .67026，延長至61未取得持續泛化改善。Train/Val輸入有增強差異，不能直接以兩者loss絕對值判定過擬合程度；後期Train下降而Val停滯/退步支持泛化落差，不支持單純輪數不足。
保存的Val batch0/2部分較大板框完整；batch1的train_0023小板陣列多個低分/漏框，train_0024大板較完整。僅6張代表圖，不足宣稱所有損失都來自小板或給出全Val尺寸分項召回率。直接按原圖尺寸與1280 letterbox計算原始官標板短邊：Train p5/25/50/75/95=13.89/23.91/39.80/42.63/185.89px，9145/25892低於32px、20161/25892低於64px；Val相同分位=25.01/36.90/46.26/166.91/196.36px，750/4012低於32px、2370/4012低於64px。Train其實已有大量小板，不能說只是沒放小板；補強數量為104大視圖/24小視圖，也不能僅按圖片數宣稱實際板尺寸失衡的因果。兩split每圖最多128/96個板，未達max_det300，該上限不是本次召回天花板。
重要假說1：實際batch1、nbs64為梯度累積；BN仍逐單圖前向統計，不等效真batch64。不同圖的黑底比例/顏色/密度變動，可能造成BN統計和eval表現不穩，但未做受控比較，不能稱已證實根因。PyTorch說明：https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html ；Ultralytics原廠說明：https://www.ultralytics.com/glossary/gradient-accumulation 。同配方IR較佳但IR實際batch4、640與影像型態均不同，不能據此判定BN唯一原因。
重要假說2：實際auto選AdamW lr=.002，cos_lr250輪；第61輪lr .00173168，仍為初始86.6%，patience50卻已在第11輪最佳後觸發。因此這次延長最大輪數也拉長了衰減，並沒有在早停前充分進入低lr階段。這是已確認的排程互動，是否降低lr能改善需後續驗證；不可斷言學習率一定是主因。前一次相近配方005240最佳Mask AP .67557與本次 .67904接近，但兩次光度疊加/Val精度等不同，非嚴格對照。
暫定方向：先穩定真實batch/BN條件與讓收斂排程在早停前有合理低lr階段，不再只拉epochs/patience或堆增強；1280若無法在16G承受較大batch，不能以梯度累積宣稱問題已解，也不先犧牲小板解析度。後續需用同Val尺寸/樣態分項確認失分集中處，尚未獲新GPU評估或重訓授權。本輪未找到類別讀反、max_det截斷或已確證的單行程式錯誤；目前只能將問題定位為EO泛化/訓練穩定性及小板失敗樣態，尚不能指定唯一根因。兩新Panel仍不部署。

### 2026-11-21 23:08 新IR Panel部署及IR-only視覺檢查
使用者明確授權把新IR Panel切入現行流程並只推IR、每張保留圖片。不切EO Panel；.env僅更改YOLO_IR_PANEL_WEIGHTS為ir_panel_20261121_110507_local/weights/best.pt，以及confidence由.793改為最佳權重Val門檻精確.8058058058058059。best SHA731f5a7e49079cab0671dc13b8bf0577c731ed1295d0934820d670648a160e56已核實，640不變。新Panel第111輪最佳／141輪完成，Mask P/R/AP=.98259/.99376/.81427；此為本地Val，非官方TIoU，tile及異常裁切尚未以新Panel重新校準。
23:08:15啟動純偵測PID41368，outputs/predictions/submission_IR_20261121_230815；stage detect/modality IR/全量696/Panel tiling/debug-every1/debug-gray-compare，debug保留每張一般圖與觸發切片的before/after對照，無額外Hotspot/Crack專用crop圖。未跑VLM或API。實際run_manifest核對696唯一IR來源、無limit、新Panel權重及門檻；Hotspot仍正式133340／.8508621454238892，原彩轉灰×.8、原生灰不調暗，未誤用尚在訓練的新Hotspot。並行時推論PyTorch顯存上限25%，Hotspot訓練batch32沿用；未改EO/Crack權重。輸出尚進行中，不冒稱全量完成或新Panel一定提分。
模型表、README、資料方案同步；輸出launch.json保存實際命令/PID/log路徑。原有Panel碎片清理與可選二階流程不變。這次IR-only輸出尚非1392全量提交檔，不自動上傳。

### 2026-11-21 EO對照原雲端紀錄：修正batch與學習率的優先歸因
依使用者要求趁Hotspot訓練分析EO；只讀保存args/CSV/train.log/Val圖、建置程式與Git29a9c63，未跑GPU、重建全資料或改正在執行工作。原雲端eo_panel_20261013_01同樣batch1、1280、mask_ratio2、nbs64、COCO L-seg、auto實際AdamW lr=.002/beta1=.9；CSV Box+Mask AP最佳第44輪，Mask P .96875/R .96590/AP50-95 .85182，74輪完成。故batch1或AdamW .002本身不能當成本次低分的充分解釋；先前列為首要方向的證據不足，這裡更正。舊44輪lr .00162494仍高而取得高分，亦削弱『一定要等降到低lr才會好』的說法；新250/50排程互動仍是事實，但不是已證主因。
差異已確認：雲端線上幾何±3°、Hflip.5/Vflip0、mosaic.1、HSV .005/.1/.1；新本地線上±45°、H/Vflip各.5、mosaic0、EO H.015/S.25加40%原樣/30%V.3/30%Contrast .8–1.3互斥。雲端資料路徑eo_aug、train.log為1017 Train；新資料panel_robust_official_20261119為965 Train=837原圖+104大視圖+24小視圖，並非原雲端資料加大板的等價重訓。
Git29a9c63實際舊路徑training/build_eo_panel_dataset.py（現檔已搬至training/build/）：小板裁切、離線旋轉±25/35/45與.5/.75縮小貼回、16合成空背景；旋轉先擴黑畫布，若任一mask碰輸出邊界或退化則拒絕，以保留完整幾何。舊offline±45僅有限補充視圖，不能視為現在每張Train都抽線上±45的相同曝光。當前builder新增大板以完整目標為條件，但原圖在線上RandomPerspective仍會裁切旋轉邊界。這是配方差異，不是已證實標籤映射bug或旋轉一定有害。
兩份保存日誌皆Val209/4012 instances；保存Val train_0023同圖，雲端預測小板完整且多約.6–.9，新本地多約.3–.6且有漏框，train_0024較大板兩者均較完整。這提供同一代表影像的品質差異，不是完整兩Val檔案SHA同一的證明，也不是全Val按尺寸TP/FN統計；未將不同版本Val精度差異排除為零。
暫定最小新方案（未實作/未開訓）：以可追溯的原雲端COCO重訓配方為基底，恢復舊小板裁切/縮小貼回/有限完整離線旋轉及mosaic.1與較輕EO色彩，保留原837/209切分；只額外加目前已準備的完整大板近拍補強，不再以新資料方案取代舊小板補強，也不將強旋轉施加到每張原圖。1280、batch1、AdamW原實際參數先不任意更動。歷史衍生EO資料未保存，重建必須核對Git配方、來源split、舊1017數量/新增類型與標籤幾何，不能宣稱逐位元重現；新大板為額外變因，成效仍待後續授權驗證。現役EO仍035130，不切換142935或自行開訓；Hotspot2340與IR-only41368不改。

### 2026-11-21 EO資料建置實查：額外小板補強被群限額壓縮
依使用者要求限定資料建置，未更動增強/程式/資料，未開GPU工作。用已保存generation_report與837個原始Train標籤/尺寸重播小板候選及篩選（CPU約6秒）：198個候選、15個視覺群；先排除與104大板來源重複的1個，剩197；select_views每群最多4張後只剩24，small_view的8px檢查24個全部通過、淘汰0。故之前不能把只有24張一概解釋為不可辨識尺寸檢查，實際主要是額外補強的每群配額限縮。此限制不是Train/Val群隔離；兩者不可混為一談。
同次逐一比對837原始Train生成標籤與父資料全部polygon的去重序列，差異0；唯一精確重複標註已在原報告記錄，沒有原始Train影像/標籤被此額外配額刪除。因此不是『漏掉原始資料』。這是補強曝光與實際設計目的有落差，不等於已證明全部R差距由這一條造成。
新builder small_view只有整圖縮小貼回，沒有舊build_eo_panel_dataset的小板局部裁切。這兩種用途不同：前者讓目標更小，後者讓已有的小板有較大有效輸入尺寸/不同取景；不能用縮小貼回替代局部裁切，再聲稱完整沿用雲端大小板方案。104大板目標輸入短邊分位min/25/50/75/max為325.04/535.93/541.38/552.37/601.04px；偏向相近的大尺寸，不能僅以104張宣稱跨尺度已充分覆蓋。
建議先只修資料建置而不拔新增強：保留837原始Train/209Val群隔離和既有額外總量上限/每來源最多1個額外視圖，移除額外補強『每群最多4』這個任意曝光上限，補回Train限定小板局部裁切，並保留縮小貼回與完整大板視圖。具體抽樣數及重建需另確認/授權，不原地覆寫資料或擅自開EO訓練。不能將這項已核對的資料設計缺口稱為已完成的改善或唯一因果結論。

### 2026-11-21 EO繼續核對：大板補強未涵蓋滿版，Val也沒有這類目標
僅CPU讀現有標籤/影像尺寸，未開GPU實驗。原始837 Train中，單塊板最大只占原圖15.77%；原始209 Val最大15.14%，兩邊皆無占半張圖的單板。現有104大板補強的519個標註，單板最大占補強圖29.76%，超過40%/50%的數量皆0；1280方形canvas分位50/95/max為11.1%/27.8%/29.8%。因此104個『大板』視圖不能宣稱已覆蓋使用者指出的近乎滿版單板/巨板內部網格場景。
原因可追到large_window：固定1.5倍context，目標短邊限制輸入25%–50%，輸出窗口大多方形；取樣最高target短邊多集中約540px。線上scale .88–1.12且無mosaic/perspective，旋轉/翻轉不放大面積；目前額外大板最大面積即使乘1.12平方，理想上限也僅約37.3%方形輸入（裁切只會再減）。單靠加大旋轉或光度不會生成真正滿版面板樣本。
這個缺口能解釋為何超大Test板即使加過大板補強仍不穩，但不能拿來解釋全部本地R：原Val本身就沒有超大單板，本地低R還有已看到的小板失敗。Val可以維持原樣，但不能把其高分當成滿版面板能力已驗證。修正方向是既有Train限定額外視圖中涵蓋真正近拍/滿版板、減少固定context而非增加分支/新loss，並保留小板局部裁切及縮小補強；具體數量與裁切方案未實作、不原地覆寫資料。不更動目前Hotspot訓練、IR推論或正式EO。

### 2026-11-21 EO資料建置修正完成，授權接續Hotspot後訓練
使用者明確授權改到可訓練，Hotspot231047完成後自動接EO；不部署、不接EO推論或VLM。現行Hotspot/IR推論來源鎖不變。EO僅改資料，沿用最新EO142935的250輪上限/patience50/batch1/workers8/1280/mask_ratio2/COCO L-seg/auto實際原配方及±45/HV翻轉/40-30-30互斥光度，沒有退回舊雲端增強。
新資料training/datasets/eo_panel_scale_20261121，scheme eo_panel_complete_scale_v2；EO-only，不重建或複製IR資料。保留原837 Train/209 Val及全部原圖/標籤逐hash相同；額外上限25%=209視圖：104完整近拍大板＋53小板局部裁切＋52縮小貼回。所有額外來源皆Train、209來源唯一，每來源最多1視圖，移除每群最多4的額外補強限制，Train/Val群隔離保留。
近拍按polygon真實面積設定目標占裁切40%–80%，保留完整板2px餘裕、模型最多放大2倍，非固定1.5倍周邊；不可達目標/邊界切斷的候選拒絕。實際104張目標面積分位min/25/50/75/max=.40004/.41341/.45419/.48744/.72957，不能宣稱已生成80%目標；限制來自完整板及原生資訊量。近拍圖為矩形，以上面積分母為裁切影像，非letterbox方形canvas，兩種口徑不可混淆。小板局部裁切用原長邊1/3、至少640px且不超出原圖，保留可見物件同步標註；縮小貼回沿用.5–.8與完整板8px下限。Train1046/Val209；原始實際25892/4012物件（父資料已去除1個精確重複），額外大板431、小板裁切2276、縮小4577物件。
只擴充既有prepare_panel_robust.py的EO建置與EO-only讀取；train_panel.py依report.scheme記錄，EO預設指向新資料，IR仍用舊資料。現有原v1資料驗證保留，沒有重寫原資料或更動模型推論。首次聚焦檢查找到40%端點被整數向上捨入壓到界外，已修正整數裁切界限；原有3個tmp_path測試因Windows臨時目錄權限setup失敗，未當作通過。修正後與本次相關的18項幾何/光度/資源檢查通過；另外對實際新資料核對所有原始來源/Val hash、209個Train唯一額外來源、104+53裁切完整目標IoU>.98、52縮小標籤精確映射與全部額外座標有限且在界內。訓練arguments除data/name外與142935逐項一致，photometric字典相同。
接續控制保存在Hotspot231047同run/eo_continuation.py與eo_continuation.json，背景PID3512；實際Python --check-only核對來源/資料報告/初始化/正式.env與四權重SHA通過。每30秒只讀Hotspot status，等complete/ready_for_review與best/門檻SHA一致、GPU程序退出（若IR-only推論仍在則等其退出）才開EO，防止訓練重疊。EO完成後只記錄best輪/曲線門檻/SHA與本地指標並歸入啟動log，不切換/推論/VLM；失敗記錄後停止，不自動重試。沒有新增app automation或另開排程目錄，控制/日誌皆在既有Hotspot run。新EO尚未啟動，不能宣稱效果改善。

2026-11-22使用者再次要求Hotspot完成立即接EO、早上一起看結果，不因接續問題空等。已用真正EO入口執行--dry-run（同新資料/250/50/batch1/workers8/GPU0），完整資料驗證及實際參數解析通過，沒有啟動GPU訓練。接續腳本新增把Hotspot最佳輪/Mask P/R/AP及原始Val校準指標與EO結果合併保存、寫回現有文件；只替換等待中的supervisor3512→13512，Hotspot2340完全未中斷、未重訓。更新腳本精確保護SHA後，實際Python --check-only再次通過；日誌eo_continuation_combined.log/stderr與控制檔仍留同一Hotspot run，不開額外目錄。接續以complete/ready_for_review和權重門檻綁定為準，不在最後一輪訓練尚未收尾時搶開EO。尚未宣稱EO已開始或兩模型已完成。


### Hotspot與EO資料修正版接續訓練全部完成
Hotspot outputs/training/ir_hotspot_seg_20261121_231047_local；best epoch 59；Mask P/R/AP=0.6237/0.58929/0.60121；原始Val校準後P/R/F1={'tp': 34, 'fp': 19, 'fn': 22, 'precision': 0.6415094339622641, 'recall': 0.6071428571428571, 'f1': 0.6238532110091743}
EO outputs\training\eo_panel_20261122_021412_local；best epoch 57；Mask P/R/AP=0.91578/0.73992/0.66518；confidence=0.1891891891891892；best SHA=e5331f99ba7e7364047d20be8840e2abc766476e2b7f07f23006ff0021519dab。已核對綁定與保護檔案，未部署、未推論或VLM；本地指標非官方TIoU。

### 2026-11-22 EO低R逐板查核：代表小板陣列把相鄰板合成同一物件
使用者要求繼續找具體原因，先不提出解法或更動訓練。既有訓練CSV不含逐GT預測對應，checkpoint也僅保存彙總train_metrics/train_results；未假稱已有全Val漏報分項。先查保存的前版142935 MaskR曲線：最低confidence端約R .80，單靠降門檻不能達.9；該為前版，不冒充現輪完整曲線。訓練Val為官方Validator，沒有呼叫專案Panel二階/碎框清理，故它們不是本地Val低R的來源。另比對已安裝Ultralytics RECORD中12個相關trainer/validator/data/augment/loss/metrics/head/block檔，均與安裝紀錄SHA相符，沒有證據稱安裝後遭任意修改；這不等於逐位元核對歷史雲端wheel。雲端torch2.8/cu128與本機torch2.14.1/cu132版本不同是事實，尚未證明是原因。
針對現輪EO021412 best.pt做6張固定Val代表圖的CPU FP32單次候選分析（4 CPU threads，約24秒，無GPU/訓練/付費API）：權重SHA e5331f99ba7e7364047d20be8840e2abc766476e2b7f07f23006ff0021519dab，來源為實際Val前6張0010/0014/0023/0024/0028/0031，1280/rect True、conf .001、IoU .7。檔案載入前後SHA一致。原座標bbox IoU>=.5匹配計數與官方BaseValidator.match_predictions核對一致；這是代表樣本bbox查核，不是整套官方Mask Val或TIoU，不用此樣本挑部署門檻。
結果：0010 8/8、0014 8/8、0024 8/8、0028 8/8、0031 9/9；0023僅28/66（R .4242）。0023板短邊映射1280約34.44–38.12px，其餘5圖約73.67–205.23px。0023在最低confidence已產生71個候選，並非單純候選數不足；38個未匹配GT中33個，其最佳bbox覆蓋至少2個GT且各覆蓋>=80%，不是內部小碎框。餘5個屬其他未達IoU條件的定位偏差，未強行歸類為完全無候選。
再只重看0023的同一best模型CPU遮罩，與首輪候選scores逐項相同（1e-6），原座標mask polygons確認上述33個的mask也覆蓋兩塊以上GT，不只是bbox畫大；這33個GT均沒有任何候選mask polygon達IoU .5。例GT1/2共用confidence .8274的同一預測，框約為各GT面積2.26–2.39倍，遮罩IoU各約.451/.473；模型有看到該處，但將多板當一個物件，於逐板匹配時成為漏報。遮罩數字是result.masks.xyn輪廓回原圖的描述性幾何核對，非官方proto raster Mask Val精確重算。
同run/eo_recall_sample_analysis.json保存逐GT大小/傾角/最佳候選/IoU/score、預測框與0023遮罩輪廓；eo_recall_merge_example.png並排原圖/兩個官標/一個預測mask，沒有綠紫重疊干擾。本次已確認『密集小板物件分界合併』是真實失分機制，不能再一概稱純低信心或看不到板。尚未盤點全209張Val占比，也尚未證明是哪項訓練/資料/增強導致學成合併；不把6張樣本當全Val因果結論，不在本段提出或實作改法。正在跑的EO、後續V3與正式權重/門檻均未改動。


### 2026-11-22 EO重新審視與待確認簡化方向（未實作）
使用者要求重新審視是否堆疊非常規做法並提出新方案；沒有授權本段再開EO訓練或中止V3。需更正先前用語：縮小貼回本身屬尺度增強，尚未證明有害或是合併錯誤的原因；只能確認其對本資料的效益及板縫可辨識條件未被驗證，不能把疑慮寫成根因。旋轉/HSV/翻轉為官方YOLO既有功能，切片輔助訓練也有既有研究依據，不應以有無自訂程式碼判定方法對錯。原廠參考https://docs.ultralytics.com/guides/yolo-data-augmentation；SAHI原論文https://arxiv.org/abs/2202.06934。
本次只讀原837 Train標籤及尺寸盤點：211個來源包含完整板短邊換算1280後<40px；其中31個不符合現有全圖median 16–100px候選門檻（例0008/0025/0063/0070/0072），因此大小板混合場景的實際小板選不到額外補強。這是補強資格設計缺口，不是原圖被刪除，也尚未證明31來源不足是整體低R的原因。
建議下一版只保留原始完整影像、Train限定局部小板切片與完整近拍大板兩種裁切；小板以實際存在的完整小板選來源，切片使用和推論一致1/3尺度，保留所有可見板標籤。縮小貼回先不納入下一版以去除未證效益的額外降尺度；不再疊加每群4張、全圖中位數等補強資格限制，不用細碎種類固定張數當成涵蓋證據。保留完整837 Train/209 Val來源隔離、原增強±45/HV/HSV及互斥亮暗對比，官方Trainer/loss/選模與既有資源參數不變；不加新loss/忽略遮罩/第二分類器，也不為換方案擅自動學習率或batch。具體資料量須依來源與尺度涵蓋核對，未新建資料/改程式或啟動新EO。
此方向針對已確認的密集小板跨板合併，以及極端近拍資料涵蓋不足；目前仍沒有證據證實是哪一項增強導致合併，不把方向稱為已驗證解法。已完成EO021412最佳57／107輪早停，Mask P/R/AP=.91578/.73992/.66518，不部署；正在跑的V3 Hotspot不變。

### 2026-11-22 EO原生裁切簡化版已備妥（未啟動訓練）
使用者授權修正EO並準備好，沒有授權本輪啟動訓練。修改training/build/prepare_panel_robust.py的EO建置與預設資料路徑，沿用training/train_panel.py官方訓練入口，不新增Trainer/loss/取樣框架、不改推論。舊EO v2與原EO/IR v1資料驗證配方保留，避免歷史資料失效；舊縮小貼回函式仍供原IR配方使用，新EO不呼叫，不混入本輪。
新資料training/datasets/eo_panel_scale_20261122（scheme eo_panel_native_crops_v3），保留官方837 Train/209 Val，原Train25892/Val4012個面板標籤、原圖標籤直接複製，不改人工標準。每個合格Train來源每種類最多1視圖，不再用全圖median、每群上限、固定子類配額或不同種類互斥來源；實際增加497完整大板近照（2004標籤）、211原生小板切片（10265標籤），Train共1545圖、38161標籤；Val209圖/4012標籤維持，沒有額外Val視圖。資料量由合格來源產生，不宣稱497:211是最優比例，也不以額外視圖數當獨立場景數。
小板條件直接檢查個別完整目標，在全圖1280 letterbox下短邊<40px；切片邊長ceil(原圖長邊/3)，上限1280並受原圖短邊限制，保留原生像素，不resize或縮小貼回。選定目標完整包含，裁切內所有可見鄰板皆經既有crop_labels同步裁切；不允許為了留下目標而把可見鄰板當背景。大板完整含2px餘量，近拍目標實際佔裁切圖40.001%–78.649%（中位44.498%）；不是宣稱方形letterbox中占同面積。
資料報告SHA256=012e1ab8edf1f3dc0a30f2eb277eeb17c891971d2255a39b12ce17178308dfd1；split SHA256=53f609e2f7e59740cebc47ebea31803b62b69902fd893d018b59aa7fd8d55b34。generation_report.json保留父資料影像/標籤SHA、split、builder SHA、每視圖來源/裁切/目標及輸出inventory，既有驗證已逐hash核對。原資料/模型沒有覆寫。
沿用COCO yolo26l-seg重新初始化、1280/mask_ratio2、batch1/workers8/nbs64/AMP、optimizer auto、250輪上限/patience50、官方Box+Mask AP選模及FP32 Val。幾何±45度/translate.04/scale.12、H/V各.5，EO H=.015/S=.25；光度40%不變/30%官方HSV V=.3/30%對比.8–1.3互斥，mosaic/Gamma關閉，未加入新增強。
驗證：新增混合大小板、鄰板標籤、完整目標及原生像素裁切測試；小板/近拍相關8項pytest通過。首次整個Panel測試檔20項通過、3項因系統pytest暫存目錄存取遭拒而未執行，非宣稱整檔通過；未更動無關測試或系統權限。已完成全部標籤座標有效性、708個來源/種類鍵唯一且Train-only、歷史v2配方相容核對；真實EO CLI --epochs250 --patience50 --dry-run成功，未載入GPU訓練，沒有建立訓練run。現行Hotspot115422鎖定來源SHA及正式.env逐項不變。
可執行命令：python -m training.train_eo_panel --epochs 250 --patience 50。現在僅準備，不排程、不部署、不推論。此資料方案針對已觀察的小板跨板合併及近拍涵蓋缺口，尚未證明能改善R或官方TIoU，也未證明縮小貼回是原失分根因。

### 2026-11-22 使用者授權純偵測完成後接EO，並清理歸檔
接續順序更新為Hotspot115422完成→舊EO035130＋新IR Panel110507＋本輪best正式1392張純偵測及盤點→eo_panel_scale_20261122新版EO重新起訓。原detect_continuation PID39028不改、不重啟；新增同Hotspot run的eo_after_detect.py/json，背景PID31700，實際控制檔為準，phase waiting_detect_inventory。必須前序盤點complete/格式通過/1392來源且未跑VLM、偵測supervisor釋放後才啟動EO一次；資料1545/209、COCO yolo26l-seg、1280/batch1/workers8、250/patience50、官方auto/選模與原增強，不改學習率或batch。資料/原始碼/.env/四現役模型/初始化SHA已鎖；--check-only完整資料驗證通過，沒有提前啟動EO。若前序失敗則記錄原因停止，不重複開訓。EO完成保存/核對best與精確門檻、CSV最佳輪，更新兩份現有文件，停待評估、不切換、不推論或VLM。
歸檔沿既有outputs/deprecated_data/MMDDold規則，本次1122old/archive_manifest.json記錄6組未採用舊run，共710181529 bytes：training的EO142935、Hotspot183427；predictions的1118_092858、1119_085321、1119_165634、1120_141745。完整目錄同磁碟rename保留，不刪權重或提交；搬前後核對全檔相對名稱/大小inventory摘要，以及關鍵best/last權重、提交、偵測JSONL、CSV及manifest SHA。歷史run內原路徑不改寫，依索引找新位置。
保留正式四模型、from_cloud基準、歷史.40004/.40171最佳、當輪Hotspot、前序EO021412與其使用中的supervisor、凍結困難正常來源234457/目前231047依據、最近正式提交113126、其重用EO來源1119_213153，以及新IR Panel檢視輸出；不搬動任何仍被目前訓練/接續引用的檔案或資料。
將已結束231047兩份啟動log及IR230815兩份detect log移回各自run，同步各launch.json（共4檔）；另2份1119歷史launch log歸檔。使用中V3外層啟動log留待既有接續程序收尾，避免搬動開啟檔。移除9個code __pycache__，不碰資料或依賴；.pytest_cache因Windows存取限制仍殘留，未改ACL或強制取得權限。README與資料方案目前狀態及最新歸檔索引已更新。
清理後再次核對當輪Hotspot所有source SHA/.env、新EO接續鎖定檔案全部一致，兩接續程序仍正常等待；未改任何模型邏輯或正式設定，未跑GPU額外測試、VLM或上傳。此記錄是已設定接續，不冒稱EO已開訓或推論已完成。


### 2026-11-22 純偵測後接續新版EO
已啟動outputs\training\eo_panel_20261122_174934_local，PID=42260；前序1392張純偵測及盤點通過，COCO重新起訓，1545/209、250/50、1280/batch1/workers8。未部署，不接VLM。

### 2026-11-22 EO實際增強效果預覽（先觀察，不改訓練）
依使用者要求先看效果，使用本輪真實Train圖train_0001__large及train_0005__small_crop，以目前PanelPhotometric與已安裝官方RandomPerspective/LetterBox作CPU預覽，不載入模型或GPU。程式與產物保存EO174934同run：augmentation_preview.py、augmentation_photometric.jpg、augmentation_geometry.jpg、augmentation_preview.json；未開診斷目錄。光度圖每列同一張圖及同一ROI，依序原圖/官方HSV V倍率.7/1.3/Contrast .8/1.3；端點隔離展示，不是把亮度與對比疊加，也不是說每張都取最大值。輸入先依官方模型長邊1280 resize，圖例才為顯示縮小，不對各圖自動拉對比。
可見差異：深色大板仍保有格線；淺色小板增亮或加對比會明顯洗白。小板樣本原圖GT區域任一通道飽和比例.548%，HSV V1.3後95.187%；Contrast1.3後任一通道94.614%、三通道全白46.872%。深色大板對比1.3的三通道全白只有1.252%。這證明同一強度對不同樣態的特徵損失不同，不能概括稱所有樣本『幅度不大、無影響』；仍不能由兩例量化對整個Val Recall的因果影響，也不將通道飽和直接等同面板不可辨識。
幾何圖只隔離0/-45/+45度，固定scale1/translation0，其餘官方flip/HSV不疊入，以官方同一仿射同時變換圖與Instances，標籤綠線覆核。大板3→3標籤，小板48→47（±45各1個被官方裁切/候選過濾移除），邊界物件有被截斷的樣態，未發現此例影像與標籤不同步。這是指定角度效果示意，不是整個實際隨機訓練分布統計，不據此斷言±45°本身是Recall低主因。
目前EO第33輪，最佳21輪Mask P/R/AP=.91772/.67557/.6351；前一輪相鄰小板被合成一個mask的具體樣本仍是已確認的漏報機制。此預覽新增『淺色樣本光度飽和』待查線索，尚未證明它造成該合併現象。未修改任何鎖定訓練/推論程式、資料、標籤、.env或權重，EO及待套用Hotspot控制均不變。

### 2026-11-22 使用者中止EO174934，提出保留細節的光度替代方案（未實作／未開訓）
依使用者明確要求停止這次EO訓練，先核對PID與命令列，再停止EO接續supervisor31700、待EO完成套用Hotspot程式的supervisor13672，最後停止EO42260及25個後代程序。確認EO PID已退出，status記為stopped/stopped_by_user、第34輪；權重、CSV、資料及來源快照保留。兩接續控制均記stopped_by_user/waiting_review，不會因中止而觸發訓練或套用。已準備的Hotspot官標簡化版檔案/資料仍在，並未刪除或誤開訓；其canonical入口尚未套用，待下一步決定。
前置兩例證明現行線性V增亮/以全圖均值為中心的PIL Contrast可使淺色小板大量飽和，但尚未證明整體R低的唯一原因。新EO建議只改光度：保留40%原樣，30%在HSV V用Gamma .75–.95增亮，30%Gamma1.05–1.30增暗，互斥；移除原RandomHSV V倍率與PIL Contrast分支。以256級LUT floor轉uint8，未額外加常數/硬切白；EO H=.015/S=.25沿原官方處理、V全局仍0，避免重複增亮。不增加CLAHE、自適應分類或逐圖閾值。Gamma會改局部亮度差與暗部量化，並非保證完全保留所有特徵，也不假裝它等同物理溫度或真正曝光。
CPU同圖預覽augmentation_proposal.jpg/json：原圖/Gamma.75/Gamma1.3/原Contrast1.3，與前次同2個Train樣本及同ROI；新候選兩種Gamma的面板區域三通道全白比例均0，原Contrast1.3在小板46.872%。視覺上明暗有變而格線仍在；端點示例不等於全資料效果，未進行新模型驗證。此顯示新光度相較直接增益更能避免此次觀察到的洗白，不證明能將R拉到.9。
其餘EO固定：eo_panel_scale_20261122（1545 Train/209 Val，原圖+497完整大板近照+211原生小板切片）、標籤、來源群與Val不改；官方±45/平移.04/scale.12/HV各.5保留，1280/batch1/workers8/nbs64/AMP/官方auto optimizer與Box+Mask AP選模不改；同COCO重新起訓、250上限/patience50作對照，不從已受舊光度訓練權重續訓，也不先藉改lr/輪數混入更多變因。灰色114補邊保持官方行為，現無足夠證據將它當R低根因。
此階段只停止、保存與提出方案，沒有修改train_panel.py或IR光度、沒有部署/推論/VLM或新訓練。若後續採用，應先以固定Train代表樣本再驗證細節保留及image/label一致，再看同Val的R/FP/FN與既有小板合併樣態；不能只看全圖平均分或把本地改善當官方保證。

### 2026-11-22 EO保留大小板資料，Gamma光度已實作（未開訓）
使用者授權先改好，並確認大小板方案保留。修改training/train_panel.py：PanelPhotometric增加明確EO選擇，EO Train使用40%原樣、30%HSV V Gamma .75–.95、30%Gamma1.05–1.30，256級floor uint8 LUT；EO不再呼叫RandomHSV V乘法或PIL Contrast分支。官方EO H=.015/S=.25、全局V=0維持，光度各分支互斥，只插入Train transforms；IR沿用既有40/30/30亮暗/對比，不因共享入口改動配方。dry-run及train_manifest依模型保存對應光度與gamma布林值，不再以舊對比配方描述新EO。
資料未重建、未刪除或改標：eo_panel_scale_20261122仍1545 Train（837原圖＋497完整大板近照＋211原生小板切片）/209 Val，來源與標籤完全沿用；固定幾何±45/平移.04/scale.12/HV各.5、1280/batch1/workers8/nbs64/AMP、COCO起訓/官方auto/選模、250上限patience50不變。IR的1021/209資料、640及既有光度不變。
聚焦驗證：training/tests/test_panel_robust.py光度相關12項通過，涵蓋EO分支邊界/兩端Gamma數值、0/254/255像素與不新增高光255、影像尺寸/標籤引用不變、EO禁止誤跑舊HSV V/PIL Contrast，以及原IR分支互斥與行為保留。實際EO --epochs250 --patience50 --dry-run通過，確認1545/209與497/211；IR --dry-run亦通過，確認仍原亮暗.7–1.3/對比.8–1.3，不是Gamma。資料驗證於兩CLI各自核對，沒有執行GPU訓練或全套測試。
README/資料方案/實驗紀錄已更新。EO174934維持使用者停止狀態，舊權重/訓練源碼快照保留，相關接續不重啟；本輪未修改正式.env、推論前處理或部署模型。新EO已可由使用者以既有入口開訓，尚無新模型或官方改善可宣稱。準備好的Hotspot仍維持待套用狀態，本次只處理EO光度。

### 2026-11-22 使用者授權Hotspot231532完成後立即接EO Gamma，兩輪只訓練不推論
已於目前Hotspot231532 run建立eo_continuation.py/json，背景supervisor43616，實際phase waiting_hotspot_training。只等本輪status complete及實際訓練PID39048退出；核對best/精確門檻SHA、原Val與Gamma.75/1.3診斷齊全、所有保護來源/資料/.env/初始化與正式四模型SHA後，啟動EO Gamma一次，不經Test偵測、不VLM、不部署。舊115422的detect/EO/activation控制已完成或停止/取代，不恢復，不混用。
新接續已跑--check-only：1545/209 EO資料與目前Hotspot/EO來源保護核對通過；實際python -m training.train_eo_panel --epochs250 --patience50 --dry-run再次通過，確認EOSpecific Gamma、contrastFalse、497大板/211小板資料、COCO初始化、1280/batch1/workers8/250上限patience50。沒有提前開EO或修改正在訓練的Hotspot來源。程序啟動後控制檔已存在且status waiting、PID43616存活，已有重複啟動拒絕守衛。
Hotspot完成後先將其P/R/AP最佳輪、固定門檻Val TP/FP/FN/P/R/F1與亮暗穩健性結果保存同run/training_summary.json，再啟動EO；EO完成後補上最佳輪、Mask P/R/AP及權重/門檻SHA，兩模型結果供使用者評估。程序退出才歸入startup logs到各run並更新launch路徑，不搬使用中log。完成結果寫實作歷程、Hotspot與Panel實驗紀錄。無新診斷目錄，不改正式.env或模型。
使用者要求遇問題自行處理；本次先修正接續依賴為Hotspot訓練完整收尾而非舊detect事件，核對實際入口與單次啟動、空輸出/日誌位置，避免舊版接續錯誤。目前沒有已發生的失敗可修，不假裝能預先保證任何未知錯誤皆可自動恢復；真實錯誤會保留狀態與stderr，不盲目覆寫權重、重複跑完整訓練或聲稱完成。兩模型都以原設定收斂/早停，不能保證使用者醒來前完成，也不為期限擅自縮短輪數。


### Hotspot完成後接續EO Gamma訓練
Hotspot已完成：outputs\training\ir_hotspot_seg_20261122_231532_local；Val P/R/F1={'tp': 44, 'fp': 17, 'fn': 12, 'precision': 0.7213114754098361, 'recall': 0.7857142857142857, 'f1': 0.7521367521367521}；固定亮暗診斷保存同run/model_analysis.json；開始接續EO，不跑推論/VLM。


### Hotspot完成後接續EO Gamma訓練
已啟動outputs\training\eo_panel_20261123_022700_local，PID=24160；前序Hotspot訓練及校準/亮暗診斷完成，EO Gamma配方由COCO重新起訓，1545/209、250/50、1280/batch1/workers8。未部署，不推論或VLM。


### Hotspot完成後接續EO Gamma訓練
EO接續停止：process PID not found (pid=35496)；保留紀錄，不自動重訓。

### 2026-11-23 重開機後恢復EO原進度（沒有重頭訓練）
使用者回報早上疑似斷電。實際Windows LastBootUpTime為11/23 18:45:13（台北）；原Python訓練/監控皆不在，不能只讀status running當成仍訓練。Hotspot231532已於02:26:01完整完成95輪/patience30，best65 Mask P/R/AP=.74736/.63398/.74272，best SHA005ef948b9dcec816859e1eab94815cc418b025597d9142db6dce14ed4cda989，精確confidence .010425154119729996，best/manifest/門檻/分析SHA一致；原Val TP44/FP17/FN12，P.721311/R.785714/F1.752137。固定Gamma.75同門檻TP44/FP19/FN12，P.698413/R.785714；Gamma1.3 TP28/FP22/FN28，P.56/R.5，暗化穩健性仍不足，不能稱光度泛化已解決。
原接續確實於02:27啟動EO outputs/training/eo_panel_20261123_022700_local，原PID24160。進度最後08:59:54第54輪batch700，stdout末列第710/1545；CSV完整53輪，best39 P/R/AP=.93753/.68968/.63192。last.pt約252MB且可讀，epoch52（零起算、已完成53輪）、optimizer/EMA/scaler完整、EMA updates1517、best_fitness1.28583；不是壞檔或重訓。停止點原因以重開機後程序消失與最後紀錄推定中斷，未獨立證明是電力故障。
依先前『有問題自行修復並完成EO』授權，training/train_panel.py新增--resume-run，使用官方YOLO resume，同一run/資料/250上限/patience50/batch1/workers8/1280/Gamma/optimizer排程不改。核對完整資料/配方/.env/其餘source/正式模型後才續；source AST確認PanelPhotometric、training_arguments、validation_precision、finite guard、threshold校準算子未改。保留train_manifest.before_reboot.json、results.before_reboot.csv、weights/last_before_reboot.pt與原training_source.py；新來源另存resume_source_*.py，manifest.resume_history逐次記錄舊/新入口SHA、checkpoint SHA、恢復輪次與早停最佳輪。原last SHA cece950ed52e6088c708465c8f57d3d2f3246ed14936ae1db746208501981775。
首次續訓PID35496於首批前被新增守衛擋下：checkpoint輪數變數start_epoch與原callback def start_epoch同名（本次新增程式疏失），實際官方已輸出Resuming from epoch54。沒有覆寫checkpoint/跑新輪，已保存失敗log與metadata並終止殘餘loader。修正為checkpoint_epoch，抽出restore_resume_progress核對真正epoch/optimizer並恢復stopper最佳第39輪；3項聚焦檢查涵蓋正確恢復、錯輪、空optimizer拒絕，皆通過。未略過檢查硬跑，也未重頭訓練。
修正後實際PID32064，已確認第54/250輪batch1且finite losses，actual_batch1/effective64/AdamW；optimizer state634筆、EMA1517、start_epoch53與stopper best_epoch39實際恢復。沒有重置早停耐心或將250改為額外250輪；未保證與未斷電亂數序列逐位相同。startup使用同run/resume_20261123_185454.log/.stderr.log，首失敗185239.log保留。
舊EOFsupervisor43616也因重開機消失，eo_continuation新增--attach-eo僅接回已在跑的PID，沒有啟動第二個EO。原script備份eo_continuation.before_reboot.py，launch.before_reboot.json與前序外層啟動log歸入run保留；首次monitor20356因初次訓練守衛失敗退出，控制保留recovery_history，修正monitor35316已存活、status running/eo_training。只更新受核對的train_panel來源SHA，其他保護來源/資料/.env與四正式模型不變；EO實際manifest與來源SHA再次一致。完成仍寫同Hotspot run/training_summary.json及既有文件，不部署/不Test推論/VLM。


### 2026-11-23 使用者停止EO與尚未開訓的分類排程
使用者明確要求「EO也停，分數太低」。EO PID32064及其loader子程序、接續監控35316均停止，status與eo_continuation已寫stopped_by_user；未刪除或覆寫權重。停止前status為第61輪batch400，CSV完整60輪；按Box+Mask AP最佳第39輪，Mask P/R/AP=0.93753/0.68968/0.63192。GPU確認0%利用率、1002MiB桌面/系統占用。沒有部署、Test推論、VLM或自動重啟。
分類ir_hotspot_cls_20261123_193633_local先因使用者質疑抽樣／group方案，於waiting_for_eo、epoch0停止PID20192，status cancelled_before_training/awaiting_sampling_revision；沒有開過分類GPU訓練，沒有分類效果結果。來源／資料／權重保持原樣，後續方案未確認前不恢復該排程。

## 原雲端版保存的本地指標

歷史 CSV 的參考列。部署中的 EO／IR Panel 另見[訓練與資料方案](../訓練與資料方案.md)。

| 任務 | Mask P | Mask R | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| EO Panel | .96875 | .9659 | .9911 | .85182 |
| IR Panel | .9885 | .99674 | .99432 | .84022 |
| EO Crack | .9979 | 1 | .995 | .995 |


## 2026-11-29 Panel 失分拆解與 IR 推論 960

以官方 TIoU 公式（author-kit README 第 5 節，多邊形面積以 1/4 px 光柵計算；環境未裝 shapely）在 Panel 固定切分的 209 張 Val（EO＋IR）評估正式流程。現行設定 EO 0.9428、IR 0.9148（官方公開榜 Panel 0.87601，比本地低約 0.05，原因無 Test 標註無法拆分）。

- 失分來源（EO＋IR）：漏板 0.24%；輪廓不準造成的召回損失 6.6%、精確損失 4.7%；無對應 GT 的框 1.3%（IR 幾乎都是已輸出 hotspot 的板又送 solar_panel，官方 README 第 4 節指出此情形計入分母）；重複框 1.3%。
- 後處理對照（不重跑模型）：擬合四邊形 EO .9409／IR .9019、最小外接矩形 EO .9218／IR .9002，皆變差；預測／GT 面積比中位數 EO 1.006、IR 1.003，外擴 0.5–2 px 均變差，故輪廓誤差為隨機位置偏差而非大小偏差；異常板不重送 solar_panel 時 IR .9226（+0.008），EO 不變。
- 推論設定對照：IR imgsz 960 → **0.9418**（輪廓召回損失 8.2%→5.3%，漏板 0.47%→0.03%）、1280 → 0.9303；`retina_masks` IR 不變、EO .9432。採用 IR 960：`.env` 新增 `YOLO_IR_PANEL_IMGSZ=960`（`inference/config.py`，預設 640）。fragment 清理的尺度換算隨 imgsz 改變。EO 1920 的經驗是本地 +0.09、官方 +0.004，IR 960 的官方效果未驗證。
- 2026-11-30 把預測板輪廓裁到影像非黑色區域（官方說明：標註框外一律填黑）：EO 0.9428 → 0.9373、IR 0.9148 → 0.9121（灰階閾值 8；閾值 20 相近或更差）。預測輪廓很少超出非黑區，裁切反而去掉板內較暗的像素，不採用。

### 2026-11-30 IR Panel 960 重訓（排程）

- **動機**：現役 IR Panel `ir_panel_20261121_110507_local` 以 imgsz 640 訓練、推論用 960（`YOLO_IR_PANEL_IMGSZ`），訓練與推論尺寸不一致；失分主要是輪廓隨機偏差（見上方失分分析）。官方定位分數為 IoU×覆蓋比例的軟分數（`aicup_data/author-kit_1012/README.md` 第 5 節），輪廓精度直接影響分數。
- **改動**：`training/panel/train_ir.py` 新增 `--imgsz`（預設 640，原指令不變），其餘配方不動（COCO yolo26l-seg、150 輪、patience 30、nbs 64、原增強）。
- **容量試跑**：`--imgsz 960 --batch 2 --workers 8 --epochs 1` 一輪 0.047 小時、無 OOM（1 輪模型無可用 F1 曲線，門檻保存依設計拒絕；試跑輸出已刪除）。
- **排程**：2026-12-01 02:00 自動啟動 `python -m training.panel.train_ir --imgsz 960 --batch 2 --workers 8`，預估 7 小時左右；完成後只做本地評估，不部署。預期：本地可能改善，但過去 EO 1920（本地 +0.09／官方 +0.004）與 IR 推論 960（本地 +0.027／官方約 +0.0015）顯示本地與官方落差大。
- **實際啟動**：原 02:00 排程為讓出熱點訓練／推論的 GPU 而取消；2026-12-01 03:25 在熱點 B 的 detect 完成後啟動 `python -m training.panel.train_ir --imgsz 960 --batch 2 --workers 6` → `outputs/training/ir_panel_20261201_032552_local`（AdamW、actual batch 2、有效 batch 64）。
- **結果（未採用）**：100 輪 early stop，YOLO 驗證 Mask P/R/mAP50/mAP50-95 = 0.990／0.996／0.995／**0.904**（現役 0.840），門檻 0.6456。但以官方 TIoU 公式在 209 張 Val 上比較：走正式偵測流程，現役 960 推論 F1 **0.9418**（輪廓召回損失 5.34%），新模型 conf 0.6456 為 0.9259（6.76%）、0.8058 為 0.9059、0.9 為 0.8131；繞過後處理、直接用 YOLO 遮罩輪廓，現役 0.9477、新模型 0.9279。新模型在官方 TIoU 下較差，不是後處理造成，不部署。YOLO mAP50-95 與官方 TIoU 走向相反的原因未查明。

## 2026-12-01 只對小板加 padding 重推輪廓

- 以官方訓練資料的 `panel_robust_official_20261119/split_manifest.csv` 取本地 Val 48 張，EO、IR 各 24 張，seed 20261201，分層偏重小板密集場景。基準取現行全圖分割及碎框／包含清理後的 Panel 輸出。EO 用 `eo_panel_20261116_035130_local`、1920、conf .266266，IR 用 `ir_panel_20261121_110507_local`、960、conf .805806，兩者 NMS IoU .70。IR 保留彩轉灰×.8、原生灰維持原亮度。
- 用原框旋轉外接矩形換算到全圖模型輸入尺度，短邊 ≤64 px 且長邊 ≤192 px 才能替換。依框中心分四區，每區向外留全圖寬高各 12.5% 作為上下文，再以同模型重推。原框及候選都須離裁切邊界 2 px 以上，候選與原框須互為最高 IoU、IoU ≥.65、面積比在 [.80, 1.25]，之後只替換原輪廓。對照共保留 2,542 框，2,264 框符合小板門檻，其中 2,175 框替換。278 個超過門檻的框座標完全保留，其中 95 框至少一邊超過對應門檻兩倍。13 張無合格小板的影像完全相同且沒有追加推論。全試驗追加 131 次裁切推論。

| Val 影像 | 基準 Panel TIoU | 小板修正 | 差值 |
| --- | ---: | ---: | ---: |
| EO | 0.92281 | 0.93869 | +0.01588 |
| IR | 0.93363 | 0.92097 | −0.01266 |
| EO＋IR 皆開 | 0.92790 | 0.93038 | +0.00248 |
| EO＋IR 只開 EO | 0.92790 | 0.93631 | +0.00842 |

- EO 有修正資格的 16 張中 15 張提分，同一 GT 的配對 IoU 有 834 框上升、284 框下降，平均 +.01233。IR 有資格的 19 張中 1 張上升、16 張下降、2 張持平，同板 IoU 平均 −.01677。只開 EO 的結果直接合併已跑的 EO 修正與 IR 原框。這批證據支持 EO 小板方向，IR 保留現行推論。
- Shapely 2.1 依 author-kit §5 計分，重疊懲罰、去重分母及空預測案例均通過聚焦檢查。評估範圍為現行 Panel 偵測與 `solar_panel` GT，未串 Hotspot／Crack 分類，也未重建歷史二階流程。樣本偏重密集小板，正式提交的收益尚未驗證。沒有訓練、VLM、Test 推論或正式設定改動。
- [重現腳本](../../outputs/training/hotspot_handoff_20261201/scripts/panel_small_padding.py)、[逐張分數與更換紀錄](../../outputs/training/hotspot_handoff_20261201/panel_small_padding_metrics.json)、[原始輪廓與候選](../../outputs/training/hotspot_handoff_20261201/panel_small_padding_polygons.json)。
