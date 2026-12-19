# Rollout 分析：Cup Pyramid transfer ACT @500k（從 entry 模型 fine-tune）

**模型：** `cup_pyramid-e1-act-base200v2-sequence-from-entry-v5-150k`（dfhuang 訓練）。從 entry 的 ACT `cup_stacking-e1-act-basicv5_200@140k` fine-tune；資料 `cup_pyramid_base200_sequence`；500k 步，bs 8，固定 lr 1e-5，chunk 100，n_obs 1
**推論：** TE 0.01（`n_action_steps 1`），checkpoint view `dfhuang/.../checkpoints/cup_pyramid-e1-act-base200v2-sequence-from-entry-v5-150k-500k-te0.01`
**評估：** `HCIS-CupPyramid-Eval-InCov-v0`，6 杯，130 s，seed 42，50 eps，slurm 832350（cp18），code `c2c50b4`（dirty）
**逐條分類：** `cup_pyramid-e1-act-transfer500k_failure_classification.csv`（49 條失敗）
**分類腳本：** `cup_pyramid_classify.py`（2026-12-19 修正版）。49 條全部用影片逐條核對過（每條 6 張關鍵畫面，必要時再補抽畫面）
**日期：** 2026-12-19

## 結論

- **500k 實際是 2/50，不是 1/50。** ep015 從 67 s 到結束都是完整、穩定的 6/6 金字塔，夾爪張開，杯子全部直立。它沒有算成功，是因為這次 eval 的 code（`c2c50b4`）還在用舊的底排間距上限 9.5 cm，而 red–yellow 間距是 9.66 cm。`a1c9fc2`（12/18）已經把上限放寬到 13.1 cm。Benny 的 seq-500k（不加 TE）@500k 也有同樣情況：ep077、ep081 的間距是 9.77、10.39 cm，**2/100 實際是 4/100**。
- 和 seq-500k + TE @500k（1/100，平均 progress 0.49）比，transfer 平均 progress 1.88，58% 放好 ≥2 杯，失敗往後段移。
- **失敗的主因還是 TE 夾爪鎖死：** 27 條抓取失敗全是鎖死，在目標杯子的上方或旁邊、還沒到位就關夾爪（手指全閉、什麼都沒夾到），之後到結束都不再打開。少數（ep004、ep005、ep034）是夾到杯緣後滑掉，然後鎖死。沒有一條是夾住了卻抬不起來。49 條裡有 43 條最後都停在鎖死。
- **第二個瓶頸是第 3 杯 yellow（中間的 slot 3）：** 18 條停在 2/6。把 yellow 塞進 red 和 orange 中間時，yellow 卡住倒下、放偏，或把 orange、red 撞倒。red–orange 間距窄的 episode 幾乎過不了這一關（見第 3 節）。

## 1. 依 checkpoint 的成功率

（dfhuang 的 `outputs/infer/*/summary.json`；舊間距規則）

| ckpt | n | 成功 | 平均 progress_max |
|---|---|---|---|
| 10k–140k | 每點 10 | 0 | 0–1.0 |
| 150k | 50 | 0 | 0.48 |
| 200k | 50 | 0 | 1.16 |
| 250k | 50 | 0 | 0.58 |
| 300k | 50 | 1 | 0.94 |
| 350k | 50 | 0 | 0.22 |
| 400k | 50 | 1 | 1.12 |
| 450k | 50 | 3 | 1.78 |
| **500k** | 50 | 1（新規則 **2**） | **1.88** |
| avg300–500k | 50 | 3 | 1.66 |

350k 大跌、400k 才回穩，單一 checkpoint 的起伏很大。50 條的成功率（1–3 條）彼此分不出差別。這次 eval 的其他 checkpoint 裡，6/6 的 episode 都已經算成功，只有 500k 的 ep015 被舊規則判失敗。

## 2. 失敗分類（49 條，影片核對）

| 類別 | 條數 | 內容 |
|---|---|---|
| 抓取失敗 | **27** | 全部鎖死。卡在哪一杯：orange 10、red 8、yellow 4、green 3、blue 1、purple 1 |
| 放置偏移 | **15** | 10 條是 yellow 放下時倒下或卡住傾斜（其中 9 條同時把 orange 或 red 推離位置），1 條是 blue 倒下並推動 green（ep002）；2 條是 purple 放到頂層但差 1.2–1.5 cm（ep008、ep029，容許 1.5 cm）；2 條是 red 放偏約 4 cm |
| 撞倒 | **5** | 放 yellow 時把已放好的 orange 撞倒（ep021、ep024）；放 orange 時把 red 撞倒（ep041）；放 blue 時把 green 撞倒（ep036）；yellow 把 orange 推離 3 cm（ep040） |
| 卡住或來回抖動 | **1** | ep001：抬起 red 之後一直拿到結束 |
| 非失敗 | **1** | ep015：完整 6/6，只是沒過舊間距規則 |

**「撞倒」和「放置偏移」的界線：** 已放好的杯子被弄倒（> 30° 持續 0.5 s）算撞倒；正在放的杯子自己倒下，即使順便推動旁邊的杯子，也算放置偏移。影片核對時 ep000、ep002、ep027、ep038 屬於兩可，照這條規則歸為放置偏移。

鎖死（ep013：27 s 在 yellow 上方的空中關夾爪，之後到 129 s 都沒打開）：

![ep013 鎖死](img/cup_pyramid-transfer500k-gripper-lock-ep013.jpg)

yellow 塞進窄縫後倒下（ep022）：

![ep022 yellow 倒下](img/cup_pyramid-transfer500k-yellow-tips-ep022.jpg)

放 yellow 時把 orange 撞倒（ep021）：

![ep021 orange 被撞倒](img/cup_pyramid-transfer500k-orange-knocked-ep021.jpg)

ep015 的完整金字塔（65.9、68.9、98.5、129 s）：

![ep015 6/6](img/cup_pyramid-transfer500k-full-pyramid-ep015.jpg)

每張圖的格子由左到右、由上到下照時間排。每格左邊是前視角，右邊是腕部相機；左上角的字是時間、progress、夾爪指令。

## 3. yellow 過不去和 red–orange 間距有關

progress 剛到 2 的那一刻（red、orange 已放好），量 red–orange 的間距。nominal 是 2 × 7.9 = 15.8 cm。

| 間距 | transfer TE @500k：過了 yellow（progress ≥3） | seq-500k 不加 TE @500k：過了 yellow |
|---|---|---|
| < 15.0 cm | **0 / 11** | 0 / 2 |
| 15.0–16.0 cm | 5 / 10 | 4 / 15 |
| 16.0–17.0 cm | 5 / 7 | 5 / 10 |
| ≥ 17.0 cm | 1 / 1 | **12 / 15** |

（不加 TE 那欄 ≥17 cm 的 3 條沒過，其中 2 條間距 24–25 cm，orange 根本沒放在 slot 2 附近。）

兩個模型都是間距越寬，yellow 越容易放進去。transfer 模型常把 orange 放得比 nominal 近；不加 TE 的模型則大多放得比較寬。

**推測（未驗證）：** 示範資料是腳本產生的，yellow 放得很準，所以 15.8 cm 對示範是夠的。模型放 yellow 的誤差大約 1–2 cm，間距少於 15 cm 時，yellow 的杯口（直徑 7.5 cm）沒有空間落下，就會卡住或擠倒鄰杯。間距 ≥15 cm 卻還停在 2/6 的 7 條 transfer episode 中，2 條是在 yellow 上鎖死（ep013、ep033），5 條還是 yellow 放置出問題（ep018、ep019、ep022、ep040、ep049），所以間距不是唯一原因。

## 4. 方法與限制

- 分類腳本在 2026-12-19 修正過（見腳本 docstring）。舊版只用杯子高度判斷「被夾著」，倒著躺下的杯子（高度多約 3.7 cm）和放到上層的杯子都被當成「拿到結束」，49 條裡錯了 12 條。新版要求夾爪關著且手指沒有全閉（夾到東西）、杯子直立。新版和影片核對 49/49 一致，但規則是在同一批資料上調的，不算獨立驗證。
- 影片核對看的是 6 張關鍵畫面的拼圖（`ffmpeg` 擷取 t\*、關夾爪前後、progress 下降前後、結尾），不是看完整段影片。
- 間距分析只有兩個模型、各數十條，而且是相關不是因果。
- 只有 50 條，成功率的信賴區間很寬（2/50 的 Wilson 95% 約 1.1–13.5%）。
