# 補錄計畫：Cup Stacking v2 稀疏角落

**目的：** 補足 v2-200 在藍杯稀疏角落的訓練資料，讓 ACT v2 60k 從 82% 往 90% 推進。
**依據：** `cup_stacking-e1-v2_200_act60k_vs_act100k_vs_dp100k.md`（以 ACT v2 60k 為主）
**日期：** 2026-12-14
**狀態：** 草稿，待確認

## 為什麼要補錄

ACT v2 60k 的抓取失敗幾乎都集中在藍杯起始位置的稀疏角落：

| | 稀疏格子 | 其他格子 |
|---|---|---|
| 兩個 seed 合計 | 24/42（57%） | 140/158（89%） |

在 seed 0，14 次抓取失敗中有 13 次發生在稀疏格子。如果稀疏格子的成功率能提升到和其他格子相同的 89%，總成功率估計可以從 82% 升到約 89%。

## 一、不要改的：v2 錄製腳本本身

repo 裡的 `CupStackingStateMachine`（`packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py`）就是 v2 的腳本：

- 各階段長度：160 / 80 / 20 / 100 / 120 / 40 / 80 步，合計 600 步，第 240 步夾取。
- LeRobot recorder 會略過每條的前 5 步，所以實際錄出來是 **595 幀、第 235 幀夾取、第 515 幀放開**，和 v2-200 完全一致。

**以下全部保持原樣。** v3 已經證明：只改節奏、停頓或抬起高度，policy 的成功率就會從 82% 掉到 3%。

| 項目 | 值 |
|---|---|
| 各階段長度 `_events_dt` | 160 / 80 / 20 / 100 / 120 / 40 / 80 |
| 高度偏移 | `_HOVER_Z_OFFSET` 0.15、`_GRASP_Z_OFFSET` 0.08、`_LIFT_Z_OFFSET` 0.25、`_RELEASE_Z_OFFSET` 0.09 |
| 每步移動上限 | `_MAX_CARTESIAN_DELTA` 0.018、`_MAX_ROT_DELTA` 0.08 |
| 控制器 | `use_joint_position_actions()`（JointPositionAction，stiffness 80、damping 4，decimation 1） |
| fps | 60（`--lerobot_dataset_fps` 預設值） |
| 相機、機器人初始姿勢 | 和 eval 相同 |
| 錄製的成功條件 | 和 eval 相同（xy ±2 cm、z 8–10 cm），只匯出成功的示範 |

## 二、一定要改的：repo 預設值和 v2-200 不同

`packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py` 的預設值和 v2-200 的實際資料不符（v2 錄製時有另外改過）。直接用預設值錄，資料分布會偏掉。

| 參數 | 位置 | repo 預設 | v2-200 實際 / eval | 補錄設定 |
|---|---|---|---|---|
| 藍杯初始位置 | 第 47 行 `init_state.pos` | (8.95, 6.52) | eval：(8.90, 6.48) | **(8.90, 6.48, 1.0)** |
| 藍杯範圍 | 第 159–163 行 | x、y 都是 ±0.05 | 8.81–9.00 × 6.39–6.58 | **只錄稀疏角落**（見第三節） |
| 粉杯初始位置 | 第 56 行 `init_state.pos` | (9.07, 6.43) | eval：(9.10, 6.48) | **(9.10, 6.48, 1.0)** |
| 粉杯範圍 | 第 164–168 行 | x、y 都是 +0.02 到 +0.05 | 9.00–9.20 × 6.38–6.58 | **x (−0.10, 0.10)、y (−0.10, 0.10)** |
| 光照強度 | `randomize_light_conditions` | 4500–5500 | 2503–7992 | **(2500.0, 8000.0)** |
| 色溫 | `randomize_light_conditions` | 5300–5900 K | 3009–6499 K | **(3000.0, 6500.0)** |
| 指令說法比例 | 第 111 行 `reference_weights` | name 0.99、color 0.01 | name 95、color 105 | **{"name": 0.5, "color": 0.5}** |
| 兩杯最小距離 | `min_distance` | 0.11 | 0.11 | 不變 |
| seed | `--seed` | 不指定就用當下時間 | — | **指定新的 seed，並記錄在資料集說明裡** |

## 三、補錄範圍

v2-200 中藍杯起始位置的訓練資料條數（`specs/cup_stacking/object_pose.ttl` 的 4×4 格，每格 5 cm）。粗體是稀疏格子（≤3 條），也就是這次要補的格子：

| x \ y | 6.38–6.43 | 6.43–6.48 | 6.48–6.53 | 6.53–6.58 |
|---|---|---|---|---|
| 8.80–8.85 | 12 | 10 | **2** | **0** |
| 8.85–8.90 | 22 | 21 | 15 | **3** |
| 8.90–8.95 | 16 | 15 | 17 | 5 |
| 8.95–9.00 | 11 | 24 | 16 | 11 |

分兩次錄。範圍是相對藍杯初始位置 (8.90, 6.48) 的偏移：

| 錄製 | 藍杯 x 範圍 | 藍杯 y 範圍 | 涵蓋的格子 | 條數 |
|---|---|---|---|---|
| A | (−0.10, −0.05) | (0.00, +0.10) | x 8.80–8.85 × y 6.48–6.58（2 格） | 30–40 |
| B | (−0.05, 0.00) | (+0.05, +0.10) | x 8.85–8.90 × y 6.53–6.58（1 格） | 15–20 |

合計約 45–60 條。藍杯在這些角落時離粉杯至少 15 cm，不會因為兩杯太近而一直重新抽位置。

錄製 A 的設定範例（錄製 B 只要把藍杯範圍換掉）：

```python
# cup_stacking_env_cfg.py
blue_cup ... init_state=RigidObjectCfg.InitialStateCfg(pos=(8.90, 6.48, 1.0), ...)
pink_cup ... init_state=RigidObjectCfg.InitialStateCfg(pos=(9.10, 6.48, 1.0), ...)
reference_weights = {"name": 0.5, "color": 0.5}

randomize_objects_apart(
    pose_ranges={
        "blue_cup": {"x": (-0.10, -0.05), "y": (0.00, 0.10), "z": (0.0, 0.0)},   # B: x (-0.05, 0.00), y (0.05, 0.10)
        "pink_cup": {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)},
    },
    min_distance=0.11,
),
randomize_light_conditions(
    "rect_light",
    intensity_range=(2500.0, 8000.0),
    color_temperature_range=(3000.0, 6500.0),
    ...
),
```

```bash
python scripts/datagen/generate.py \
    --task HCIS-CupStacking-SingleArm-v0 --num_demos 40 --seed <新 seed> \
    --num_envs 1 --device cuda --enable_cameras \
    --record --use_lerobot_recorder --lerobot_dataset_repo_id <hf_user>/cup-basic-v2-corner
```

這些修改只用於補錄，錄完要還原，或改成另外註冊一個專門補錄用的 task，以免影響其他人錄的資料。

## 四、錄完要檢查的

1. **先試錄 2–3 條，確認時間結構：** 每條 595 幀、第 235 幀夾、第 515 幀放開。如果不一樣，代表腳本或 recorder 和 v2 不同，要先停下來查原因。
2. **確認覆蓋：** 用 `scripts/store.py verify` 搭配 `specs/cup_stacking/object_pose.ttl`，確認 3 個稀疏格都有 15 條以上，且藍杯都在 8.80–9.00 × 6.38–6.58 內。
3. **確認光照和指令：** 光照強度和色溫要均勻分布在 2500–8000 / 3000–6500 K，name 和 color 兩種指令約各半。
4. **確認放置精度：** 放開時藍杯相對粉杯的偏移應該在 ±2 cm 內。v2-200 的偏移標準差約 0.5 cm，200 條中沒有一條超過 ±2 cm。
5. **另存成新資料集**（例如 `cup-basic-v2-corner`），不要覆蓋 v2-200，訓練時再合併。

## 五、重訓與評估

- **訓練設定：** 和 郁豪 的 `cup_stacking-e1-act-basicv2_200` 完全相同，只把資料換成 v2-200 加上補錄資料。
- **選 checkpoint：** 評估 40k、50k、60k、70k，不要只看最後一個。之前的比對顯示，越後面的 checkpoint 越容易失去稀疏角落。
- **評估：** `eval/cup_stacking_eval.py`，seed 42 和 seed 0 各 100 個 episode。
- **比對：** ACT 推論不用亂數，同一個 seed 的起始條件一定相同，所以可以和原本的 ACT v2 60k 逐條比對，直接檢查稀疏格子的 42 個 episode 有沒有救回來。

## 六、補錄解決不了的部分

- **放置偏移：** v2 示範本身放得很準，所以 ACT 的放置偏移不是從資料學來的，補錄稀疏角落也不會改善。補完後估計約 89%，剩下的差距要另外分析放開那一刻的 action。
- **低光照：** ACT v2 60k 在 seed 0、光照強度低於 4000 時成功率 71%（n=24）；4000–6000 是 89%，6000 以上是 79%（n=38）。樣本不多，目前只先觀察；補錄時光照保持均勻分布，不刻意加重。
- **指令說法：** 對成功率沒有影響（color 83%、name 80%），維持各半即可。
