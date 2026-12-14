# Training（Training 組共用）

這個資料夾放 Cup Stacking／Cup Pyramid 的 policy 訓練：鎖定的設定、每個 run 的參數和結果、送工作和上傳的工具。

- **git 放「怎麼訓練」和「模型在哪」**；模型本身放 HF Hub（public），本機 checkpoint 在 `outputs/train/`（不進 git）。
- **不寫死本機路徑**：每個人的 `$HOME`、`$THOME` 不同，設定裡只用相對路徑或環境變數。

```
training/
├── README.md        # 這份：模型清單、規則和流程
├── train.sbatch     # 一個 run 的 Slurm 工作（ACT／DP 共用）
├── policies/        # 各 policy 鎖定的參數，所有 run 共用
│   ├── act.env
│   └── diffusion.env
├── runs/            # 一個 run 一個檔：輸入設定 + 輸出結果（含 HF repo、tag、commit）
└── tools/
    ├── runs.py          # submit / collect / upload / summary
    └── probe_vision.py  # offline check: does a policy use its camera images?
```

## 模型清單

**這張表就是交給 evaluation 組的清單。** 用 `python training/tools/runs.py summary` 產生，每次上傳完更新（2026-12-10）。Entry 是 Cup Stacking，Advanced 是 Cup Pyramid。

**Entry：cup_stacking**

| run | owner | exp | policy | dataset | steps | status | final loss | wall time | HF repo (tags) |
|---|---|---|---|---|---|---|---|---|---|
| cup_stacking-entry-act-cse0 | dfhuang | Entry | act | cs-e0-default | 100,000 | done | 0.027 | 03:16:15 | [din2009siuc/cup_stacking-entry-act-cse0](https://huggingface.co/din2009siuc/cup_stacking-entry-act-cse0) `100k` (0883d85a36) |

**Advanced：cup_pyramid**

| run | owner | exp | policy | dataset | steps | status | final loss | wall time | HF repo (tags) |
|---|---|---|---|---|---|---|---|---|---|
| cup_pyramid-e1-act-base100-100k | benny | E1 | act | cup_pyramid_base100 | 100,000 | running | – | – | - |
| cup_pyramid-e1-act-base100 | benny | E1 | act | cup_pyramid_base100 | 50,000 | done | 0.059 | 01:15:46 | [BennyWang/cup_pyramid-e1-act-base100](https://huggingface.co/BennyWang/cup_pyramid-e1-act-base100) `50k` (aeaf2f78e0) |
| cup_pyramid-e1-dp-base100 | benny | E1 | diffusion | cup_pyramid_base100 | 50,000 | done | 0.002 | 05:08:53 | [BennyWang/cup_pyramid-e1-dp-base100](https://huggingface.co/BennyWang/cup_pyramid-e1-dp-base100) `50k` (ed8214670b) |
| cup_pyramid-pilot-act-pilot10 | benny | Pilot | act | cup_pyramid_pilot10 | 2,000 | done | 1.209 | 00:14:04 | - |
| cup_pyramid-pilot-dp-pilot10 | benny | Pilot | diffusion | cup_pyramid_pilot10 | 2,000 | done | 0.016 | 00:19:11 | - |

- ACT 和 DP 的 loss 定義不同（ACT 是動作 L1 + KL，DP 是雜訊預測 MSE），**不能互比**；E1 的比較要看 rollout。
- 50k 步 × batch 8 只看過 Base 100 約 0.9 個 epoch。ACT 在 50k 時 loss 還在降，所以加跑 100k。
- RTX 4090、batch 8：ACT 約 0.085 s/step、GPU 約 4.9 GB；DP 約 0.37 s/step（卡在讀影片）、約 6.8 GB。
- Pilot 只用來驗證流程，沒有上傳。

## 資料集

都是 public 的 LeRobot v3.0、60 fps。run 檔的 `dataset.revision` 填下表的 commit（2026-12-12 查）。

**Entry：cup_stacking**（`pick up the blue cup and place it on the pink cup.`，name/color 兩種說法）

| 資料集 | episodes | frames | commit |
|---|---|---|---|
| [luluboy/cs-e0-default](https://huggingface.co/datasets/luluboy/cs-e0-default) | 100 | 59,500 | 82e64648fd |
| [luluboy/cup-basic-v2-100](https://huggingface.co/datasets/luluboy/cup-basic-v2-100) | 100 | 59,500 | b732a44d45 |
| [luluboy/cup-basic-v2-200](https://huggingface.co/datasets/luluboy/cup-basic-v2-200) | 200 | 119,000 | 6ae8e92514 |
| [luluboy/cup-basic-v2-500](https://huggingface.co/datasets/luluboy/cup-basic-v2-500) | 500 | 297,500 | 72ee6612dd |
| [luluboy/cup-basic-v2-1000](https://huggingface.co/datasets/luluboy/cup-basic-v2-1000) | 1000 | 595,000 | eebda89f0a |
| [luluboy/cup-basic-v4-200](https://huggingface.co/datasets/luluboy/cup-basic-v4-200) | 200 | 143,000 | 9ba9b41ffb |
| [luluboy/cup-basic-v4-500](https://huggingface.co/datasets/luluboy/cup-basic-v4-500) | 500 | 357,500 | ce067b8bde |
| [luluboy/cup-basic-v4-1000](https://huggingface.co/datasets/luluboy/cup-basic-v4-1000) | 1000 | 715,000 | 490ce8698e |

**Advanced：cup_pyramid**（說明見根目錄 README 的 Datasets 和 `docs/cup_pyramid.md`）

| 資料集 | episodes | frames | commit |
|---|---|---|---|
| [LouisChang/cup_pyramid_pilot10](https://huggingface.co/datasets/LouisChang/cup_pyramid_pilot10) | 10 | 45,047 | b755935d9e |
| [LouisChang/cup_pyramid_base100](https://huggingface.co/datasets/LouisChang/cup_pyramid_base100) | 100 | 449,727 | 4bfcfa7bdd |
| [LouisChang/cup_pyramid_base200](https://huggingface.co/datasets/LouisChang/cup_pyramid_base200) | 200 | 900,300 | 294dec4369 |

Base 200 = Base 100 + 100 集燈光落在 Base 100 沒覆蓋的 7 個 light grid 格子。

cup-basic 各版本（Entry）：v2 依固定步數做每個動作（手沒到位也進入下一步），eval 中藍杯在最遠 1/4 的位置時，Stacking DP 100k 只剩 52%，比訓練資料最遠的示範還遠的 7 集只有 14%；v3 在手沒到位時多等最多 150 步（結果很差）；v4 是 2026-12-15 的新版，每集 715 frames（v2 是 595）。

## 給 evaluation 組：怎麼拿模型

模型都是 public，不用登入。從上表找 repo 和 tag（tag 是訓練步數），下載後交給 rollout：

```bash
hf download BennyWang/cup_pyramid-e1-act-base100 --revision 50k --local-dir checkpoints/cup_pyramid-e1-act-base100-50k
python scripts/rollout.py --policy_type=lerobot-act \
    --policy_checkpoint_path=checkpoints/cup_pyramid-e1-act-base100-50k ...   # 其餘參數見 docs/rollout.md
```

- `--policy_type` 依 policy 欄：`act` → `lerobot-act`，`diffusion` → `lerobot-diffusion`。
- 每個 repo 首頁（model card）也寫了這兩行指令、訓練資料和設定。
- rollout 結果請回報 run 名稱和 tag（例如 `cup_pyramid-e1-act-base100 @ 50k`），我們填進該 run 檔的 `result.rollout`。
- 要保存影片、軌跡和 metrics（成功/失敗分資料夾）就用 `scripts/infer.py`／`scripts/infer.sbatch`，見 [docs/infer.md](../docs/infer.md)。輸出在 `outputs/infer/`。
- 每個 run 的 10 個 checkpoint 都跑 100 集，順序是 **100k → 80k → 60k → 40k → 20k → 90k → 70k → 50k → 30k → 10k**（先看每 20k 的趨勢，再補中間）。一個 job 可以放多個 checkpoint（`CKPT` 用逗號分隔，Isaac Sim 只啟動一次，每個 checkpoint 跑同樣的 100 集）：Cup Stacking 10 個一個 job，Cup Pyramid 3 個一個 job。
- 跑到一半停掉的 inference 可以用 `EXTRA_ARGS="--restart_episode N"`（N = 已跑完的集數）接著跑，剩下的集和原本一模一樣，結果會和之前的合併（見 [docs/infer.md](../docs/infer.md)，限單一 env，尚未在叢集上測過）。
- **Isaac Sim 5.x 只能在 cp16、cp18 跑**，其他節點的 driver 不相容；`infer.sbatch` 已排除其他節點。
- 不用模擬器也能先檢查 policy 有沒有用到影像：`python training/tools/probe_vision.py --ckpt <pretrained_model> --repo <資料集> --root <本機路徑> --out <json>`，比較換成別集影像、換 state、黑畫面時預測的變化（`--first_episode` 可挑訓練沒看過的集）。

## 命名規則

| 東西 | 規則 | 例子 |
|---|---|---|
| run 名稱（＝run 檔名、Slurm job 名稱、HF repo 名稱） | `<task>-<實驗>-<policy>-<資料>[-<變化>]`，用 `-` 分隔 | `cup_pyramid-e1-act-base100`、`cup_stacking-e1-dp-main100`、`cup_pyramid-e4-act-targeted-chunk50` |
| task（＝等級） | `cup_stacking`＝Entry，`cup_pyramid`＝Advanced；也寫在 run 檔的 `task:`，`runs.py` 會檢查 run 名稱開頭一致 | |
| 實驗 | `pilot`、`e1`–`e4`（Entry 只有 `e1`） | |
| 資料 | 資料集名稱去掉 `<task>_` 前綴 | `cup_pyramid_base100` → `base100` |
| policy 縮寫 | `act`、`dp`（run 檔裡的 `policy:` 寫 LeRobot 的名稱 `act`／`diffusion`） | |
| 本機輸出 | `outputs/train/<run>/` | `outputs/train/cup_pyramid-e1-act-base100/` |
| Slurm log | `logs/<run>_<jobid>.out` | |
| HF repo | **一個 run 一個 repo**，放在跑的人自己的帳號：`<HF 帳號>/<run>`，public | `BennyWang/cup_pyramid-e1-act-base100` |
| HF tag | 訓練步數，打了就不移動 | `50k`、`100k` |

最早的 5 個 run 在這些規則之前跑的，所以本機 `output_dir` 和 log 名稱是舊的（run 檔裡有寫）；它們的 run 名稱和 HF repo 已符合規則。

## 流程

先在 HPC 上 `source .venv/bin/activate`，從 repo 根目錄執行。

1. **新增 run 檔** `runs/<run>.yaml`：複製一個相近的 run 檔，改 `run`（檔名要一樣）、`task`、`owner`、`experiment`、`dataset`、`train`，刪掉 `result`、`output_dir`、`hf_repo`。`dataset.revision` 填資料集在 HF 的 commit，資料重錄也不會混到。
2. **commit 後送出**（`code_commit` 會記下當時的 commit，所以先 commit）：
   ```bash
   python training/tools/runs.py submit training/runs/<run>.yaml --dry-run   # 先看指令
   python training/tools/runs.py submit training/runs/<run>.yaml             # 可在後面加 sbatch 參數
   ```
   資料集不在 `$HOME/pa26_datasets/<repo_id>` 會先下載。
3. **跑完收結果**：`python training/tools/runs.py collect training/runs/<run>.yaml`，從 log 寫回 status、final loss、wall time、GPU 記憶體峰值（shard 共用 GPU 時含同卡的其他工作）。
4. **上傳要交出去的 checkpoint**（先 `hf auth login`，用自己的帳號）：
   ```bash
   python training/tools/runs.py upload training/runs/<run>.yaml            # 最後一步，tag 例如 50k
   python training/tools/runs.py upload training/runs/<run>.yaml --step 30000   # 指定中間的 checkpoint，tag 30k
   ```
   會在自己的帳號建 public repo `<帳號>/<run>`、把 `train_config.json` 裡的 `$HOME`、`$THOME` 路徑換掉、附上 model card、打 tag，並把 `hf_repo` 和 `result.hf`（tag、step、HF commit）**自動寫回 run 檔**。
5. **登錄到模型清單**：跑 `python training/tools/runs.py summary`，把輸出貼到上面「模型清單」換掉舊表，連同 run 檔一起 commit、push 到 `training`。**沒有 push 的模型，evaluation 組看不到。**
6. evaluation 組回報後，把 rollout 結果填進 run 檔的 `result.rollout`，commit、push。
7. **寫報告**：`summary` 的表就是報告第 3 節要的 checkpoint 清單（含 HF commit hash）。

`submit`、`collect`、`upload` 會重寫 run 檔，檔案裡的註解不會保留；說明寫在 `note:`。

## 鎖定的設定

- 所有 run：影像增強開（`--dataset.image_transforms.enable=true`）、seed 1000、batch 8、`--policy.push_to_hub=false`。
- **每 10k step 存一個 checkpoint**（`train.save_freq` 預設 10000；100k → 10k、20k … 100k 共 10 個），比較 rollout 時可以挑中間的步數。一個 checkpoint 的大小：ACT 約 0.6 GB，DP 約 3 GB（100k 的 DP run 約 30 GB）。要清空間時先刪掉不要的 `training_state/`（只有接續訓練才用得到）。
- **W&B 目前關閉**：兩人的 W&B 帳號都有問題，正在等客服處理。loss 先從 Slurm log 看（`collect` 會記最終 loss）；帳號恢復後在 run 檔 `train.extra_args` 加 `--wandb.enable=true`。
- 各 policy 的參數在 `policies/*.env`。**E1 選定模型後這兩個檔就不再改**（proposal B3：E2、E3 只換 dataset）；只有某個 run 要的差異（例如 E4 掃 chunk 長度）寫在該 run 檔的 `train.extra_args`。
- torchcodec 需要 FFmpeg 4–7 的共享函式庫：`conda create -p $HOME/envs/ffmpeg7 -c conda-forge --override-channels ffmpeg=7.1`，`train.sbatch` 會自動加進 `LD_LIBRARY_PATH`；不想裝就設 `VIDEO_BACKEND=pyav`（較慢）。

## Git

- `training` 是兩人共用的 branch，從 `cup-pyramid` 開出來。`cup-pyramid` 有更新時用 **merge** 併進來，不要對 `training` 做 rebase 或 force push。
- 平常直接 commit、push 到 `training`；push 前先 `git pull --rebase`（只會重排自己還沒 push 的 commit）。
- 要改 `policies/*.env` 或 `train.sbatch`（會影響所有 run）時，先開 branch 發 PR 讓對方看過。branch 不能叫 `training/xxx`（和 `training` 衝突），用 `train-<人>-<主題>`。
- 不直接 push `cup-pyramid`；訓練需要改環境程式時，另外開 PR 給環境作者。
