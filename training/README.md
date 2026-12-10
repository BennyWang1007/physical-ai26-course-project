# Training（Training 組共用）

這個資料夾放 Cup Stacking／Cup Pyramid 的 policy 訓練：鎖定的設定、每個 run 的參數和結果、送工作和上傳的工具。

- **git 放「怎麼訓練」和「結果在哪」**；模型本身放 HF Hub，本機 checkpoint 在 `outputs/train/`（不進 git）。
- **不寫死本機路徑**：每個人的 `$HOME`、`$THOME` 不同，設定裡只用相對路徑或環境變數。

```
training/
├── README.md        # 這份：規則和流程
├── train.sbatch     # 一個 run 的 Slurm 工作（ACT／DP 共用）
├── policies/        # 各 policy 鎖定的參數，所有 run 共用
│   ├── act.env
│   └── diffusion.env
├── runs/            # 一個 run 一個檔：輸入設定 + 輸出結果
└── tools/runs.py    # submit / collect / upload / summary
```

## 目前的結果

`python training/tools/runs.py summary` 產生（2026-12-10）：

| run | owner | exp | policy | dataset | steps | status | final loss | wall time | HF tags |
|---|---|---|---|---|---|---|---|---|---|
| e1-act-base100-100k | benny | E1 | act | cup_pyramid_base100 | 100,000 | running | – | – | - |
| e1-act-base100 | benny | E1 | act | cup_pyramid_base100 | 50,000 | done | 0.059 | 01:15:46 | `e1-base` (e085481f2e) |
| e1-dp-base100 | benny | E1 | diffusion | cup_pyramid_base100 | 50,000 | done | 0.002 | 05:08:53 | `e1-base` (cb14586a42) |
| pilot-act-pilot10 | benny | Pilot | act | cup_pyramid_pilot10 | 2,000 | done | 1.209 | 00:14:04 | - |
| pilot-dp-pilot10 | benny | Pilot | diffusion | cup_pyramid_pilot10 | 2,000 | done | 0.016 | 00:19:11 | - |

- ACT 和 DP 的 loss 定義不同（ACT 是動作 L1 + KL，DP 是雜訊預測 MSE），**不能互比**；E1 的比較要看 rollout。
- 50k 步 × batch 8 只看過 Base 100 約 0.9 個 epoch。ACT 在 50k 時 loss 還在降，所以加跑 100k。
- RTX 4090、batch 8：ACT 約 0.085 s/step、GPU 約 4.9 GB；DP 約 0.37 s/step（卡在讀影片）、約 6.8 GB。

## 命名規則

| 東西 | 規則 | 例子 |
|---|---|---|
| run 名稱（＝run 檔名、Slurm job 名稱） | `<實驗>-<policy>-<資料>[-<變化>]`，小寫、用 `-` | `e1-act-base100`、`e4-act-targeted-chunk50` |
| policy 縮寫 | `act`、`dp`（run 檔裡的 `policy:` 寫 LeRobot 的名稱 `act`／`diffusion`） | |
| 本機輸出 | `outputs/train/<run>/` | `outputs/train/e1-act-base100/` |
| Slurm log | `logs/<run>_<jobid>.out` | |
| HF repo | 一個任務 × policy 一個 repo：`<HF_ORG>/<task>_<policy縮寫>` | `<HF_ORG>/cup_pyramid_act` |
| HF tag | `<實驗>-<資料>[-<變化>]-<步數>`，打了就不移動 | `e1-base-50k`、`e2-targeted-50k` |

最早的 5 個 run 在這些規則之前跑的，所以 `output_dir` 和 log 名稱是舊的（run 檔裡有寫），E1 的 HF tag 是 `e1-base`。HF 共用組織建好之前，`hf_repo` 暫時放在個人帳號。

## 流程

先在 HPC 上 `source .venv/bin/activate`，從 repo 根目錄執行。

1. **新增 run 檔**：複製一個相近的 `runs/*.yaml`，改 `run`、`owner`、`experiment`、`dataset`、`train`，刪掉 `result` 和 `output_dir`。`dataset.revision` 填資料集在 HF 的 commit，資料重錄也不會混到。
2. **commit 後送出**（`code_commit` 會記下當時的 commit，所以先 commit）：
   ```bash
   python training/tools/runs.py submit training/runs/<run>.yaml --dry-run   # 先看指令
   python training/tools/runs.py submit training/runs/<run>.yaml             # 可在後面加 sbatch 參數
   ```
   資料集不在 `$HOME/pa26_datasets/<repo_id>` 會先下載。
3. **跑完收結果**：`python training/tools/runs.py collect training/runs/<run>.yaml`，從 log 寫回 status、final loss、wall time、GPU 記憶體峰值（shard 共用 GPU 時含同卡的其他工作）。
4. **上傳要交出去的 checkpoint**：
   ```bash
   python training/tools/runs.py upload training/runs/<run>.yaml --tag e2-targeted-50k [--step 50000]
   ```
   會建 private repo、把 `train_config.json` 裡的 `$HOME`、`$THOME` 路徑換掉、附上 model card、打 tag，並把 HF commit 寫回 run 檔。
5. **commit run 檔並 push**。evaluation 組回報後，把 rollout 結果填進 `result.rollout`。
6. **寫報告**：`python training/tools/runs.py summary` 印出總表。

`submit`、`collect`、`upload` 會重寫 run 檔，檔案裡的註解不會保留；說明寫在 `note:`。

## 鎖定的設定

- 所有 run：影像增強開（`--dataset.image_transforms.enable=true`）、seed 1000、batch 8、`--policy.push_to_hub=false`、W&B 關（帳號能用後再開）。
- 各 policy 的參數在 `policies/*.env`。**E1 選定模型後這兩個檔就不再改**（proposal B3：E2、E3 只換 dataset）；只有某個 run 要的差異（例如 E4 掃 chunk 長度）寫在該 run 檔的 `train.extra_args`。
- torchcodec 需要 FFmpeg 4–7 的共享函式庫：`conda create -p $HOME/envs/ffmpeg7 -c conda-forge --override-channels ffmpeg=7.1`，`train.sbatch` 會自動加進 `LD_LIBRARY_PATH`；不想裝就設 `VIDEO_BACKEND=pyav`（較慢）。

## Git

- `training` 是兩人共用的 branch，從 `cup-pyramid` 開出來。`cup-pyramid` 有更新時用 **merge** 併進來，不要對 `training` 做 rebase 或 force push。
- 平常直接 commit、push 到 `training`；push 前先 `git pull --rebase`（只會重排自己還沒 push 的 commit）。
- 要改 `policies/*.env` 或 `train.sbatch`（會影響所有 run）時，先開 branch 發 PR 讓對方看過。branch 不能叫 `training/xxx`（和 `training` 衝突），用 `train-<人>-<主題>`。
- 不直接 push `cup-pyramid`；訓練需要改環境程式時，另外開 PR 給環境作者。
