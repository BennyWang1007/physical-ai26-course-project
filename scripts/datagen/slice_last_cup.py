"""Cut the last-cup segment out of every episode of a six-cup pyramid dataset into a new LeRobot dataset.

The segment runs from the frame where ``factor.slots_filled`` first reaches 5 (the fifth cup has landed) to the
end of the episode. Every column is copied unchanged (``frame_index`` / ``timestamp`` restart at 0); the videos are
decoded and re-encoded; the task text becomes the text of ``HCIS-CupPyramid-LastCup-SingleArm-v0`` in the same
form ("put the purple cup / object on top of the pyramid."). Meant for ``cup_pyramid_base200_sequence``, whose
last cup is always the purple one. Run it with the ``.venv-sim`` python (numpy 1.26, as the recorder):

    python scripts/datagen/slice_last_cup.py <src_root> <dst_root> <dst_repo_id> [max_episodes]

``LouisChang/cup_pyramid_lastcup200_sliced`` was made with it from ``LouisChang/cup_pyramid_base200_sequence``.
"""
import glob
import json
import sys
import time
from pathlib import Path
import av
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

src, dst, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
max_eps = int(sys.argv[4]) if len(sys.argv) > 4 else None
info = json.loads((src / "meta/info.json").read_text())
fps = info["fps"]
DEFAULT = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
features = {k: {kk: (tuple(vv) if kk == "shape" else vv) for kk, vv in v.items() if kk != "info"} for k, v in info["features"].items() if k not in DEFAULT}
cams = [k for k, v in features.items() if v["dtype"] == "video"]
tasks = pd.read_parquet(src / "meta/tasks.parquet")
task_of = {int(r.task_index): t for t, r in tasks.iterrows()}
def new_text(t):
    return "put the purple object on top of the pyramid." if "object" in t else "put the purple cup on top of the pyramid."
eps = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(src / "meta/episodes/*/*.parquet")))).sort_values("episode_index")
data = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(src / "data/*/*.parquet"))))
out = LeRobotDataset.create(repo, fps=fps, root=dst, robot_type=info.get("robot_type"), features=features,
                            use_videos=True, image_writer_threads=8)

def decode(cam, ep, first, last):
    """Frames first..last-1 of episode ``ep`` (frame indices within the episode) of camera ``cam``, HWC uint8."""
    f = src / info["video_path"].format(video_key=cam, chunk_index=int(ep[f"videos/{cam}/chunk_index"]),
                                         file_index=int(ep[f"videos/{cam}/file_index"]))
    t0 = float(ep[f"videos/{cam}/from_timestamp"])
    want = [round((t0 + i / fps) * fps) for i in range(first, last)]
    frames = {}
    with av.open(str(f)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(max(0.0, t0 + first / fps - 1.0) / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            k = round(float(fr.pts * s.time_base) * fps)
            if k < want[0]:
                continue
            if k > want[-1]:
                break
            frames[k] = fr.to_ndarray(format="rgb24")
    missing = [k for k in want if k not in frames]
    if missing:
        raise RuntimeError(f"{cam} episode {int(ep['episode_index'])}: {len(missing)} frames missing")
    return [frames[k] for k in want]

t_start = time.time()
for n, (_, ep) in enumerate(eps.iterrows()):
    if max_eps is not None and n >= max_eps:
        break
    e = int(ep["episode_index"])
    x = data[data.episode_index == e].sort_values("frame_index")
    sf = np.ravel(np.stack(x["factor.slots_filled"].values))
    first, last = int(np.argmax(sf >= 5)), len(x)
    imgs = {cam: decode(cam, ep, first, last) for cam in cams}
    text = new_text(task_of[int(x.task_index.iloc[0])])
    for j, (_, row) in enumerate(x.iloc[first:last].iterrows()):
        frame = {"task": text}
        for k, v in features.items():
            if v["dtype"] == "video":
                frame[k] = imgs[k][j]
            else:
                frame[k] = np.asarray(row[k], dtype=v["dtype"]).reshape(v["shape"])
        out.add_frame(frame)
    out.save_episode()
    print(f"episode {e}: frames {first}..{last} ({last - first}) '{text}'  [{time.time() - t_start:.0f} s]", flush=True)
if hasattr(out, "finalize"):
    out.finalize()
print("SLICE_DONE", json.loads((dst / "meta/info.json").read_text())["total_episodes"], flush=True)
