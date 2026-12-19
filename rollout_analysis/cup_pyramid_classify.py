"""Classify failed Cup Pyramid (6 cups) episodes into the team's 5 failure categories.

For each failed episode: find the stage where progress stopped (t_star = last time progress rose to its
max, or 0), then look at what the policy did with the cups after t_star. Reads trajectory.npz only.
The earliest error decides the category:
  * 撞倒: a placed cup (resting upright in the pyramid zone for 1 s) is knocked over (> 30 deg for 0.5 s),
    or the cup being placed pushes a placed cup off its spot and progress drops.
  * 放置偏移: the first cup carried after t_star tips over on release (it may push a placed cup too), lands
    off its slot, or is carried several times without being placed.
  * 搬運掉落: the carried cup falls while the gripper is still closed, away from the pyramid.
  * 抓取失敗: the gripper closes after t_star but no cup is ever carried.
  * 卡住或來回抖動: no close after t_star, or one cup held from its lift to the end of the episode.
  * 非失敗: the pyramid stood 6/6 to the end but the success check failed (old 9.5 cm spacing bound).
A cup counts as carried only while the gripper is closed on something (mean finger > FINGER_EMPTY), the cup
is above the table and upright. Height alone made a cup lying on its side or released on an upper level look
held (fixed 2026-12-19 after checking the transfer ACT 500k videos: 49/49 agree with the video labels).
ends_locked flags the TE gripper lock: the last close stays shut on nothing (fingers ~0) for >= 10 s to the end.

usage: cup_pyramid_classify.py OUT.csv RUN_DIR [RUN_DIR ...]   (RUN_DIR = .../cup_pyramid_eval_seed42_*)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HZ = 60.0
TABLE_Z = 0.875
LEVEL = 0.095
CX, CY, S = 9.00, 6.40, 0.079
SLOTS = {1: (CX - S, CY, 0), 2: (CX + S, CY, 0), 3: (CX, CY, 0),
         4: (CX - S / 2, CY, 1), 5: (CX + S / 2, CY, 1), 6: (CX, CY, 2)}
ORDER = ["cup_red", "cup_orange", "cup_yellow", "cup_green", "cup_blue", "cup_purple"]
LIFT = 0.03
LOCK_MIN_S = 10.0  # the last close must stay shut this long to the end to count as a lock, not a regrasp
FINGER_EMPTY = 0.01  # m, mean finger joint: closed on a cup 0.021-0.026, closed on air ~0


def tilt_deg(q):  # q (..., 4) wxyz
    x, y = q[..., 1], q[..., 2]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def intervals(mask):
    """[start, end) runs of True."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def in_pyramid_zone(xy):
    return abs(xy[0] - CX) < 0.14 and abs(xy[1] - CY) < 0.05


def sustained(mask, n=30):
    """True if mask holds for at least n consecutive frames somewhere."""
    return any(b - a >= n for a, b in intervals(mask))


def classify(ep_dir: Path):
    d = np.load(ep_dir / "trajectory.npz", allow_pickle=True)
    names = list(d["object_names"])
    pos, quat = d["object_pos"], d["object_quat"]
    g = d["action"][:, 7]
    fingers = d["state"][:, 7:9].mean(axis=1)
    prog = d["progress"].astype(int)
    T = len(g)
    closed = g < 0
    z0 = pos[0, :, 2]
    lift = pos[:, :, 2] - z0  # (T, 6)
    tilt = tilt_deg(quat)  # (T, 6)
    pmax = int(prog.max())
    t_star = 0 if pmax == 0 else int(np.flatnonzero(prog == pmax)[0])
    ev = {"progress_max": pmax, "progress_final": int(prog[-1]), "t_star_s": round(t_star / HZ, 1)}

    # TE gripper lock: the last close is never reopened and the fingers end shut on nothing
    closes = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    locked = bool(len(closes) and closed[closes[-1]:].all() and fingers[-1] < FINGER_EMPTY
                  and (T - closes[-1]) / HZ >= LOCK_MIN_S)
    ev["ends_locked"] = locked
    ev["lock_at_s"] = round(closes[-1] / HZ, 1) if locked else ""

    if pmax == 6 and prog[-1] == 6:
        return "非失敗", "6/6 金字塔到結束都在，只是沒過成功檢查（例如舊的 9.5 cm 底層間距上限）", ev

    # which cups sit in the pyramid at t_star (placed), which are still loose
    placed = [i for i in range(6) if in_pyramid_zone(pos[t_star, i, :2]) and np.linalg.norm(
        pos[t_star, i, :2] - pos[0, i, :2]) > 0.05]
    loose = [i for i in range(6) if i not in placed]
    nxt = next((names.index(c) for c in ORDER if names.index(c) in loose), None)
    ev["next_in_order"] = names[nxt] if nxt is not None else ""

    seg = slice(t_star, T)
    grip_holds = closed & (fingers > FINGER_EMPTY)
    closes_after = closes[closes >= t_star]
    ev["closes_after"] = len(closes_after)

    regressed = prog[-1] < pmax
    # tipped = lying over (> 30 deg) for at least 0.5 s, so a one-frame wobble does not count
    tipped = [i for i in range(6) if sustained(tilt[seg, i] > 30)]
    # a placed cup knocked over: upright and in the pyramid zone (moved there, not where it started) for 1 s,
    # then lying over for at least 0.5 s. Looked for over the whole episode, since a knock can come before
    # t_star (the policy then rebuilds some progress and stalls later).
    knocked = []
    for i in range(6):
        for a, b in intervals(tilt[:, i] > 30):
            if b - a < 30 or a < 180:
                continue
            # look before it starts tipping (about a second); not lifted, at most pushed a few cm, i.e. not the carried cup
            w = slice(a - 180, a - 60)
            if (tilt[w, i] < 15).all() and all(in_pyramid_zone(xy) for xy in pos[w, i, :2]) \
                    and np.ptp(pos[w, i, 2]) < 0.02 and np.ptp(pos[w, i, :2], axis=0).max() < 0.05 \
                    and np.linalg.norm(pos[a - 60, i, :2] - pos[0, i, :2]) > 0.05:
                knocked.append((a, i))
                break
    knocked.sort()
    shoved_placed = [i for i in placed if i not in tipped
                     and np.linalg.norm(pos[-1, i, :2] - pos[t_star, i, :2]) > 0.02]

    # A cup is carried only while it is in a gripper that holds something (closed, fingers not shut on air),
    # it is above the table and upright. Height alone is not enough: a cup lying on its side sits ~3.7 cm
    # higher and a cup released on an upper level stays high.
    carries = []
    for i in loose:
        for a, b in intervals(grip_holds[seg] & (lift[seg, i] > LIFT) & (tilt[seg, i] < 30)):
            a += t_star; b += t_star
            if b - a < 15:
                continue
            carries.append((a, b, i))
    carries.sort()
    ev["lifted_cups"] = ",".join(names[i].replace("cup_", "") for _, _, i in carries)
    ev["first_pick"] = names[carries[0][2]].replace("cup_", "") if carries else ""
    ev["n_carries"] = len(carries)

    # the earliest error decides: a knock-over, or the first carry after t_star that did not fill a slot
    if knocked and (not carries or knocked[0][0] <= carries[0][1] + 90):
        t, i = knocked[0]
        moving = [j for j in range(6) if j != i and grip_holds[max(0, t - 300):t].any()
                  and (lift[max(0, t - 300):t, j] > LIFT).any() and (tilt[max(0, t - 300):t, j] < 30).any()
                  and np.linalg.norm(pos[t, j, :2] - pos[max(0, t - 300), j, :2]) > 0.03]
        who = f"（放 {names[moving[0]]} 時）" if moving else ""
        return "撞倒", f"已放好的 {names[i]} 在 {t/HZ:.1f}s 被撞倒{who}", ev

    if not carries:
        disp = max(np.linalg.norm(pos[-1, i, :2] - pos[t_star, i, :2]) for i in loose) if loose else 0
        ev["loose_push_cm"] = round(100 * disp, 1)
        if len(closes_after) == 0:
            return "卡住或來回抖動", "t* 之後夾爪從未關閉、沒有任何嘗試", ev
        side = f"；夾的時候把 {names[tipped[0]]} 弄倒" if tipped else ""
        lock = f"，{ev['lock_at_s']}s 起鎖死" if locked else ""
        return "抓取失敗", f"夾了 {len(closes_after)} 次沒抬起杯子（被推移 {100*disp:.1f} cm）{lock}{side}", ev

    # analyse the first carry after t_star: progress never rose again, so it is the first failed placement
    a, b, i = carries[0]
    end = min(b, T - 1)
    rest_t = min(T - 1, end + 60)
    rest = pos[rest_t, i]
    rest_tilt = float(np.median(tilt[min(T - 1, end + 30):min(T, end + 91), i]))  # right after release, not later
    if carries[-1][1] >= T - 1:
        a, b, i = carries[-1]
        if len(carries) >= 2:
            return "放置偏移", f"{names[i]} 拿到結束都沒放下；之前已搬過 {len(carries)-1} 次沒放成功", ev
        return "卡住或來回抖動", f"{names[i]} 在 {a/HZ:.1f}s 抬起後一直拿著直到結束、沒有放下", ev
    if rest_tilt > 30:
        shove = f"，並把 {names[shoved_placed[0]]} 推離位置" if shoved_placed else ""
        return "放置偏移", f"{names[i]} 放下時倒下（{rest_tilt:.0f}°）{shove}", ev
    opened = (~closed[max(a, end - 20):end + 1]).any()
    if not opened and not in_pyramid_zone(pos[end, i, :2]):
        return "搬運掉落", f"{names[i]} 在搬運中（{a/HZ:.1f}–{b/HZ:.1f}s）夾爪未開就掉下", ev
    lvl = round((rest[2] - TABLE_Z) / LEVEL)
    ev["place_level"] = int(lvl)
    if shoved_placed and regressed:
        j = shoved_placed[0]
        return "撞倒", f"放 {names[i]} 時把已放好的 {names[j]} 推離位置 " \
                       f"{100*np.linalg.norm(pos[-1, j, :2] - pos[t_star, j, :2]):.1f} cm（progress {pmax}→{prog[-1]}）", ev
    if lvl >= 1:
        sup = {1: (3, 4), 2: (4, 5)}.get(lvl)  # upper slot: midpoint of the two cups below (names index)
        tgt = (pos[rest_t, sup[0], :2] + pos[rest_t, sup[1], :2]) / 2 if lvl == 2 else None
        if tgt is not None:
            dist = np.linalg.norm(rest[:2] - tgt)
        else:
            cand = [k for k, (x, y, l) in SLOTS.items() if l == lvl]
            dist = min(np.hypot(rest[0] - SLOTS[k][0], rest[1] - SLOTS[k][1]) for k in cand)
    else:
        cand = [k for k, (x, y, l) in SLOTS.items() if l == 0]
        dist = min(np.hypot(rest[0] - SLOTS[k][0], rest[1] - SLOTS[k][1]) for k in cand)
    ev["place_err_cm"] = round(100 * dist, 1)
    return "放置偏移", f"{names[i]} 放在 level {lvl}、離目標 {100*dist:.1f} cm（容許 底層 2.5 / 上層 1.5 cm）", ev


def main():
    out = Path(sys.argv[1])
    rows = []
    # A resumed eval writes a new RUN_DIR under the same run name and may redo episodes; the latest
    # RUN_DIR (by its timestamp name) wins for each episode, whether it failed or succeeded there.
    runs = sorted((Path(r) for r in sys.argv[2:]), key=lambda r: (r.parent.name, r.name))
    latest = {}
    for run in runs:
        for ep in sorted(run.glob("*/ep*")):
            latest[(run.parent.name, ep.name.split("_")[0])] = ep
    for run in runs:
        name = run.parent.name
        for ep in sorted((run / "fail").glob("ep*")):
            if not (ep / "trajectory.npz").exists() or latest[(name, ep.name.split("_")[0])] != ep:
                continue
            meta = json.loads((ep / "meta.json").read_text())
            try:
                cat, why, ev = classify(ep)
            except Exception as e:  # noqa: BLE001
                cat, why, ev = "ERROR", repr(e), {}
            rows.append({"run": name, "episode": meta["episode"], "category": cat, "reason": why,
                         "instruction_form": meta.get("instruction_form"),
                         "light": meta["factors"]["lighting"]["rect_light"][0], **ev, "dir": str(ep)})
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} failures -> {out}")


if __name__ == "__main__":
    main()
