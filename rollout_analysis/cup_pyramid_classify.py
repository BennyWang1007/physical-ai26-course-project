"""Classify failed Cup Pyramid (6 cups) episodes into the team's 5 failure categories.

For each failed episode: find the stage where progress stopped (t_star = last time progress rose to its
max, or 0), then look at what the policy did with the cups after t_star. Reads trajectory.npz only.

usage: classify_pyramid.py OUT.csv RUN_DIR [RUN_DIR ...]   (RUN_DIR = .../cup_pyramid_eval_seed42_*)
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


def classify(ep_dir: Path):
    d = np.load(ep_dir / "trajectory.npz", allow_pickle=True)
    names = list(d["object_names"])
    pos, quat = d["object_pos"], d["object_quat"]
    g = d["action"][:, 7]
    prog = d["progress"].astype(int)
    T = len(g)
    closed = g < 0
    z0 = pos[0, :, 2]
    lift = pos[:, :, 2] - z0  # (T, 6)
    tilt = tilt_deg(quat)  # (T, 6)
    pmax = int(prog.max())
    t_star = 0 if pmax == 0 else int(np.flatnonzero(prog == pmax)[0])
    ev = {"progress_max": pmax, "progress_final": int(prog[-1]), "t_star_s": round(t_star / HZ, 1)}

    # which cups sit in the pyramid at t_star (placed), which are still loose
    placed = [i for i in range(6) if in_pyramid_zone(pos[t_star, i, :2]) and np.linalg.norm(
        pos[t_star, i, :2] - pos[0, i, :2]) > 0.05]
    loose = [i for i in range(6) if i not in placed]
    nxt = next((names.index(c) for c in ORDER if names.index(c) in loose), None)
    ev["next_in_order"] = names[nxt] if nxt is not None else ""

    seg = slice(t_star, T)
    closes = np.flatnonzero(closed[1:] & ~closed[:-1]) + 1
    closes_after = closes[closes >= t_star]
    ev["closes_after"] = len(closes_after)

    # knocked over: a cup that was placed got pushed off its spot, or any cup tipped
    regressed = prog[-1] < pmax
    tipped = [i for i in range(6) if tilt[seg, i].max() > 30]
    knocked_placed = [i for i in placed if np.linalg.norm(pos[-1, i, :2] - pos[t_star, i, :2]) > 0.02
                      or tilt[seg, i].max() > 20]

    # lifts of loose cups after t_star (carry episodes)
    carries = []
    for i in loose:
        for a, b in intervals(lift[seg, i] > LIFT):
            a += t_star; b += t_star
            if b - a < 15:
                continue
            carries.append((a, b, i))
    carries.sort()
    ev["lifted_cups"] = ",".join(names[i].replace("cup_", "") for _, _, i in carries)
    # which cup the policy picked first after t_star vs the demo order
    ev["first_pick"] = names[carries[0][2]].replace("cup_", "") if carries else ""

    def first_tip_time(cups):
        ts = [t_star + int(np.argmax(tilt[seg, i] > 30)) for i in cups]
        return min(ts) / HZ

    if knocked_placed and (not carries or regressed):
        i = knocked_placed[0]
        return "撞倒", f"已放好的 {names[i]} 被碰離位置/傾倒（progress {pmax}→{prog[-1]}）", ev

    if not carries:
        if tipped:
            return "撞倒", f"{names[tipped[0]]} 未被抬起就在 {first_tip_time(tipped):.1f}s 被弄倒", ev
        disp = max(np.linalg.norm(pos[-1, i, :2] - pos[t_star, i, :2]) for i in loose) if loose else 0
        ev["loose_push_cm"] = round(100 * disp, 1)
        if len(closes_after) == 0:
            return "卡住或來回抖動", "t* 之後夾爪從未關閉、沒有任何嘗試", ev
        if len(closes_after) >= 8:
            return "抓取失敗", f"反覆夾 {len(closes_after)} 次都沒把杯子抬起（杯子被推移 {100*disp:.1f} cm）", ev
        return "抓取失敗", f"夾了 {len(closes_after)} 次沒抬起杯子（被推移 {100*disp:.1f} cm）", ev

    # analyse the last carry that did not end in a filled slot
    last_fail = None
    for a, b, i in carries:
        # a carry ends when lift drops below LIFT; check if the cup was released (gripper open) or dropped
        end = min(b, T - 1)
        if b >= T - 1:
            last_fail = ("held_to_end", a, b, i)
            continue
        opened_before = (~closed[max(a, end - 20):end + 1]).any()
        fell_from = lift[max(a, end - 30):end, i].max()
        rest = pos[min(T - 1, end + 60), i]
        lvl = round((rest[2] - TABLE_Z) / LEVEL)
        if not opened_before and not in_pyramid_zone(pos[end, i, :2]):
            last_fail = ("drop", a, b, i)
        elif in_pyramid_zone(rest[:2]) or opened_before:
            # placement: distance to nearest slot of that level
            cand = [k for k, (x, y, l) in SLOTS.items() if l == max(0, lvl)]
            dist = min(np.hypot(rest[0] - SLOTS[k][0], rest[1] - SLOTS[k][1]) for k in cand)
            last_fail = ("place", a, b, i, dist, lvl, tilt[min(T - 1, end + 60), i])
        else:
            last_fail = ("drop", a, b, i)

    # if a later lift of an upper level happened on a cup that was then knocked, prefer 撞倒
    if tipped and regressed:
        return "撞倒", f"{names[tipped[0]]} 在 {first_tip_time(tipped):.1f}s 倒下，progress {pmax}→{prog[-1]}", ev

    kind = last_fail[0]
    a, b, i = last_fail[1:4]
    ev["n_carries"] = len(carries)
    if kind == "held_to_end":
        if len(carries) >= 2:
            return "放置偏移", f"{names[i]} 拿到結束都沒放下；之前已搬過 {len(carries)-1} 次沒放成功", ev
        return "卡住或來回抖動", f"{names[i]} 在 {a/HZ:.1f}s 抬起後一直拿著直到結束、沒有放下", ev
    if kind == "drop":
        return "搬運掉落", f"{names[i]} 在搬運中（{a/HZ:.1f}–{b/HZ:.1f}s）夾爪未開就掉下", ev
    dist, lvl, tl = last_fail[4:]
    ev["place_err_cm"] = round(100 * dist, 1)
    ev["place_level"] = int(lvl)
    if tl > 15:
        return "放置偏移", f"{names[i]} 放在 level {lvl}、離槽位 {100*dist:.1f} cm，放下後傾倒 {tl:.0f}°", ev
    return "放置偏移", f"{names[i]} 放在 level {lvl}、離最近槽位 {100*dist:.1f} cm（容許 2.5/1.5 cm）", ev


def main():
    out = Path(sys.argv[1])
    rows = []
    for run in sys.argv[2:]:
        run = Path(run)
        name = run.parent.name
        for ep in sorted((run / "fail").glob("ep*")):
            if not (ep / "trajectory.npz").exists():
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
