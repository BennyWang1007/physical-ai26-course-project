import json
import math
from typing import TypedDict

import numpy as np

from gap import NodeContext

CTR = 0.875
CUP_H = 0.095
HOVER = 1.20
GRASP_DZ = 0.08
SLOT_X = [8.917, 9.0, 9.083]
ROW_Y = 6.40
SPACING = 0.083
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple"]


class Output(TypedDict):
    state: str


class GraspFail(Exception):
    pass


def top_z(level):
    return CTR + CUP_H * (level + 1)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def mv(ctx, x, y, z, heading, speed=0.4, tol=0.004):
    rot = ctx.tool("robot.grasp_frame", close_heading_deg=heading)["rotation"]
    r = ctx.tool(
        "robot.move_to_pose",
        pose={"position": {"x": x, "y": y, "z": z}, "rotation": rot},
        speed=speed,
        tolerance=tol,
        max_steps=900,
    )
    if r["position_error_m"] > 0.02:
        raise RuntimeError(f"move to ({x:.3f},{y:.3f},{z:.3f}) failed: {r}")
    return r


def detect(ctx, cam, queries, level, near=None, radius=None):
    """Cups whose top is at the given level; each {x, y, score}."""
    cap = ctx.tool("camera.capture", camera=cam)
    rgb, depth, K, T = cap["rgb"], cap["depth_m"], cap["intrinsics"], cap["pose"]
    zt = top_z(level)
    found = []
    for q in queries:
        seg = ctx.tool("sam3.segment_text", image=rgb, query=q, max_results=8, threshold=0.3)
        for m, s in zip(seg["masks"], seg["scores"]):
            mm = np.asarray(m) > 0
            if mm.sum() < 80:
                continue
            d = ctx.tool(
                "geometry.deproject",
                depth_m=depth, intrinsics=K, pose=T,
                mask=mm.astype(np.uint8), stride=1,
            )
            pts = np.asarray(d["points"], dtype=float)
            if len(pts) < 30:
                continue
            zmax = float(np.percentile(pts[:, 2], 97))
            if abs(zmax - zt) > 0.03:
                continue
            top = pts[pts[:, 2] > zmax - 0.012]
            if len(top) < 10:
                continue
            c = (float(np.median(top[:, 0])), float(np.median(top[:, 1])))
            if near is not None and radius is not None and dist(c, near) > radius:
                continue
            for f in found:
                if dist((f["x"], f["y"]), c) < 0.04:
                    if s > f["score"]:
                        f.update(x=c[0], y=c[1], score=float(s))
                    break
            else:
                found.append({"x": c[0], "y": c[1], "score": float(s)})
    return found


def front_cups(ctx, level=0):
    return detect(ctx, "front", ["cup"] + [c + " cup" for c in COLOURS], level)


def measure(ctx, gx, gy, level, radius=0.05, heights=(HOVER,), heading=90, exclude=()):
    """Refine a cup position with the wrist camera from above; fall back to the guess."""
    for z in heights:
        mv(ctx, gx, gy, z, heading, 0.6, 0.012)
        for qs in (["cup"], [c + " cup" for c in COLOURS]):
            d = detect(ctx, "wrist", qs, level, near=(gx, gy), radius=radius)
            d = [f for f in d if all(dist((f["x"], f["y"]), e) > 0.05 for e in exclude)]
            if d:
                d.sort(key=lambda f: dist((f["x"], f["y"]), (gx, gy)))
                return d[0]["x"], d[0]["y"], True
    return gx, gy, False


def heading_options(cx, cy, others):
    """Closing headings, best first, at least 30 degrees apart."""
    scored = []
    for h in range(0, 180, 10):
        a = math.radians(h)
        c = (math.cos(a), math.sin(a))
        p = (-c[1], c[0])
        clear = 1.0
        for sgn in (-1, 1):
            for r in (0.040, 0.050):
                for t in (-0.012, 0.0, 0.012):
                    fx = cx + sgn * r * c[0] + t * p[0]
                    fy = cy + sgn * r * c[1] + t * p[1]
                    for o in others:
                        clear = min(clear, math.hypot(fx - o[0], fy - o[1]) - 0.035)
        scored.append((min(clear, 0.02) - 0.00005 * abs(h - 90), h))
    scored.sort(reverse=True)
    out = []
    for _, h in scored:
        if all(min(abs(h - o), 180 - abs(h - o)) >= 30 for o in out):
            out.append(h)
    return out


def grab(ctx, cup, others, attempt=0, confirmed=True):
    cx, cy = cup["x"], cup["y"]
    opts = heading_options(cx, cy, others)
    h = opts[attempt % len(opts)]
    heights = (HOVER, 1.08)
    mv(ctx, cx, cy, HOVER, h, 0.6, 0.012)
    rx, ry, found = measure(
        ctx, cx, cy, 0, radius=0.08 + 0.02 * attempt, heights=heights, heading=h
    )
    if not found:
        # the remembered spot may be stale: look wider, away from cups we know about
        rx, ry, found = measure(ctx, cx, cy, 0, radius=0.25, heading=h, exclude=others)
    if not found and not confirmed:
        raise GraspFail(f"not seen near ({cx:.3f},{cy:.3f})")
    if found:
        cx, cy = rx, ry
    gz = CTR + GRASP_DZ
    mv(ctx, cx, cy, gz + 0.05, h, 0.5, 0.01)
    r = mv(ctx, cx, cy, gz, h, 0.15)
    info = (
        f"({cx:.3f},{cy:.3f}) h={h} wrist={found} err={r['position_error_m']:.3f} "
        f"rot={r['rotation_error_deg']:.1f}"
    )
    if r["position_error_m"] > 0.012:
        mv(ctx, cx, cy, HOVER, h, 0.5, 0.012)
        raise GraspFail(f"unreachable {info}")
    ctx.tool("robot.close_gripper", steps=40)
    g = ctx.tool("robot.get_gripper")["position"]
    if g < 0.3:
        ctx.tool("robot.open_gripper", steps=20)
        mv(ctx, cx, cy, HOVER, h, 0.5, 0.012)
        raise GraspFail(f"missed {info} g={g:.2f}")
    mv(ctx, cx, cy, HOVER, h, 0.4, 0.012)
    g = ctx.tool("robot.get_gripper")["position"]
    if g < 0.3:
        ctx.tool("robot.open_gripper", steps=20)
        raise GraspFail(f"dropped {info} g={g:.2f}")


def place(ctx, x, y, level):
    zt = CTR + CUP_H * level + GRASP_DZ + 0.004
    mv(ctx, x, y, HOVER, 90, 0.6, 0.012)
    mv(ctx, x, y, zt + 0.04, 90, 0.35, 0.01)
    mv(ctx, x, y, zt, 90, 0.08)
    ctx.tool("robot.open_gripper", steps=30)
    ctx.tool("robot.wait", steps=10)
    mv(ctx, x, y, HOVER, 90, 0.4, 0.012)


def check_budget(ctx):
    if ctx.tool("robot.get_state")["steps_left"] < 250:
        raise RuntimeError("out of time")


def free_cups(ctx, st, exclude):
    """Unplaced cups: remembered positions plus any new front detection."""
    free = [tuple(p) for p in st.get("free", [])]
    conf = []
    for d in front_cups(ctx, 0):
        p = (d["x"], d["y"])
        if any(dist(p, e) < 0.065 for e in exclude):
            continue
        near = [f for f in free if dist(p, f) < 0.05]
        if near:
            # the cup may have been nudged since it was remembered: trust the current view
            free = [f for f in free if f not in near[:1]]
        free.append(p)
        conf.append(p)
    st["free"] = [list(p) for p in free]
    st["conf"] = [list(p) for p in conf]
    return free


def scan_free(ctx, exclude):
    """Look for cups from above at several spots (the front camera may be blocked)."""
    found = []
    for x, y in [(8.7, 6.35), (8.7, 6.65), (9.0, 6.65), (9.3, 6.65), (9.3, 6.35)]:
        mv(ctx, x, y, HOVER, 90, 0.6, 0.015)
        for d in detect(ctx, "wrist", ["cup"], 0):
            p = (d["x"], d["y"])
            if dist(p, (9.0, 6.0)) > 0.62:
                continue
            if any(dist(p, e) < 0.065 for e in exclude):
                continue
            if any(dist(p, f) < 0.05 for f in found):
                continue
            found.append(p)
    return found


def drop_free(st, p):
    st["free"] = [q for q in st["free"] if dist(q, p) > 0.01]


def fetch(ctx, st, tx, ty, exclude):
    """Pick up the unplaced cup nearest to (tx, ty)."""
    log = []
    for attempt in range(4):
        check_budget(ctx)
        free = free_cups(ctx, st, exclude)
        if not free:
            free = scan_free(ctx, exclude)
            st["free"] = [list(p) for p in free]
            st["conf"] = [list(p) for p in free]
            if not free:
                raise RuntimeError(f"no free cup visible; log={log}")
        # hardest (farthest from the pyramid) first, while the scene is still undisturbed
        free.sort(key=lambda p: -dist(p, (9.0, ROW_Y)))
        t = free[0]
        others = free[1:] + list(exclude)
        confirmed = any(dist(t, c) < 0.01 for c in st.get("conf", []))
        try:
            grab(ctx, {"x": t[0], "y": t[1]}, others, attempt, confirmed)
            drop_free(st, t)
            return
        except GraspFail as e:
            log.append(str(e))
            # the touched cup may have been pushed: forget its remembered spot and look again
            drop_free(st, t)
    raise RuntimeError(f"could not grasp a cup; log={log}")


def park_spot(obstacles):
    best, best_score = None, 0.0
    for i in range(-20, 21):
        for j in range(-10, 21):
            x, y = 9.0 + 0.02 * i, 6.15 + 0.02 * j
            if not 0.30 <= dist((x, y), (9.0, 6.0)) <= 0.52:
                continue
            if math.hypot(max(abs(x - 9.0) - 0.10, 0.0), abs(y - ROW_Y)) < 0.15:
                continue
            clear = min([dist((x, y), o) for o in obstacles] + [0.3])
            if clear > best_score:
                best, best_score = (x, y), clear
    if best is None or best_score < 0.10:
        raise RuntimeError("no free parking spot")
    return best


def clear_blockers(ctx, st, slots):
    log = []
    for attempt in range(6):
        check_budget(ctx)
        free = free_cups(ctx, st, [])
        blockers = [p for p in free if min(dist(p, s) for s in slots) < 0.09]
        if not blockers:
            return
        b = blockers[0]
        others = [p for p in free if p is not b]
        try:
            grab(ctx, {"x": b[0], "y": b[1]}, others, attempt)
        except GraspFail as e:
            log.append(str(e))
            continue
        drop_free(st, b)
        px, py = park_spot(others)
        place(ctx, px, py, 0)
        st["free"].append([px, py])
    raise RuntimeError(f"could not clear the pyramid site; log={log}")


def stage_bottom(ctx, st):
    slots = [(x, ROW_Y) for x in SLOT_X]
    st["free"] = []
    clear_blockers(ctx, st, slots)
    placed = []
    # centre first, then the two sides next to the measured centre cup
    fetch(ctx, st, 9.0, ROW_Y, placed)
    place(ctx, slots[1][0], slots[1][1], 0)
    cx, cy, _ = measure(ctx, slots[1][0], slots[1][1], 0)
    if dist((cx, cy), slots[1]) > 0.03:
        cx, cy = slots[1]
    placed.append((cx, cy))
    for sgn in (-1, 1):
        tx = min(max(cx + sgn * SPACING, 9.0 - 0.095), 9.0 + 0.095)
        fetch(ctx, st, tx, ROW_Y, placed)
        place(ctx, tx, ROW_Y, 0)
        placed.append((tx, ROW_Y))
    placed.sort()
    st["bottom"] = [list(p) for p in placed]


def stage_middle(ctx, st):
    bottom = [tuple(p) for p in st["bottom"]]
    meas = [measure(ctx, b[0], b[1], 0)[:2] for b in bottom]
    meas = [m if dist(m, b) < 0.04 else b for m, b in zip(meas, bottom)]
    st["bottom"] = [list(m) for m in meas]
    middle = []
    for i in range(2):
        mx = (meas[i][0] + meas[i + 1][0]) / 2
        my = (meas[i][1] + meas[i + 1][1]) / 2
        fetch(ctx, st, mx, my, meas)
        place(ctx, mx, my, 1)
        middle.append((mx, my))
    st["middle"] = [list(m) for m in middle]


def stage_top(ctx, st):
    mid = [tuple(p) for p in st["middle"]]
    meas = [measure(ctx, m[0], m[1], 1)[:2] for m in mid]
    meas = [m if dist(m, b) < 0.04 else b for m, b in zip(meas, mid)]
    tx = (meas[0][0] + meas[1][0]) / 2
    ty = (meas[0][1] + meas[1][1]) / 2
    fetch(ctx, st, tx, ty, [tuple(p) for p in st["bottom"]])
    place(ctx, tx, ty, 2)
    # the episode ends by itself once the pyramid holds; if we are still here, report what is seen
    ctx.tool("robot.wait", steps=90)
    seen = {
        lvl: [(round(d["x"], 3), round(d["y"], 3)) for d in front_cups(ctx, lvl)]
        for lvl in (0, 1, 2)
    }
    raise RuntimeError(f"incomplete: seen={seen} top=({tx:.3f},{ty:.3f})")


def run(ctx: NodeContext, stage: str, state: str) -> Output:
    st = json.loads(state or "{}")
    if stage == "bottom":
        stage_bottom(ctx, st)
    elif stage == "middle":
        stage_middle(ctx, st)
    elif stage == "top":
        stage_top(ctx, st)
    else:
        raise RuntimeError(f"unknown stage {stage}")
    return {"state": json.dumps(st)}
