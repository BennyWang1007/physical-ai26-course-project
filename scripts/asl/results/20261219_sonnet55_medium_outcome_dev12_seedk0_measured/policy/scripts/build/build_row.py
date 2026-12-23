import math
from typing import TypedDict

import numpy as np

from gap import NodeContext

CT = 0.875          # counter top
CH = 0.095          # cup height
GRIP_H = 0.07       # TCP height above the cup mouth while holding
GRASP_Z = CT + GRIP_H
TRAVEL_Z = 1.20     # below the cabinet limit (1.25)
CX, CY = 9.0, 6.40  # pyramid centre
SP = 0.086          # bottom row spacing
MAX_ATTEMPTS = 14


class Output(TypedDict):
    placed: int


def mv(ctx, x, y, z, rot, speed=0.6, tol=0.006):
    r = ctx.tool("robot.move_to_pose",
                 pose={"position": {"x": float(x), "y": float(y), "z": float(z)}, "rotation": rot},
                 speed=speed, tolerance=tol, max_steps=900)
    if not r["reached"] and r["position_error_m"] > 0.02:
        raise RuntimeError(f"move blocked at ({x:.3f},{y:.3f},{z:.3f}): err {r['position_error_m']:.3f}")
    return r


def depth_points(ctx, camera, stride=2):
    cap = ctx.tool("camera.capture", camera=camera)
    d = ctx.tool("geometry.deproject", depth_m=cap["depth_m"], intrinsics=cap["intrinsics"],
                 pose=cap["pose"], stride=stride)
    return np.asarray(d["points"], float)


def clusters(pts, cell=0.012):
    keys = np.floor(pts[:, :2] / cell).astype(int)
    cmap = {}
    for i, k in enumerate(map(tuple, keys)):
        cmap.setdefault(k, []).append(i)
    seen = set()
    out = []
    for k in cmap:
        if k in seen:
            continue
        stack = [k]
        seen.add(k)
        idx = []
        while stack:
            c = stack.pop()
            idx.extend(cmap[c])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (c[0] + dx, c[1] + dy)
                    if n in cmap and n not in seen:
                        seen.add(n)
                        stack.append(n)
        out.append(pts[idx])
    return out


def find_discs(pts, level, cx, cy, hx, hy):
    """Flat cup bases (mouth-down cups) of a pyramid level: list of (x, y)."""
    top = CT + CH * (level + 1)
    m = (np.abs(pts[:, 2] - top) < 0.012) & (np.abs(pts[:, 0] - cx) < hx) & (np.abs(pts[:, 1] - cy) < hy)
    p = pts[m]
    out = []
    if len(p) < 30:
        return out
    for c in clusters(p):
        if len(c) < 30:
            continue
        if (c[:, :2].max(0) - c[:, :2].min(0)).max() > 0.08:
            continue
        out.append((float(c[:, 0].mean()), float(c[:, 1].mean())))
    return out


def split(xy):
    span = xy.max(0) - xy.min(0)
    if span.max() < 0.10 or len(xy) < 40:
        return [xy]
    ax = int(np.argmax(span))
    c = np.array([xy[np.argmin(xy[:, ax])], xy[np.argmax(xy[:, ax])]], float)
    lab = np.zeros(len(xy), int)
    for _ in range(10):
        lab = np.argmin(((xy[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        for k in (0, 1):
            if (lab == k).any():
                c[k] = xy[lab == k].mean(0)
    return [xy[lab == 0], xy[lab == 1]]


def coarse_cups(ctx, excl=()):
    cap = ctx.tool("camera.capture", camera="front")
    seg = ctx.tool("sam3.segment_text", image=cap["rgb"], query="cup", max_results=12, threshold=0.3)
    cam = np.asarray(cap["pose"], float)[:3, 3]
    out = []
    for m in seg["masks"]:
        d = ctx.tool("geometry.deproject", depth_m=cap["depth_m"], intrinsics=cap["intrinsics"],
                     pose=cap["pose"], mask=m, stride=1)
        p = np.asarray(d["points"], float)
        if len(p) < 30:
            continue
        p = p[(p[:, 2] > 0.885) & (p[:, 2] < 1.0)]
        # drop points of cups already in the pyramid, which can share a mask with a loose cup
        for e in excl:
            if len(p):
                p = p[np.hypot(p[:, 0] - e[0], p[:, 1] - e[1]) > 0.045]
        if len(p) < 30:
            continue
        for part in split(p[:, :2]):
            if len(part) < 20:
                continue
            c = part.mean(0)
            v = c - cam[:2]
            n = np.linalg.norm(v)
            if n > 1e-6:
                c = c + 0.03 * v / n
            if 8.0 < c[0] < 10.0 and 5.7 < c[1] < 7.4:
                out.append((float(c[0]), float(c[1])))
    return out


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest(p, pts):
    best = None
    for q in pts:
        if best is None or dist(p, q) < dist(p, best):
            best = q
    return best


def recover(ctx):
    try:
        ctx.tool("robot.open_gripper")
        pose = ctx.tool("robot.get_ee_pose")["pose"]
        p = pose["position"]
        ctx.tool("robot.move_to_pose",
                 pose={"position": {"x": p["x"], "y": p["y"], "z": TRAVEL_Z}, "rotation": pose["rotation"]},
                 speed=0.2, max_steps=600)
    except Exception:
        pass


def step(ctx, level, state):
    """One pick-and-place. Returns True when the level is already complete."""
    rot90 = ctx.tool("robot.grasp_frame", close_heading_deg=90.0)["rotation"]
    if ctx.tool("robot.get_gripper")["position"] < 0.9:
        ctx.tool("robot.open_gripper")
    mv(ctx, CX, CY, TRAVEL_Z, rot90)
    pts = depth_points(ctx, "wrist")
    discs = [find_discs(pts, l, CX, CY, 0.30, 0.20) for l in range(3)]
    slots = [(CX, CY), (CX - SP, CY), (CX + SP, CY)]

    # level targets
    tol0 = 0.010 if level == 0 else 0.03
    if level == 0:
        bottoms = [nearest(s, [d for d in discs[0] if dist(d, s) < tol0]) for s in slots]
        todo = [s for s, b in zip(slots, bottoms) if b is None]
        if not todo:
            state["bottoms"] = sorted(bottoms)
            return True
        target = todo[0]
    else:
        # placed cups hide the bases below them, so use the positions measured
        # while the row was still fully visible
        if "bottoms" not in state:
            raise RuntimeError("bottom row not measured")
        bottoms = list(state["bottoms"])
        bl, bm, br = bottoms
        if level == 1:
            tgts = [((bl[0] + bm[0]) / 2, (bl[1] + bm[1]) / 2), ((bm[0] + br[0]) / 2, (bm[1] + br[1]) / 2)]
            todo = [t for t in tgts if not any(dist(t, d) < 0.03 for d in discs[1])]
            if not todo:
                state["mids"] = sorted(nearest(t, discs[1]) for t in tgts)
        else:
            mids = list(state.get("mids", []))
            # re-measure the middle cups: they may have settled after release
            fresh = [nearest(m, discs[1]) for m in mids]
            if len(mids) == 2 and all(f is not None and dist(f, m) < 0.03 for f, m in zip(fresh, mids)):
                mids = sorted(fresh)
                state["mids"] = mids
            if len(mids) < 2:
                raise RuntimeError("middle row not measured")
            t = ((mids[0][0] + mids[1][0]) / 2, (mids[0][1] + mids[1][1]) / 2)
            todo = [] if any(dist(t, d) < 0.03 for d in discs[2]) else [t]
        if not todo:
            return True
        target = todo[0]

    # loose cups: (x, y, accurate)
    known = list(state.get("bottoms", [])) + list(state.get("mids", [])) if level > 0 else []
    all_discs = [d for l in range(3) for d in discs[l]] + known
    loose = [(d[0], d[1], True) for d in discs[0]
             if all(dist(d, b) > 1e-9 for b in bottoms if b is not None)
             and all(dist(d, k) > 0.04 for k in known)]
    for c in coarse_cups(ctx, known):
        if all(dist(c, d) > 0.06 for d in all_discs):
            loose.append((c[0], c[1], False))
    if not loose:
        # fallback: any flat cup bases left in the wrist view away from the pyramid
        m = (np.abs(pts[:, 2] - (CT + CH)) < 0.012) & (np.abs(pts[:, 0] - CX) < 0.40) & (np.abs(pts[:, 1] - CY) < 0.30)
        for k in all_discs:
            m &= np.hypot(pts[:, 0] - k[0], pts[:, 1] - k[1]) > 0.045
        if m.sum() >= 30:
            for c in clusters(pts[m]):
                if len(c) < 30:
                    continue
                for part in split(c[:, :2]):
                    if len(part) >= 20:
                        cc = part.mean(0)
                        loose.append((float(cc[0]), float(cc[1]), False))
    if not loose:
        raise RuntimeError("no loose cups found")

    cand = None
    if level == 0:
        blk = [c for c in loose if dist(c, target) < 0.085]
        if blk:
            cand = min(blk, key=lambda c: dist(c, target))
    if cand is None:
        def score(c):
            others = [o for o in loose if o is not c] + [d for d in all_discs]
            nn = min([dist(c, o) for o in others] + [0.15])
            return min(nn, 0.15) - 0.2 * dist(c, target)
        cand = max(loose, key=score)
    px, py, accurate = cand

    others = [o for o in loose if o is not cand] + all_discs
    nb = nearest((px, py), [o for o in others if dist((px, py), o) > 0.01])
    heading = 90.0
    if nb is not None and dist((px, py), nb) < 0.15:
        heading = math.degrees(math.atan2(nb[1] - py, nb[0] - px)) + 90.0
    rot = ctx.tool("robot.grasp_frame", close_heading_deg=heading)["rotation"]

    mv(ctx, px, py, TRAVEL_Z, rot)
    if not accurate:
        p2 = depth_points(ctx, "wrist")
        found = find_discs(p2, 0, px, py, 0.05, 0.05)
        if found:
            f = nearest((px, py), found)
            if dist(f, (px, py)) < 0.05:
                px, py = f
                mv(ctx, px, py, TRAVEL_Z, rot, speed=0.3)
    mv(ctx, px, py, GRASP_Z + 0.05, rot, speed=0.3)
    mv(ctx, px, py, GRASP_Z, rot, speed=0.12, tol=0.003)
    ctx.tool("robot.close_gripper", steps=45)
    g = ctx.tool("robot.get_gripper")["position"]
    if g < 0.3 or g > 0.97:
        raise RuntimeError(f"grasp failed (gripper {g:.2f})")
    mv(ctx, px, py, TRAVEL_Z, rot, speed=0.45)
    g = ctx.tool("robot.get_gripper")["position"]
    if g < 0.3 or g > 0.97:
        raise RuntimeError("lost the cup while lifting")

    tx, ty = target
    rotp = ctx.tool("robot.grasp_frame", close_heading_deg=90.0)["rotation"]
    mv(ctx, tx, ty, TRAVEL_Z, rotp)
    zt = CT + CH * level + GRIP_H + 0.003
    mv(ctx, tx, ty, zt + 0.05, rotp, speed=0.3)
    mv(ctx, tx, ty, zt, rotp, speed=0.1, tol=0.003)
    ctx.tool("robot.open_gripper", steps=40)
    ctx.tool("robot.wait", steps=20)
    mv(ctx, tx, ty, TRAVEL_Z, rotp, speed=0.5)
    return False


def run(ctx: NodeContext, level: int = 0) -> Output:
    state = {}
    for lv in range(level, 3):
        last = None
        done = False
        for _ in range(MAX_ATTEMPTS):
            if ctx.tool("robot.get_state")["steps_left"] < 300:
                raise RuntimeError("out of steps")
            try:
                if step(ctx, lv, state):
                    done = True
                    break
            except Exception as e:  # retry from a clean state
                last = e
                recover(ctx)
        if not done:
            raise RuntimeError(f"level {lv} not completed: {last}")
    return {"placed": 6}
