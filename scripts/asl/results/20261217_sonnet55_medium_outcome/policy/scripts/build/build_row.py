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


def mv(ctx, x, y, z, rot, speed=0.6, tol=0.015):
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


def coarse_cups(ctx):
    cap = ctx.tool("camera.capture", camera="front")
    seg = ctx.tool("sam3.segment_text", image=cap["rgb"], query="cup", max_results=12, threshold=0.3)
    cam = np.asarray(cap["pose"], float)[:3, 3]
    out = []
    for m in seg["masks"]:
        d = ctx.tool("geometry.deproject", depth_m=cap["depth_m"], intrinsics=cap["intrinsics"],
                     pose=cap["pose"], mask=m, stride=1)
        p = np.asarray(d["points"], float)
        if len(p) < 30 or p[:, 2].max() > 1.01:
            continue
        p = p[(p[:, 2] > 0.885) & (p[:, 2] < 1.0)]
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


def step(ctx, level, k, tried):
    """One pick-and-place. Returns True when the level is already complete.

    Level 0 re-scans the pyramid area to see which bottom slots are filled.
    Upper levels trust the placement count k: a placed cup's rim hides the
    bottom tops, so scanning for them is unreliable.
    """
    if ctx.tool("robot.get_gripper")["position"] < 0.9:
        ctx.tool("robot.open_gripper")
    slots = [(CX, CY), (CX - SP, CY), (CX + SP, CY)]
    discs = [[], [], []]
    bottoms = []

    if level == 0:
        rot90 = ctx.tool("robot.grasp_frame", close_heading_deg=90.0)["rotation"]
        mv(ctx, CX, CY, TRAVEL_Z, rot90, tol=0.03)
        pts = depth_points(ctx, "wrist")
        discs = [find_discs(pts, l, CX, CY, 0.30, 0.20) for l in range(3)]
        bottoms = [nearest(s, [d for d in discs[0] if dist(d, s) < 0.010]) for s in slots]
        todo = [s for s, b in zip(slots, bottoms) if b is None]
        if not todo:
            return True
        target = todo[0]
    else:
        tgts = [(CX - SP / 2, CY), (CX + SP / 2, CY)]
        if level == 1:
            if k >= 2:
                return True
            target = tgts[k]
        else:
            if k >= 1:
                return True
            target = (CX, CY)

    # loose cups: (x, y, accurate)
    all_discs = [d for l in range(3) for d in discs[l]]
    loose = [(d[0], d[1], True) for d in discs[0]
             if all(dist(d, b) > 1e-9 for b in bottoms if b is not None)]
    for c in coarse_cups(ctx):
        if level > 0 and abs(c[0] - CX) < 0.17 and abs(c[1] - CY) < 0.06:
            continue  # a pyramid cup
        if all(dist(c, d) > 0.06 for d in all_discs):
            loose.append((c[0], c[1], False))
    if not loose:
        raise RuntimeError("no loose cups found")

    def n_failed(c):
        return sum(1 for t in tried if dist(c, t) < 0.03)

    cand = None
    if level == 0:
        blk = [c for c in loose if dist(c, target) < 0.085 and n_failed(c) < 2]
        if blk:
            cand = min(blk, key=lambda c: dist(c, target))
    if cand is None:
        def score(c):
            others = [o for o in loose if o is not c] + [d for d in all_discs]
            nn = min([dist(c, o) for o in others] + [0.15])
            return min(nn, 0.15) - 0.2 * dist(c, target) - 0.5 * n_failed(c)
        cand = max(loose, key=score)
    px, py, accurate = cand
    fails = n_failed(cand)
    tried.append((px, py))

    others = [o for o in loose if o is not cand] + all_discs
    nb = nearest((px, py), [o for o in others if dist((px, py), o) > 0.01])
    heading = 90.0
    if nb is not None and dist((px, py), nb) < 0.15:
        heading = math.degrees(math.atan2(nb[1] - py, nb[0] - px)) + 90.0
    heading += 45.0 * fails  # a repeated failure retries with a different grasp
    rot = ctx.tool("robot.grasp_frame", close_heading_deg=heading)["rotation"]

    mv(ctx, px, py, TRAVEL_Z, rot, tol=0.02)
    if not accurate:
        p2 = depth_points(ctx, "wrist")
        found = find_discs(p2, 0, px, py, 0.05, 0.05)
        if found:
            f = nearest((px, py), found)
            if dist(f, (px, py)) < 0.05:
                px, py = f
                mv(ctx, px, py, TRAVEL_Z, rot, speed=0.6, tol=0.01)
    mv(ctx, px, py, GRASP_Z + 0.05, rot, speed=0.5, tol=0.015)
    mv(ctx, px, py, GRASP_Z, rot, speed=0.2, tol=0.004)
    ctx.tool("robot.close_gripper", steps=35)
    g = ctx.tool("robot.get_gripper")["position"]
    if g < 0.3 or g > 0.97:
        raise RuntimeError(f"grasp failed (gripper {g:.2f})")
    mv(ctx, px, py, TRAVEL_Z, rot, speed=0.5, tol=0.03)
    g =ctx.tool("robot.get_gripper")["position"]
    if g < 0.3 or g > 0.97:
        raise RuntimeError("lost the cup while lifting")

    tx, ty = target
    rotp = ctx.tool("robot.grasp_frame", close_heading_deg=90.0)["rotation"]
    mv(ctx, tx, ty, TRAVEL_Z, rotp, tol=0.02)
    zt = CT + CH * level + GRIP_H + 0.003
    mv(ctx, tx, ty, zt + 0.05, rotp, speed=0.5, tol=0.015)
    mv(ctx, tx, ty, zt, rotp, speed=0.15, tol=0.004)
    ctx.tool("robot.open_gripper", steps=30)
    ctx.tool("robot.wait", steps=10)
    try:
        mv(ctx, tx, ty, TRAVEL_Z, rotp, speed=0.5, tol=0.03)
    except Exception:
        recover(ctx)  # the cup is already released; do not count it twice
    return False


def run(ctx: NodeContext, level: int = 0) -> Output:
    last = None
    k = 0
    tried = []  # pick positions of attempts that did not end in a placement
    for _ in range(MAX_ATTEMPTS):
        if ctx.tool("robot.get_state")["steps_left"] < 450:
            raise RuntimeError("out of steps")
        try:
            if step(ctx, level, k, tried):
                return {"placed": 3 - level}
            k += 1
            if tried:
                tried.pop()  # that attempt succeeded
        except Exception as e:  # retry from a clean state
            last = e
            recover(ctx)
        except Exception as e:  # retry from a clean state
            last = e
            recover(ctx)
    raise RuntimeError(f"level {level} not completed: {last}")
