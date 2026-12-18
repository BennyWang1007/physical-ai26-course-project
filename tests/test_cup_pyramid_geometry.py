"""Unit tests for the cup pyramid geometry (slots, success check, start-state sampling); no simulator.

``geometry.py`` is loaded as a single file: importing it through ``simulator.tasks`` would import Isaac Lab.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_PATH = ROOT / "packages" / "simulator" / "src" / "simulator" / "tasks" / "cup_pyramid" / "geometry.py"
_spec = importlib.util.spec_from_file_location("_cup_pyramid_geometry_under_test", _PATH)
geo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = geo
_spec.loader.exec_module(geo)

L6, L3, TOL = geo.LAYOUT_6, geo.LAYOUT_3, geo.DEFAULT_TOLERANCES


def nominal(layout, error=None):
    """(1, n, 3) cup positions on the nominal slots of ``layout`` (+ optional per-slot xy error)."""
    pos = torch.tensor([[list(s.nominal) for s in layout.slots]], dtype=torch.float64)
    if error is not None:
        pos[0, :, :2] += torch.tensor(error, dtype=torch.float64)
    return pos


def state(pos, up_z=None, speed=None, held=None):
    n, c = pos.shape[:2]
    up_z = torch.ones(n, c, dtype=pos.dtype) if up_z is None else up_z
    speed = torch.zeros(n, c, dtype=pos.dtype) if speed is None else speed
    held = torch.zeros(n, c, dtype=torch.bool) if held is None else held
    return pos, up_z, speed, held


def filled(pos, layout=L6, **kw):
    return geo.slots_filled(*state(pos, **kw), layout, TOL)


def ok(pos, layout=L6, **kw):
    return geo.pyramid_ok(*state(pos, **kw), layout, TOL)


# --- layouts and tolerances ----------------------------------------------------------------------------


def test_layout_6_matches_the_slot_numbering():
    cx, cy = geo.PYRAMID_CENTER
    s = geo.PYRAMID_SPACING
    xs = [slot.nominal[0] for slot in L6.slots]
    assert xs == pytest.approx([cx - s, cx + s, cx, cx - s / 2, cx + s / 2, cx])
    assert [slot.level for slot in L6.slots] == [0, 0, 0, 1, 1, 2]
    assert [slot.supports for slot in L6.slots] == [(), (), (), (1, 3), (3, 2), (4, 5)]
    assert [slot.anchored for slot in L6.slots] == [True, True, True, False, False, False]
    assert L6.bottom_pairs == ((1, 3), (3, 2))
    for slot in L6.slots:
        assert slot.nominal[2] == pytest.approx(geo.TABLE_Z + slot.level * geo.CUP_HEIGHT)
        # supports are always earlier in build order
        assert all(sup < slot.index for sup in slot.supports)


def test_layout_3():
    cx, _ = geo.PYRAMID_CENTER
    s = geo.PYRAMID_SPACING
    assert [slot.nominal[0] for slot in L3.slots] == pytest.approx([cx - s / 2, cx + s / 2, cx])
    assert [slot.level for slot in L3.slots] == [0, 0, 1]
    assert L3.slot(3).supports == (1, 2)
    assert L3.bottom_pairs == ((1, 2),)


def test_tolerances_are_loose_enough_for_the_code_policy():
    s = geo.PYRAMID_SPACING
    assert TOL.spacing_min == pytest.approx(0.072)
    assert TOL.spacing_max == pytest.approx(0.131)
    # touching bottom cups (2 * R_MOUTH apart) pass; 1.2 cm too wide (two 6 mm errors) still passes
    assert TOL.spacing_min < 2 * geo.CUP_R_MOUTH and s + 0.012 < TOL.spacing_max
    assert TOL.bottom_xy_tol < s / 2
    assert TOL.xy_tol >= 2 * 0.006
    assert geo.settle_steps(1.0, 1 / 60) == 60
    assert geo.settle_steps(1.0, 1 / 30) == 30


# --- slots_filled --------------------------------------------------------------------------------------


def test_full_pyramid_is_filled_and_ok():
    f, a = filled(nominal(L6))
    assert f.all()
    assert a[0].tolist() == [0, 1, 2, 3, 4, 5]
    assert ok(nominal(L6)).item()


@pytest.mark.parametrize(
    "err",
    [
        # slot 1 and 2 errors along the row keep the bottom cups >= 2 * R_MOUTH apart (they cannot overlap)
        [(-0.006, -0.004), (0.006, 0.005), (0.004, 0.006), (-0.005, -0.006), (0.006, 0.0), (0.0, -0.006)],
        [(0.002, 0.006), (-0.002, -0.006), (0.0, 0.006), (0.006, 0.006), (-0.006, -0.006), (0.006, -0.006)],
        [(0.0, 0.0)] * 6,
    ],
)
def test_policy_sized_errors_pass(err):
    pos = nominal(L6)
    # As the code policy builds: slots 1 and 2 at their nominal xy, slot 3 at the midpoint of 1 and 2, upper
    # cups at the midpoints of their supports, each with a placement error of up to 6 mm.
    for slot in L6.slots:
        k = slot.index - 1
        ref = slot.supports or slot.between
        if ref:
            pos[0, k, :2] = (pos[0, ref[0] - 1, :2] + pos[0, ref[1] - 1, :2]) / 2
        pos[0, k, :2] += torch.tensor(err[k], dtype=pos.dtype)
    assert ok(pos).item()


def test_order_independence():
    pos = nominal(L6)
    perm = torch.tensor([4, 2, 5, 0, 3, 1])  # cup i of the permuted state sits on slot perm[i]+1
    f, a = filled(pos[:, perm])
    assert f.all()
    for k in range(6):
        assert perm[a[0, k]].item() == k
    assert ok(pos[:, perm]).item()


def test_held_cup_does_not_count():
    held = torch.zeros(1, 6, dtype=torch.bool)
    held[0, 5] = True
    f, a = filled(nominal(L6), held=held)
    assert f[0].tolist() == [True] * 5 + [False]
    assert a[0, 5].item() == -1
    assert not ok(nominal(L6), held=held).item()


# --- held ----------------------------------------------------------------------------------------------

CLOSED = torch.tensor([[0.012, 0.012]], dtype=torch.float64)  # fingers on a cup (below MIN_FINGER_OPENING)
OPEN = torch.tensor([[0.04, 0.04]], dtype=torch.float64)


def _top(pos, k):
    """z of cup ``k``'s closed top (mouth down: root z + CUP_HEIGHT)."""
    return pos[0, k, 2].item() + geo.CUP_HEIGHT


def test_grasped_cup_is_held():
    # Five cups built, the sixth lifted above the pyramid site with the hand 6.3 cm above its top.
    pos = nominal(L6)
    pos[0, 5] = torch.tensor([9.0, 6.6, 1.0], dtype=torch.float64)
    hand = torch.tensor([[9.0, 6.6, _top(pos, 5) + 0.063]], dtype=torch.float64)
    held = geo.held_mask(pos, hand, CLOSED)
    assert held[0].tolist() == [False] * 5 + [True]
    # Even a grasp at the very top of the cup (hand 10.3 cm above it) counts as held.
    hand[0, 2] = _top(pos, 5) + 0.103
    assert geo.held_mask(pos, hand, CLOSED)[0, 5].item()


def test_cup_under_a_carried_cup_is_not_held():
    # Placing slot 6: the top cup hangs 4 mm above its release height straight over slot 3. The hand is
    # about 25 cm above the slot-3 cup's top and within 3 cm of its axis in xy.
    pos = nominal(L6)
    pos[0, 5, 2] += 0.004
    hand = torch.tensor([[pos[0, 5, 0].item(), pos[0, 5, 1].item(), _top(pos, 5) + 0.063]], dtype=torch.float64)
    assert hand[0, 2].item() - _top(pos, 2) > 0.2
    held = geo.held_mask(pos, hand, CLOSED)
    assert held[0].tolist() == [False] * 5 + [True]
    # So slots 1-5 stay filled during the last placement (the plain rule would drop slots 3, 4 and 5).
    f, _ = filled(pos, held=held)
    assert f[0].tolist() == [True] * 5 + [False]
    plain = geo.Tolerances(held_z_max=float("inf"))
    assert geo.held_mask(pos, hand, CLOSED, plain)[0, 2].item()


def test_open_fingers_never_hold():
    pos = nominal(L6)
    for k in range(6):
        hand = torch.tensor([[pos[0, k, 0].item(), pos[0, k, 1].item(), _top(pos, k) + 0.063]], dtype=torch.float64)
        assert not geo.held_mask(pos, hand, OPEN).any()
    # One finger joint below the opening threshold is enough to count as not released.
    half = torch.tensor([[0.04, 0.02]], dtype=torch.float64)
    assert not geo.gripper_released(half).item()
    assert geo.gripper_released(OPEN).item()
    hand = torch.tensor([[pos[0, 0, 0].item(), pos[0, 0, 1].item(), _top(pos, 0) + 0.063]], dtype=torch.float64)
    assert geo.held_mask(pos, hand, half)[0].tolist() == [True] + [False] * 5


def test_cup_beside_the_hand_is_not_held():
    # Placing slot 4 (hand over x = cx - s/2): the slot-1 and slot-3 cups are s/2 = 3.95 cm away in xy.
    pos = nominal(L6)
    hand = torch.tensor([[pos[0, 3, 0].item(), pos[0, 3, 1].item(), _top(pos, 3) + 0.063]], dtype=torch.float64)
    held = geo.held_mask(pos, hand, CLOSED)
    assert held[0].tolist() == [False, False, False, True, False, False]


def test_tilted_or_moving_cup_does_not_count():
    up = torch.ones(1, 6, dtype=torch.float64)
    up[0, 0] = math.cos(math.radians(20.0))
    f, _ = filled(nominal(L6), up_z=up)
    # slot 1 is empty, so slot 4 (on 1 and 3) and slot 6 (on 4 and 5) are empty too
    assert f[0].tolist() == [False, True, True, False, True, False]
    speed = torch.zeros(1, 6, dtype=torch.float64)
    speed[0, 3] = 0.2
    f, _ = filled(nominal(L6), speed=speed)
    assert f[0].tolist() == [True, True, True, False, True, False]


def test_wrong_level_does_not_count():
    pos = nominal(L6)
    pos[0, 5, 2] -= 0.03  # top cup sunk by 3 cm
    f, _ = filled(pos)
    assert f[0].tolist() == [True] * 5 + [False]
    pos = nominal(L6)
    pos[0, 3, 2] = geo.TABLE_Z  # "middle-left" cup on the counter between slots 1 and 3
    f, _ = filled(pos)
    assert not f[0, 3].item()


def test_upper_cup_off_midpoint_does_not_count():
    pos = nominal(L6)
    pos[0, 3, 0] = L6.slot(1).nominal[0]  # stacked straight on slot 1 instead of straddling 1 and 3
    f, _ = filled(pos)
    assert not f[0, 3].item() and not f[0, 5].item()


def test_upper_slot_follows_the_measured_supports():
    pos = nominal(L6)
    pos[0, 0, 0] -= 0.010  # slot 1 cup 1 cm further out (still anchored)
    pos[0, 3, 0] -= 0.005  # slot 4 cup follows to the new midpoint
    f, _ = filled(pos)
    assert f.all()


def test_bottom_anchor_tolerance():
    pos = nominal(L6)
    pos[:, :, 0] += 0.03  # whole pyramid 3 cm off the site
    f, _ = filled(pos)
    assert not f.any()


def test_a_cup_fills_one_slot_only():
    # two cups on slot 1 (one exactly, one 1 cm off): only one may fill it; the other fills nothing
    pos = torch.tensor([[list(L3.slot(1).nominal), [L3.slot(1).nominal[0] + 0.01, *L3.slot(1).nominal[1:]],
                         list(L3.slot(2).nominal)]], dtype=torch.float64)
    f, a = filled(pos, layout=L3)
    assert f[0].tolist() == [True, True, False]
    assert a[0, :2].tolist() == [0, 2]
    assert sorted(x for x in a[0].tolist() if x >= 0) == [0, 2]


def test_three_cup_layout():
    assert ok(nominal(L3), layout=L3).item()
    f, a = filled(nominal(L3)[:, [2, 0, 1]], layout=L3)
    assert f.all() and a[0].tolist() == [1, 2, 0]
    held = torch.tensor([[False, False, True]])
    assert not ok(nominal(L3), layout=L3, held=held).item()


def test_batch_of_envs():
    good, bad = nominal(L6), nominal(L6)
    bad[0, 5, 2] += 0.05
    pos = torch.cat([good, bad, good])
    assert ok(pos).tolist() == [True, False, True]
    f, _ = filled(pos)
    assert f.sum(dim=1).tolist() == [6, 5, 6]


# --- pyramid_ok spacing and collinearity ---------------------------------------------------------------


def _with_bottom(x1, x3, x2, y3=None, y_ends=None):
    """A pyramid whose bottom row is at x1, x3, x2 (slot 3 at y3, the ends at y_ends) and whose upper cups
    sit on the midpoints."""
    cy = geo.PYRAMID_CENTER[1]
    y3 = cy if y3 is None else y3
    ye = cy if y_ends is None else y_ends
    b = [(x1, ye), (x2, ye), (x3, y3)]
    m4 = ((b[0][0] + b[2][0]) / 2, (b[0][1] + b[2][1]) / 2)
    m5 = ((b[2][0] + b[1][0]) / 2, (b[2][1] + b[1][1]) / 2)
    top = ((m4[0] + m5[0]) / 2, (m4[1] + m5[1]) / 2)
    pts = b + [m4, m5, top]
    levels = [0, 0, 0, 1, 1, 2]
    return torch.tensor([[[x, y, geo.level_z(lv)] for (x, y), lv in zip(pts, levels)]], dtype=torch.float64)


def test_spacing_too_wide_or_too_narrow():
    cx = geo.PYRAMID_CENTER[0]
    assert ok(_with_bottom(cx - 0.079, cx, cx + 0.079)).item()
    # 2 cm too wide on each side: every slot is still filled (within the 2.5 cm anchor), and the upper cups
    # can still sit on the midpoints, so it passes; only a gap the upper cup cannot sit across fails
    wide = _with_bottom(cx - 0.099, cx, cx + 0.099)
    assert filled(wide)[0].all() and ok(wide).item()
    # wider than 2 * (R_MOUTH + R_BASE) = 13.1 cm fails even with a looser bottom anchor
    loose = geo.Tolerances(bottom_xy_tol=0.06)
    too_wide = _with_bottom(cx - 0.135, cx, cx + 0.135)
    assert geo.slots_filled(*state(too_wide), L6, loose)[0].all()
    assert not geo.pyramid_ok(*state(too_wide), L6, loose).item()
    narrow = _with_bottom(cx - 0.070, cx, cx + 0.070)
    assert filled(narrow)[0].all() and not ok(narrow).item()


def test_bent_bottom_row_fails_collinearity():
    cx, cy = geo.PYRAMID_CENTER
    straight = _with_bottom(cx - 0.079, cx, cx + 0.079, y3=cy + 0.010)
    assert ok(straight).item()  # 1 cm off line: d13 + d32 - d12 = 1.3 mm
    # ends 2 cm in front, centre 2 cm behind (all within the 2.5 cm anchors): 4 cm off line, 19 mm
    bent = _with_bottom(cx - 0.079, cx, cx + 0.079, y3=cy + 0.020, y_ends=cy - 0.020)
    assert filled(bent)[0].all() and not ok(bent).item()


# --- start-state sampling ------------------------------------------------------------------------------


def _min_dist(points):
    return min(math.dist(p, q) for i, p in enumerate(points) for q in points[i + 1 :])


@pytest.mark.parametrize("regions", [geo.TRAIN_REGIONS, geo.OOC_REGIONS])
def test_scatter_membership_and_separation(regions):
    for seed in range(200):
        pts, fallback = geo.sample_scatter_xy(regions, 6, geo.MIN_CUP_SEPARATION, geo.make_generator(seed))
        assert not fallback
        assert len(pts) == 6
        assert all(geo.in_regions(x, y, regions) for x, y in pts)
        assert _min_dist(pts) >= geo.MIN_CUP_SEPARATION


def test_regions_stay_clear_of_the_pyramid():
    # every start point is more than a mouth diameter plus the anchor tolerance from every bottom slot
    for regions in (geo.TRAIN_REGIONS, geo.OOC_REGIONS):
        for x0, x1, y0, y1 in regions:
            for slot in L6.slots[:3]:
                sx, sy, _ = slot.nominal
                dx = max(x0 - sx, 0.0, sx - x1)
                dy = max(y0 - sy, 0.0, sy - y1)
                assert math.hypot(dx, dy) > 2 * geo.CUP_R_MOUTH + TOL.bottom_xy_tol


def test_scatter_uses_all_regions_by_area():
    counts = [0, 0, 0]
    for seed in range(300):
        pts, _ = geo.sample_scatter_xy(geo.TRAIN_REGIONS, 1, 0.09, geo.make_generator(seed))
        x, y = pts[0]
        counts[[geo.in_regions(x, y, [r]) for r in geo.TRAIN_REGIONS].index(True)] += 1
    areas = [(r[1] - r[0]) * (r[3] - r[2]) for r in geo.TRAIN_REGIONS]
    expected = [300 * a / sum(areas) for a in areas]
    assert all(abs(c - e) < 0.35 * e for c, e in zip(counts, expected))


def test_scatter_is_deterministic_and_leaves_the_global_rng_alone():
    torch.manual_seed(0)
    before = torch.rand(1).item()
    torch.manual_seed(0)
    a, _ = geo.sample_scatter_xy(geo.TRAIN_REGIONS, 6, 0.09, geo.make_generator(1234))
    after = torch.rand(1).item()
    b, _ = geo.sample_scatter_xy(geo.TRAIN_REGIONS, 6, 0.09, geo.make_generator(1234))
    c, _ = geo.sample_scatter_xy(geo.TRAIN_REGIONS, 6, 0.09, geo.make_generator(1235))
    assert a == b and a != c
    assert before == after


def test_scatter_fallback():
    tiny = ((9.0, 9.001, 6.6, 6.601),)  # cannot hold two cups 9 cm apart
    pts, fallback = geo.sample_scatter_xy(tiny, 2, 0.09, geo.make_generator(0), tries_per_cup=5, layout_tries=2)
    assert fallback and pts == geo.fallback_points(tiny[0], 2)
    pts = geo.fallback_points(geo.TRAIN_REGIONS[0], 6)
    assert all(geo.in_regions(x, y, geo.TRAIN_REGIONS) for x, y in pts)
    assert _min_dist(pts) >= geo.MIN_CUP_SEPARATION


def test_episode_seed():
    assert geo.episode_seed(None, 0, 0) == 0
    assert geo.episode_seed(7, 2, 1) == 7 * 1_000_003 + 2 * 101 + 1
    assert 0 <= geo.episode_seed(-5, 0, 0) < 2**63
    big = geo.episode_seed(1_765_000_000, 10_000, 3)  # a time-based --seed
    assert 0 <= big < 2**63
    geo.make_generator(big)  # valid generator seed


def test_eval_seed_offset_keeps_eval_and_training_starts_apart():
    # The eval cfgs add EVAL_SEED_OFFSET; scripts/rollout.py runs them with --seed 42 by default.
    off = geo.EVAL_SEED_OFFSET
    assert geo.episode_seed(42, 5, 0, off) == geo.episode_seed(42, 5, 0) + off
    train = {geo.episode_seed(s, r, 0) for s in (0, 1, 42, 1_765_000_000) for r in range(50)}
    evals = {geo.episode_seed(42, r, 0, off) for r in range(50)}
    assert not train & evals
    assert max(train) < off <= min(evals) < 2**63
    # torch's CPU generator uses only the low 32 bits of the seed, so those must differ too (same --seed 42,
    # several envs and many resets).
    low = lambda seeds: {x % 2**32 for x in seeds}  # noqa: E731
    train42 = {geo.episode_seed(42, r, e) for r in range(2000) for e in range(4)}
    eval42 = {geo.episode_seed(42, r, e, off) for r in range(2000) for e in range(4)}
    assert not low(train42) & low(eval42)
    a = geo.sample_scatter_xy(geo.TRAIN_REGIONS, 6, geo.MIN_CUP_SEPARATION, geo.make_generator(geo.episode_seed(42, 0, 0)))
    b = geo.sample_scatter_xy(
        geo.TRAIN_REGIONS, 6, geo.MIN_CUP_SEPARATION, geo.make_generator(geo.episode_seed(42, 0, 0, off))
    )
    assert a[0] != b[0]


def test_perturbed_start():
    for seed in range(100):
        xy = geo.sample_perturbed_start(geo.make_generator(seed), 6, geo.TRAIN_REGIONS)
        assert xy == geo.sample_perturbed_start(geo.make_generator(seed), 6, geo.TRAIN_REGIONS)
        pos = torch.tensor([[[x, y, geo.SPAWN_Z] for x, y in xy]], dtype=torch.float64)
        f, a = filled(pos)
        assert f[0].tolist() == [True, True, True, False, False, False]
        p1, p2, p3 = (xy[a[0, k]] for k in range(3))
        assert L6.slot(1).nominal[0] - 0.006 <= p1[0] <= L6.slot(1).nominal[0]  # outward only
        assert L6.slot(2).nominal[0] <= p2[0] <= L6.slot(2).nominal[0] + 0.006
        assert p3[0] == pytest.approx((p1[0] + p2[0]) / 2)
        assert abs(p3[1] - (p1[1] + p2[1]) / 2) <= 0.006
        rest = [p for i, p in enumerate(xy) if i not in a[0, :3].tolist()]
        assert all(geo.in_regions(x, y, geo.TRAIN_REGIONS) for x, y in rest)
        assert _min_dist(xy) >= geo.PYRAMID_SPACING - 1e-9


# --- debounced progress (factor.step_index / factor.slots_filled) -------------------------------------------


def _run_debounce(raws, episodes, hold=6):
    st, out = None, []
    for r, e in zip(raws, episodes):
        st = geo.debounce_progress(st, torch.tensor([r]), torch.tensor([e]), hold)
        out.append(int(st.stable[0]))
    return out


def test_debounce_ignores_short_flicker_and_takes_held_changes():
    raws = [0] * 5 + [1, 0, 1, 1] + [1] * 6 + [0, 0] + [1] * 3
    out = _run_debounce(raws, [1] * len(raws))
    assert out[:9] == [0] * 9  # the single 1 and the first 1, 1 do not hold six updates
    first_one = out.index(1)
    assert first_one == 12 and all(v == 1 for v in out[first_one:])  # 1 held from update 7 to 12; 0, 0 ignored


def test_debounce_new_episode_takes_raw_at_once():
    # Episode 1 ends at 6; episode 2's raw count is 0 from its first update on (however late that comes).
    assert _run_debounce([6] * 10 + [0] * 3, [1] * 10 + [2] * 3) == [6] * 10 + [0, 0, 0]


def test_debounce_new_episode_after_a_very_short_one():
    # Episode 2 lasts two updates with raw 3; episode 3 must not inherit them.
    assert _run_debounce([6, 6, 3, 3, 0, 0], [1, 1, 2, 2, 3, 3]) == [6, 6, 3, 3, 0, 0]


def test_debounce_perturbed_start_begins_at_three():
    assert _run_debounce([3, 3, 4], [5, 5, 5]) == [3, 3, 3]


def test_debounce_per_env():
    st = geo.debounce_progress(None, torch.tensor([2, 5]), torch.tensor([1, 1]), 6)
    st = geo.debounce_progress(st, torch.tensor([3, 0]), torch.tensor([1, 2]), 6)  # env 1 restarted
    assert st.stable.tolist() == [2, 0]


# --- Light coverage grid ---------------------------------------------------------------------------------


def test_light_grid_cells_are_equal_thirds():
    cells = geo.light_grid_cells()
    assert len(cells) == 9
    (i0, t0), (i2, t2) = cells[(0, 0)], cells[(2, 2)]
    assert i0[0] == 2500.0 and i2[1] == 8000.0 and t0[0] == 3000.0 and t2[1] == 6500.0
    assert cells[(1, 1)][0] == pytest.approx((2500 + 5500 / 3, 2500 + 2 * 5500 / 3))
    assert cells[(1, 2)][1] == pytest.approx((3000 + 2 * 3500 / 3, 6500.0))


def test_light_cell_index_edges_and_outside():
    assert geo.light_cell_index(2500.0, 3000.0) == (0, 0)
    assert geo.light_cell_index(8000.0, 6500.0) == (2, 2)  # the top edge belongs to the last cell
    assert geo.light_cell_index(5000.0, 5600.0) == (1, 2)  # a typical Base 100 light
    assert geo.light_cell_index(5000.0, 5300.0) == (1, 1)
    assert geo.light_cell_index(2499.0, 4000.0) is None
    assert geo.light_cell_index(5000.0, 6501.0) is None


def test_base100_light_ranges_fall_in_the_base100_cells():
    for i in (4500.0, 5500.0):
        for t in (5300.0, 5900.0):
            assert geo.light_cell_index(i, t) in geo.BASE100_LIGHT_CELLS


def test_light_gap_cells_are_the_other_seven():
    grid = geo.light_grid_cells()
    assert len(geo.LIGHT_GAP_CELLS) == 7
    gap_keys = {k for k, c in grid.items() if c in geo.LIGHT_GAP_CELLS}
    assert gap_keys == set(grid) - set(geo.BASE100_LIGHT_CELLS)


def test_sample_light_from_cells_stays_in_the_gap_and_covers_it():
    import random

    rng = random.Random(0)
    seen = {}
    for _ in range(2000):
        i, t = geo.sample_light_from_cells(rng, geo.LIGHT_GAP_CELLS)
        key = geo.light_cell_index(i, t)
        assert key is not None and key not in geo.BASE100_LIGHT_CELLS
        seen[key] = seen.get(key, 0) + 1
    assert len(seen) == 7 and min(seen.values()) > 200  # about 2000 / 7 = 286 each


def test_sample_light_from_cells_is_reproducible():
    import random

    a = [geo.sample_light_from_cells(random.Random("7:rect_light:cells"), geo.LIGHT_GAP_CELLS) for _ in range(3)]
    b = [geo.sample_light_from_cells(random.Random("7:rect_light:cells"), geo.LIGHT_GAP_CELLS) for _ in range(3)]
    assert a == b



# --- Next cup ---------------------------------------------------------------------------------------------


def test_choose_next_cup_nearest_without_order():
    dist = {"cup_red": 0.20, "cup_blue": 0.18, "cup_green": 0.30}
    assert geo.choose_next_cup(["cup_red", "cup_blue", "cup_green"], dist) == "cup_blue"


def test_choose_next_cup_follows_the_order():
    order = geo.CUP_NAMES_6
    free = list(order)
    dist = {name: 1.0 - 0.1 * k for k, name in enumerate(order)}  # purple nearest, red farthest
    picked = []
    while free:
        cup = geo.choose_next_cup(free, dist, order)
        picked.append(cup)
        free.remove(cup)
    assert picked == list(order)


def test_choose_next_cup_skips_cups_already_in_place():
    order = geo.CUP_NAMES_6
    free = ["cup_yellow", "cup_purple", "cup_blue"]  # red, orange, green already stand in slots
    assert geo.choose_next_cup(free, {}, order) == "cup_yellow"


def test_choose_next_cup_errors():
    with pytest.raises(ValueError):
        geo.choose_next_cup([], {}, None)
    with pytest.raises(ValueError):
        geo.choose_next_cup(["cup_red"], {}, ("cup_blue",))


# --- Pre-built start (last-cup curriculum) -----------------------------------------------------------------


def _prebuilt(seed, n=5):
    return geo.sample_prebuilt_start(geo.make_generator(seed), geo.CUP_NAMES_6, n, geo.TRAIN_REGIONS)


def test_prebuilt_start_fills_the_first_slots_and_passes_the_check():
    for seed in range(20):
        start = _prebuilt(seed)
        pos = torch.tensor([[list(start[c]) for c in geo.CUP_NAMES_6]], dtype=torch.float64)
        pos[..., 2] -= 0.002  # resting, after the 2 mm drop
        filled, assignment = geo.slots_filled(*state(pos), L6, TOL)
        assert filled[0, :5].all() and not filled[0, 5]
        assert [geo.CUP_NAMES_6[int(assignment[0, k])] for k in range(5)] == list(geo.CUP_NAMES_6[:5])


def test_prebuilt_start_last_cup_is_scattered_in_the_region():
    for seed in range(20):
        x, y, z = _prebuilt(seed)["cup_purple"]
        assert geo.in_regions(x, y, geo.TRAIN_REGIONS)
        assert z == pytest.approx(geo.TABLE_Z + 0.002)


def test_prebuilt_start_upper_cups_rest_on_their_supports():
    start = _prebuilt(3)
    red, orange, yellow, green, blue = (start[c] for c in geo.CUP_NAMES_6[:5])
    assert green[0] == pytest.approx((red[0] + yellow[0]) / 2) and blue[0] == pytest.approx((yellow[0] + orange[0]) / 2)
    assert green[2] == pytest.approx(geo.level_z(1) + 0.002)
    assert abs(green[1] - (red[1] + yellow[1]) / 2) <= 0.002 + 1e-9


def test_prebuilt_start_is_reproducible_and_validates():
    assert _prebuilt(7) == _prebuilt(7)
    with pytest.raises(ValueError):
        _prebuilt(0, n=7)
