"""Cup, pyramid and start-region geometry of the cup pyramid tasks, plus the per-slot success check.

This module is deliberately free of Isaac Lab and has no module-level torch import, so that

* ``scripts/assets/make_speed_cups.py`` can read the cup constants with only ``usd-core`` installed, and
* the unit tests (``tests/test_cup_pyramid_geometry.py``) run in the plain repository ``.venv``.

The torch functions import torch when they are called.

Coordinates are env-local (world position minus the env origin). A cup's root is the centre of its
mouth; the cups stand mouth down, so a cup resting on the counter has its root at ``TABLE_Z`` and a cup
at pyramid level ``k`` has its root at ``TABLE_Z + k * CUP_HEIGHT``.

Slots
-----
Slot numbers are the build order of the code policy. For the six-cup pyramid (row along x)::

            6               level 2
          4   5             level 1
        1   3   2           level 0   (slot 1 at -x, slot 2 at +x)

Slots 1, 2 and 3 are *anchored*: they must be near a fixed nominal xy. The upper slots are *relative*:
a cup fills slot 4 when it sits on the midpoint of the cups that actually fill slots 1 and 3, wherever
those are within their own tolerance. The three-cup pyramid is ``1 2`` on the counter and ``3`` on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# --- Cup (shared with scripts/assets/make_speed_cups.py; changing a value changes the .usda files) -------

CUP_HEIGHT = 0.095  # m, mouth to closed base; also the rise of one pyramid level
CUP_R_MOUTH = 0.0375  # outer radius at the mouth (on the counter when mouth down)
CUP_R_BASE = 0.028  # outer radius of the closed base (the top when mouth down); fits the 8 cm gripper
CUP_WALL = 0.002  # wall thickness of the visual mesh
CUP_BASE_T = 0.002  # thickness of the closed base of the visual mesh
CUP_MASS = 0.06  # kg
CUP_CENTER_OF_MASS_Z = 0.048  # a hollow cup's centre of mass; the solid hull alone would put it lower
CUP_MU_STATIC = 0.8
CUP_MU_DYNAMIC = 0.6
CUP_COLORS = {
    "red": (0.80, 0.05, 0.05),
    "orange": (0.95, 0.40, 0.02),
    "yellow": (0.95, 0.80, 0.05),
    "green": (0.05, 0.60, 0.15),
    "blue": (0.05, 0.25, 0.85),
    "purple": (0.45, 0.10, 0.70),
}

CUP_NAMES_6 = ("cup_red", "cup_orange", "cup_yellow", "cup_green", "cup_blue", "cup_purple")
CUP_NAMES_3 = ("cup_red", "cup_green", "cup_blue")

# --- Scene ---------------------------------------------------------------------------------------------

TABLE_Z = 0.875  # kitchen counter top (world z; the env origin has z = 0)
PYRAMID_CENTER = (9.00, 6.40)  # env-local xy of the pyramid's centre line; the bottom row runs along x
PYRAMID_SPACING = 0.079  # centre distance of neighbouring bottom cups: 7.5 cm mouth + 4 mm gap
SPAWN_Z = TABLE_Z + 0.002  # cups are dropped from 2 mm so they never start inside the counter


def level_z(level: int) -> float:
    """Nominal root z of a cup resting at pyramid ``level``."""
    return TABLE_Z + level * CUP_HEIGHT


# --- Layouts -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """One pyramid slot.

    ``index`` is the 1-based slot number (= build order of the code policy). ``supports`` are the slot
    numbers of the two cups this one rests on (empty for the bottom row). ``between`` is a hint for the
    code policy only: the nominal xy is the midpoint of these two slots, so the policy places the cup at
    the *measured* midpoint of the cups in them.
    """

    index: int
    nominal: tuple[float, float, float]
    level: int
    supports: tuple[int, ...] = ()
    anchored: bool = False
    between: tuple[int, int] | None = None


@dataclass(frozen=True)
class Layout:
    """A pyramid: its slots in build order, the bottom pairs whose spacing is checked, and an optional
    collinearity triple ``(end, middle, end)`` for the bottom row."""

    name: str
    slots: tuple[Slot, ...]
    bottom_pairs: tuple[tuple[int, int], ...]
    collinear: tuple[int, int, int] | None = None

    @property
    def num_slots(self) -> int:
        return len(self.slots)

    def slot(self, index: int) -> Slot:
        return self.slots[index - 1]


def _make_layout_6() -> Layout:
    cx, cy = PYRAMID_CENTER
    s = PYRAMID_SPACING
    return Layout(
        name="pyramid6",
        slots=(
            Slot(1, (cx - s, cy, level_z(0)), 0, anchored=True),
            Slot(2, (cx + s, cy, level_z(0)), 0, anchored=True),
            Slot(3, (cx, cy, level_z(0)), 0, anchored=True, between=(1, 2)),
            Slot(4, (cx - s / 2, cy, level_z(1)), 1, supports=(1, 3)),
            Slot(5, (cx + s / 2, cy, level_z(1)), 1, supports=(3, 2)),
            Slot(6, (cx, cy, level_z(2)), 2, supports=(4, 5)),
        ),
        bottom_pairs=((1, 3), (3, 2)),
        collinear=(1, 3, 2),
    )


def _make_layout_3() -> Layout:
    cx, cy = PYRAMID_CENTER
    s = PYRAMID_SPACING
    return Layout(
        name="pyramid3",
        slots=(
            Slot(1, (cx - s / 2, cy, level_z(0)), 0, anchored=True),
            Slot(2, (cx + s / 2, cy, level_z(0)), 0, anchored=True),
            Slot(3, (cx, cy, level_z(1)), 1, supports=(1, 2)),
        ),
        bottom_pairs=((1, 2),),
    )


LAYOUT_6 = _make_layout_6()
LAYOUT_3 = _make_layout_3()
LAYOUTS = {LAYOUT_6.name: LAYOUT_6, LAYOUT_3.name: LAYOUT_3}

# --- Start regions (cup-centre xy, env-local) ----------------------------------------------------------
# Rectangles (x_min, x_max, y_min, y_max). The first rectangle is the back strip along the backsplash; the
# deterministic fallback layout of the sampler spreads the cups along the first rectangle.
# All regions keep the cups clear of the pyramid site (x 8.88-9.12, y 6.36-6.44 with the cups' mouths)
# and inside the arm's reach.

# Training (in coverage): a back strip and two side strips, a U around the pyramid site.
TRAIN_REGIONS = (
    (8.685, 9.315, 6.585, 6.615),  # back
    (8.685, 8.715, 6.305, 6.585),  # left
    (9.285, 9.315, 6.305, 6.585),  # right
)
# Out of coverage (evaluation only): the same U, 1.5-3.5 cm wider on every side. It contains the training
# rectangles, which cover 37 % of its area, so about 63 % of the cups start outside the training region.
OOC_REGIONS = (
    (8.655, 9.345, 6.570, 6.630),  # back
    (8.655, 8.745, 6.270, 6.570),  # left
    (9.255, 9.345, 6.270, 6.570),  # right
)
MIN_CUP_SEPARATION = 0.09  # m between cup centres: the 7.5 cm mouth plus 1.5 cm, so the fingers fit between
SCATTER_TRIES_PER_CUP = 200  # rejection-sampling attempts per cup before the whole layout is restarted
SCATTER_LAYOUT_TRIES = 20  # layout restarts before the deterministic fallback

# --- Success tolerances --------------------------------------------------------------------------------
# The code policy places cups within 0.6 cm of their targets; every tolerance below is at least twice that.

# Bottom spacing, lower bound: two cups on the counter touch when their mouths (radius R_MOUTH) touch, at
# 2 * R_MOUTH = 7.5 cm. The 3 mm margin absorbs the 32-gon collider (its faces lie up to 0.2 mm inside the
# circle) and contact offsets, so touching cups still pass; overlapping cups cannot occur physically.
SPACING_MIN = 2 * CUP_R_MOUTH - 0.003  # 0.072
# Bottom spacing, upper bound: only a gap the upper cup cannot sit across fails. An upper cup sits on the
# midpoint of two supports a distance d apart. Its mouth rim (radius R_MOUTH, centred d/2 from each
# support's axis) reaches R_MOUTH + R_BASE - d/2 into each support's flat top (radius R_BASE). Beyond
# d = 2 * (R_MOUTH + R_BASE) the rim misses the tops and the cup drops between the supports. Below that
# the upper slots' own checks (height, tilt, xy, settle) decide whether the cup really sits there. With
# the 2.5 cm bottom anchor two filled bottom slots are at most 7.9 + 5 = 12.9 cm apart, so this bound
# never binds when every slot is filled. Until 2026-12-18 the bound was 9.5 cm (1.8 cm overlap kept).
SPACING_MAX = 2 * (CUP_R_MOUTH + CUP_R_BASE)  # 0.131
# Upper slots: at the nominal spacing the rim overlaps each support's top by R_MOUTH + R_BASE - s/2 = 2.6 cm;
# an offset of 1.5 cm along the row still leaves 1.1 cm on the far support.
XY_TOL = 0.015
# Anchored (bottom) slots: under half the slot pitch (s/2 = 3.95 cm), so one cup can never be within the
# tolerance of two bottom slots; loose enough for a policy that builds the row a little off centre.
BOTTOM_XY_TOL = 0.025
# Level: a resting cup is within a few mm of its nominal z (contact offsets, small tilt). 1.2 cm is far
# below half a level (4.75 cm), so a cup is never counted on the wrong level, and a cup that slid off one
# support (it drops and tilts) fails this check or the tilt check.
Z_TOL = 0.012
MAX_TILT_DEG = 15.0  # a straddling cup tilts a few degrees at most; a cup on one support tilts much more
SETTLE_TIME_S = 1.0  # the pyramid must hold, released, this long before it counts
MAX_SPEED = 0.05  # m/s, per cup: "at rest"
MIN_FINGER_OPENING = 0.03  # m per finger joint (fully open = 0.04): the gripper has let go
HELD_XY_DIST = 0.03  # m, cup axis to panda_hand xy distance under which a cup counts as held (fingers closed)
# ... and the panda_hand origin at most this far above the cup's closed top. This third condition goes beyond
# "fingers closed and hand above the cup" on purpose. A grasped cup has the hand about 6.3 cm above its top
# (TCP 10.3 cm below the hand, fingertips 4 cm below the top; even a grasp at the very top of the cup leaves
# the hand at most 10.3 cm above it). While the top cup (slot 6) is carried to its release height, the
# hand is about 25 cm above the top of the slot-3 cup straight below it, and the slot-4/5 cups are s/2 =
# 3.95 cm away in xy (outside HELD_XY_DIST). Without the z bound the slot-3 cup would count as held during
# the last placement, slots 3, 4 and 5 would drop out, and factor.slots_filled would fall from 5 to 2.
# 12 cm sits between the two cases with margin on both sides. Set it to float("inf") for the plain rule.
HELD_Z_MAX = 0.12
COLLINEAR_TOL = 0.01  # m, d13 + d32 - d12 for the 6-cup bottom row: rejects a bent row


@dataclass(frozen=True)
class Tolerances:
    spacing_min: float = SPACING_MIN
    spacing_max: float = SPACING_MAX
    xy_tol: float = XY_TOL
    bottom_xy_tol: float = BOTTOM_XY_TOL
    z_tol: float = Z_TOL
    max_tilt_deg: float = MAX_TILT_DEG
    settle_time_s: float = SETTLE_TIME_S
    max_speed: float = MAX_SPEED
    min_finger_opening: float = MIN_FINGER_OPENING
    held_xy_dist: float = HELD_XY_DIST
    held_z_max: float = HELD_Z_MAX
    collinear_tol: float = COLLINEAR_TOL

    @property
    def min_upright_cos(self) -> float:
        return math.cos(math.radians(self.max_tilt_deg))

    def as_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


DEFAULT_TOLERANCES = Tolerances()


# --- Torch functions -----------------------------------------------------------------------------------


def up_z_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """z component of each cup's axis in world frame; ``quat`` (..., 4) as (w, x, y, z). 1 = upright."""
    x, y = quat[..., 1], quat[..., 2]
    return 1.0 - 2.0 * (x * x + y * y)


def gripper_released(finger_pos: torch.Tensor, tol: Tolerances = DEFAULT_TOLERANCES) -> torch.Tensor:
    """(N,) bool: every finger joint is open by at least ``tol.min_finger_opening``. ``finger_pos`` (N, F)."""
    return (finger_pos >= tol.min_finger_opening).all(dim=-1)


def held_mask(
    cup_pos: torch.Tensor,
    hand_pos: torch.Tensor,
    finger_pos: torch.Tensor,
    tol: Tolerances = DEFAULT_TOLERANCES,
) -> torch.Tensor:
    """(N, C) bool: which cups are in the gripper.

    Args:
        cup_pos: (N, C, 3) env-local cup roots.
        hand_pos: (N, 3) env-local position of the ``panda_hand`` body.
        finger_pos: (N, F) finger joint positions, m.

    A cup is held when the gripper is not released (some finger joint below ``tol.min_finger_opening``),
    the cup's axis is within ``tol.held_xy_dist`` (xy) of the hand, and the hand is at most
    ``tol.held_z_max`` above the cup's closed top (``root z + CUP_HEIGHT``). The z bound keeps a cup that
    stands under a carried cup from counting as held; see the comment at ``HELD_Z_MAX``.
    """
    import torch

    near = torch.linalg.norm(cup_pos[..., :2] - hand_pos[:, None, :2], dim=-1) < tol.held_xy_dist
    near = near & (hand_pos[:, None, 2] - (cup_pos[..., 2] + CUP_HEIGHT) <= tol.held_z_max)
    return near & ~gripper_released(finger_pos, tol)[:, None]


def slots_filled(
    pos: torch.Tensor,
    up_z: torch.Tensor,
    speed: torch.Tensor,
    held: torch.Tensor,
    layout: Layout,
    tol: Tolerances = DEFAULT_TOLERANCES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which slots of ``layout`` are filled, and by which cup.

    Args:
        pos: (N, C, 3) env-local cup roots.
        up_z: (N, C) z of each cup's axis (see :func:`up_z_from_quat`).
        speed: (N, C) linear speed, m/s.
        held: (N, C) bool, cup is in the closed gripper.

    Returns:
        ``filled`` (N, n_slots) bool and ``assignment`` (N, n_slots) long: the cup index in slot k-1, or -1.

    A cup counts only if it is upright, slower than ``tol.max_speed``, not held, and within ``tol.z_tol``
    of the slot level's nominal z. An anchored slot takes the nearest such cup within ``tol.bottom_xy_tol``
    of its nominal xy. An upper slot needs both supports filled and takes the nearest cup within
    ``tol.xy_tol`` of the xy midpoint of the cups in the supports. The result depends only on where the
    cups are, not on the order they were placed in; each cup fills at most one slot.
    """
    import torch

    n, c = pos.shape[:2]
    dev = pos.device
    eligible = (up_z >= tol.min_upright_cos) & (speed <= tol.max_speed) & ~held
    filled = torch.zeros(n, layout.num_slots, dtype=torch.bool, device=dev)
    assignment = torch.full((n, layout.num_slots), -1, dtype=torch.long, device=dev)
    used = torch.zeros(n, c, dtype=torch.bool, device=dev)
    rows = torch.arange(n, device=dev)
    inf = torch.tensor(float("inf"), device=dev, dtype=pos.dtype)
    # Slots are listed in build order, so a slot's supports are always decided before the slot itself.
    for k, slot in enumerate(layout.slots):
        on_level = (pos[..., 2] - level_z(slot.level)).abs() <= tol.z_tol
        if slot.anchored:
            target = torch.tensor(slot.nominal[:2], device=dev, dtype=pos.dtype).expand(n, 2)
            radius = tol.bottom_xy_tol
            supported = torch.ones(n, dtype=torch.bool, device=dev)
        else:
            a, b = (s - 1 for s in slot.supports)
            supported = filled[:, a] & filled[:, b]
            ia, ib = assignment[:, a].clamp(min=0), assignment[:, b].clamp(min=0)
            target = (pos[rows, ia, :2] + pos[rows, ib, :2]) / 2.0
            radius = tol.xy_tol
        dist = torch.linalg.norm(pos[..., :2] - target[:, None, :], dim=-1)
        cand = eligible & ~used & on_level & (dist <= radius) & supported[:, None]
        best = torch.where(cand, dist, inf).argmin(dim=1)
        ok = cand.any(dim=1)
        filled[:, k] = ok
        assignment[:, k] = torch.where(ok, best, torch.full_like(best, -1))
        used[rows[ok], best[ok]] = True
    return filled, assignment


def pyramid_ok(
    pos: torch.Tensor,
    up_z: torch.Tensor,
    speed: torch.Tensor,
    held: torch.Tensor,
    layout: Layout,
    tol: Tolerances = DEFAULT_TOLERANCES,
) -> torch.Tensor:
    """(N,) bool: every slot filled, each bottom pair ``spacing_min``..``spacing_max`` apart and (6 cups)
    the bottom row straight (``d13 + d32 - d12 <= collinear_tol``). Arguments as :func:`slots_filled`."""
    import torch

    filled, assignment = slots_filled(pos, up_z, speed, held, layout, tol)
    ok = filled.all(dim=1)
    rows = torch.arange(pos.shape[0], device=pos.device)
    idx = assignment.clamp(min=0)

    def xy(slot: int) -> torch.Tensor:
        return pos[rows, idx[:, slot - 1], :2]

    def dist(a: int, b: int) -> torch.Tensor:
        return torch.linalg.norm(xy(a) - xy(b), dim=-1)

    for a, b in layout.bottom_pairs:
        d = dist(a, b)
        ok = ok & (d >= tol.spacing_min) & (d <= tol.spacing_max)
    if layout.collinear is not None:
        e1, m, e2 = layout.collinear
        ok = ok & (dist(e1, m) + dist(m, e2) - dist(e1, e2) <= tol.collinear_tol)
    return ok


# --- Start-state sampling ------------------------------------------------------------------------------


# Added to the episode seeds of the evaluation cfgs (eval/cup_pyramid*_eval.py), 0 for the recording cfgs.
# Without it, a dataset recorded with --seed 42 would start episode k exactly where evaluation episode k
# starts (scripts/rollout.py defaults to --seed 42), and the in-coverage eval would replay training starts.
# Two parts, because torch's CPU generator (mt19937) only uses the low 32 bits of its seed:
# * 2**31 changes those low 32 bits. An eval episode then shares its generator seed with an episode
#   recorded with the same --seed only if their reset counts differ by about 2**31 (101 is odd, so
#   101 * k = 2**31 mod 2**32 needs k = 2**31 mod 2**32), which never happens.
# * 2**62 makes the full seeds (the factor.episode_seed column) of eval episodes easy to tell apart:
#   recording gives seeds below 2**62 for any --seed under about 4.6e12 (generate.py's default, the Unix
#   time, is about 1.7e9).
# Recordings with a different --seed can still meet an eval seed modulo 2**32 by chance, as two
# recordings with different seeds can; the seed formula cannot rule that out with 32-bit generator seeds.
EVAL_SEED_OFFSET = (1 << 62) + (1 << 31)


def episode_seed(base_seed: int | None, reset_count: int, env_id: int, offset: int = 0) -> int:
    """Seed of one episode's private RNG: ``base * 1_000_003 + reset_count * 101 + env_id + offset``.

    ``base`` is ``cfg.seed`` (0 when unset); ``reset_count`` counts the resets of ``env_id`` from 0;
    ``offset`` is the cfg's ``episode_seed_offset`` (``EVAL_SEED_OFFSET`` in the eval cfgs, else 0). The
    value is wrapped into [0, 2**63) so it is a valid ``torch.Generator`` seed and fits an int64 column.
    """
    base = 0 if base_seed is None else int(base_seed)
    return (base * 1_000_003 + int(reset_count) * 101 + int(env_id) + int(offset)) % (1 << 63)


def make_generator(seed: int):
    """A private CPU ``torch.Generator``; the global torch / numpy / random state is not touched.

    Note: the CPU generator keeps only the low 32 bits of ``seed`` (seeds equal modulo 2**32 give the same
    draws). The mapping is left as is so that recorded ``--seed`` runs stay reproducible.
    """
    import torch

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


def fallback_points(region: tuple[float, float, float, float], num: int) -> list[tuple[float, float]]:
    """``num`` points evenly spaced along the long axis of ``region`` (on its centre line)."""
    x0, x1, y0, y1 = region
    if num == 1:
        return [((x0 + x1) / 2, (y0 + y1) / 2)]
    if x1 - x0 >= y1 - y0:
        yc = (y0 + y1) / 2
        return [(x0 + (x1 - x0) * i / (num - 1), yc) for i in range(num)]
    xc = (x0 + x1) / 2
    return [(xc, y0 + (y1 - y0) * i / (num - 1)) for i in range(num)]


def sample_scatter_xy(
    regions,
    num: int,
    min_separation: float,
    generator,
    occupied=(),
    tries_per_cup: int = SCATTER_TRIES_PER_CUP,
    layout_tries: int = SCATTER_LAYOUT_TRIES,
) -> tuple[list[tuple[float, float]], bool]:
    """Sample ``num`` cup-centre xy uniformly over the union of ``regions``, at least ``min_separation`` apart.

    Cups are drawn one after the other. Each draw picks a rectangle with probability proportional to its
    area, then a uniform point in it (so the density is uniform over the union; the regions are disjoint),
    and is rejected if it is closer than ``min_separation`` to an earlier cup or to a point of ``occupied``.
    After ``tries_per_cup`` rejections the layout restarts; after ``layout_tries`` restarts the function
    returns :func:`fallback_points` along the first region.

    Returns ``(points, used_fallback)``. All randomness comes from ``generator`` (a ``torch.Generator``).
    """
    import torch

    rects = torch.tensor([list(r) for r in regions], dtype=torch.float64)
    areas = (rects[:, 1] - rects[:, 0]) * (rects[:, 3] - rects[:, 2])
    min_sq = min_separation * min_separation
    fixed = [tuple(map(float, p)) for p in occupied]
    for _ in range(layout_tries):
        points: list[tuple[float, float]] = []
        for _ in range(num):
            for _ in range(tries_per_cup):
                r = int(torch.multinomial(areas, 1, generator=generator))
                u = torch.rand(2, generator=generator, dtype=torch.float64)
                x = float(rects[r, 0] + u[0] * (rects[r, 1] - rects[r, 0]))
                y = float(rects[r, 2] + u[1] * (rects[r, 3] - rects[r, 2]))
                if all((x - px) ** 2 + (y - py) ** 2 >= min_sq for px, py in points + fixed):
                    points.append((x, y))
                    break
            else:
                break  # this cup did not fit: restart the layout
        if len(points) == num:
            return points, False
    return fallback_points(tuple(regions[0]), num), True


def in_regions(x: float, y: float, regions, eps: float = 1e-9) -> bool:
    """True if (x, y) lies in one of the rectangles."""
    return any(r[0] - eps <= x <= r[1] + eps and r[2] - eps <= y <= r[3] + eps for r in regions)


def sample_perturbed_start(
    generator,
    num_cups: int,
    regions,
    min_separation: float = MIN_CUP_SEPARATION,
    x_offset_max: float = 0.006,
    y_offset_max: float = 0.006,
) -> list[tuple[float, float]]:
    """Start xy of every cup for the perturbed-start condition of the six-cup pyramid.

    Three cups, chosen at random, stand on slots 1, 2 and 3 with small offsets: slots 1 and 2 move outward
    along the row by U[0, ``x_offset_max``] (never inward: neighbouring bottom cups are only 4 mm apart)
    and by U[-``y_offset_max``, ``y_offset_max``] across it; slot 3 stands on the midpoint of the two plus
    its own y offset. The other cups are scattered over ``regions`` as in :func:`sample_scatter_xy`.
    Returns one (x, y) per cup index. All randomness comes from ``generator``.
    """
    import torch

    def u(lo: float, hi: float) -> float:
        return lo + (hi - lo) * float(torch.rand(1, generator=generator, dtype=torch.float64))

    order = torch.randperm(num_cups, generator=generator).tolist()
    (x1, y1, _), (x2, y2, _) = LAYOUT_6.slot(1).nominal, LAYOUT_6.slot(2).nominal
    p1 = (x1 - u(0.0, x_offset_max), y1 + u(-y_offset_max, y_offset_max))  # slot 1 is at -x: outward is -x
    p2 = (x2 + u(0.0, x_offset_max), y2 + u(-y_offset_max, y_offset_max))
    p3 = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0 + u(-y_offset_max, y_offset_max))
    rest, _ = sample_scatter_xy(regions, num_cups - 3, min_separation, generator, occupied=(p1, p2, p3))
    xy: list[tuple[float, float]] = [(0.0, 0.0)] * num_cups
    for cup, p in zip(order, [p1, p2, p3, *rest]):
        xy[cup] = p
    return xy


def sample_prebuilt_start(
    generator,
    cup_order,
    num_prebuilt: int,
    regions,
    min_separation: float = MIN_CUP_SEPARATION,
    x_offset_max: float = 0.004,
    y_offset_max: float = 0.004,
    upper_y_offset_max: float = 0.002,
    drop: float = 0.002,
    layout: Layout | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Start xyz of every cup when the first ``num_prebuilt`` slots of the six-cup pyramid are already built.

    Slot k (build order) holds ``cup_order[k - 1]``. Bottom slots 1 and 2 move outward along the row by
    U[0, ``x_offset_max``] and across it by U[-``y_offset_max``, ``y_offset_max``]; slot 3 stands on their
    midpoint plus its own y offset. An upper cup stands on the midpoint of its two supports, plus
    U[-``upper_y_offset_max``, ``upper_y_offset_max``] across the row, one level up. Every cup starts ``drop``
    above its resting height. The remaining cups of ``cup_order`` are scattered over ``regions`` as in
    :func:`sample_scatter_xy`, clear of the bottom row. All randomness comes from ``generator``.
    """
    import torch

    layout = LAYOUT_6 if layout is None else layout
    if not 0 <= num_prebuilt <= layout.num_slots or len(cup_order) != layout.num_slots:
        raise ValueError(f"num_prebuilt {num_prebuilt} / {len(cup_order)} cups for {layout.num_slots} slots")

    def u(lo: float, hi: float) -> float:
        return lo + (hi - lo) * float(torch.rand(1, generator=generator, dtype=torch.float64))

    xy: dict[int, tuple[float, float]] = {}
    for slot in layout.slots[:num_prebuilt]:
        nx, ny, _ = slot.nominal
        if slot.supports:
            (ax, ay), (bx, by) = xy[slot.supports[0]], xy[slot.supports[1]]
            xy[slot.index] = ((ax + bx) / 2.0, (ay + by) / 2.0 + u(-upper_y_offset_max, upper_y_offset_max))
        elif slot.between is not None:
            (ax, ay), (bx, by) = xy[slot.between[0]], xy[slot.between[1]]
            xy[slot.index] = ((ax + bx) / 2.0, (ay + by) / 2.0 + u(-y_offset_max, y_offset_max))
        else:  # bottom end: outward along the row (slot 1 is at -x)
            out = -1.0 if nx < PYRAMID_CENTER[0] else 1.0
            xy[slot.index] = (nx + out * u(0.0, x_offset_max), ny + u(-y_offset_max, y_offset_max))
    start: dict[str, tuple[float, float, float]] = {}
    for slot in layout.slots[:num_prebuilt]:
        start[cup_order[slot.index - 1]] = (*xy[slot.index], level_z(slot.level) + drop)
    rest = list(cup_order[num_prebuilt:])
    if rest:
        bottom = [xy[s.index] for s in layout.slots[:num_prebuilt] if s.level == 0]
        pts, _ = sample_scatter_xy(regions, len(rest), min_separation, generator, occupied=tuple(bottom))
        for name, (x, y) in zip(rest, pts):
            start[name] = (x, y, TABLE_Z + drop)
    return start


def settle_steps(settle_time_s: float, step_dt: float) -> int:
    """Consecutive control steps that make up ``settle_time_s`` (at least 1)."""
    # The small epsilon keeps 1.0 / (1 / 60) = 60.000000000000004 from rounding up to 61.
    return max(1, math.ceil(settle_time_s / step_dt - 1e-6))


@dataclass
class ProgressDebounce:
    """State of :func:`debounce_progress` for a batch of envs (all tensors (num_envs,) long)."""

    stable: torch.Tensor  # the debounced count returned to callers
    cand: torch.Tensor  # the raw count seen at the last update
    count: torch.Tensor  # consecutive updates the raw count has equalled ``cand``
    episode: torch.Tensor  # episode id (per-env reset count) at the last update


def debounce_progress(
    state: ProgressDebounce | None, raw: torch.Tensor, episode: torch.Tensor, hold_steps: int
) -> ProgressDebounce:
    """One update of the debounced slot count: a new raw count is taken once it has held ``hold_steps`` updates.

    Call it once per control step. ``episode`` is a per-env episode id that changes at every reset of that env
    (the reset count kept by ``mdp._episode_generators``). An env whose id changed since its last update has
    started a new episode: its raw count is taken at once, so a perturbed start begins at 3 and nothing carries
    over from the previous episode. The id, rather than the episode step, marks the new episode because the
    LeRobot recorder skips the first five steps of every episode (so the first update can come at step 6), and
    with several envs a previous episode may have been too short to leave a usable step count.
    """
    import torch

    raw = raw.to(torch.long)
    episode = episode.to(device=raw.device, dtype=torch.long)
    if state is None or state.stable.shape != raw.shape:
        return ProgressDebounce(raw.clone(), raw.clone(), torch.ones_like(raw), episode.clone())
    new_episode = episode != state.episode
    same = (raw == state.cand) & ~new_episode
    count = torch.where(same, state.count + 1, torch.ones_like(raw))
    take = (count >= hold_steps) | new_episode
    return ProgressDebounce(torch.where(take, raw, state.stable), raw.clone(), count, episode.clone())


# --- Light coverage grid ---------------------------------------------------------------------------------
#
# The Advanced Level proposal (A5) splits the evaluation light range into a 3 x 3 grid of equal cells:
# intensity 2500-8000 (rows) x colour temperature 3000-6500 K (columns). Base 100 was recorded with the
# narrow ranges 4500-5500 / 5300-5900 K, i.e. inside cells (1, 1) and (1, 2) only; the next 100 episodes
# draw their light from the other seven cells (LIGHT_GAP_CELLS), so the 200 together cover all nine.

LightCell = tuple[tuple[float, float], tuple[float, float]]
"""((intensity_lo, intensity_hi), (temperature_lo, temperature_hi))."""

LIGHT_GRID_INTENSITY = (2500.0, 8000.0)
LIGHT_GRID_TEMPERATURE = (3000.0, 6500.0)  # K
LIGHT_GRID_SIZE = 3
LIGHT_OOC_INTENSITY = (1500.0, 10000.0)  # out-of-coverage evaluation: wider than the grid on both axes
LIGHT_OOC_TEMPERATURE = (2500.0, 7500.0)  # K


def _grid_edges(lo: float, hi: float, n: int) -> list[float]:
    return [lo + (hi - lo) * k / n for k in range(n + 1)]


def light_grid_cells(
    intensity_range: tuple[float, float] = LIGHT_GRID_INTENSITY,
    temperature_range: tuple[float, float] = LIGHT_GRID_TEMPERATURE,
    n: int = LIGHT_GRID_SIZE,
) -> dict[tuple[int, int], LightCell]:
    """The ``n x n`` equal cells of the light grid, keyed by (intensity row, temperature column) from 0."""
    ie = _grid_edges(*intensity_range, n)
    te = _grid_edges(*temperature_range, n)
    return {(i, j): ((ie[i], ie[i + 1]), (te[j], te[j + 1])) for i in range(n) for j in range(n)}


def light_cell_index(
    intensity: float,
    temperature: float,
    intensity_range: tuple[float, float] = LIGHT_GRID_INTENSITY,
    temperature_range: tuple[float, float] = LIGHT_GRID_TEMPERATURE,
    n: int = LIGHT_GRID_SIZE,
) -> tuple[int, int] | None:
    """(row, column) of the cell holding a light sample, or ``None`` outside the grid. An edge belongs to the
    upper cell, except the grid's top edge, which belongs to the last cell."""

    def index(v: float, lo: float, hi: float) -> int | None:
        if v < lo or v > hi:
            return None
        return min(int((v - lo) / (hi - lo) * n), n - 1)

    i = index(intensity, *intensity_range)
    j = index(temperature, *temperature_range)
    return None if i is None or j is None else (i, j)


BASE100_LIGHT_CELLS = ((1, 1), (1, 2))
"""Cells the Base 100 lights fall in (4504-5492 / 5309-5895 K: 9 in (1, 1), 91 in (1, 2))."""
LIGHT_GAP_CELLS: tuple[LightCell, ...] = tuple(
    cell for key, cell in sorted(light_grid_cells().items()) if key not in BASE100_LIGHT_CELLS
)
"""The seven grid cells Base 100 left empty, in (row, column) order."""


def sample_light_from_cells(rng, cells) -> tuple[float, float]:
    """(intensity, temperature): a cell chosen uniformly from ``cells``, then a uniform point inside it.

    ``rng`` is a ``random.Random`` (private to the caller); exactly three draws per sample.
    """
    (ilo, ihi), (tlo, thi) = cells[rng.randrange(len(cells))]
    return rng.uniform(ilo, ihi), rng.uniform(tlo, thi)


# --- Which cup goes next -----------------------------------------------------------------------------------


def choose_next_cup(free, distance: dict[str, float], pick_order=None) -> str:
    """The cup the code policy fills the next slot with.

    Without ``pick_order``: the free cup nearest the slot's target (``distance[name]``, xy). With it: the first
    cup of ``pick_order`` that is still free, so slot 1 gets ``pick_order[0]`` and so on (cups already standing
    in a slot at the start, as in the perturbed-start evaluation, are skipped).
    """
    free = list(free)
    if not free:
        raise ValueError("no free cup left")
    if pick_order is not None:
        for name in pick_order:
            if name in free:
                return name
        raise ValueError(f"none of the free cups {free} is in pick_order {list(pick_order)}")
    return min(free, key=lambda name: distance[name])
