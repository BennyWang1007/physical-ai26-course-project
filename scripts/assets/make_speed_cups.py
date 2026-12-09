"""Generate the six speed-stacking cups used by HCIS-CupPyramid-SingleArm-v0.

The cups are authored from scratch (no Entry Level asset is reused): a tapered plastic cup standing
mouth-down. Each cup is one USDA file with

* root prim ``/cup`` at the centre of the mouth, +z pointing towards the closed base, so a cup resting
  on the counter has its root at the counter height and yaw does not matter;
* ``/cup/visual``: the hollow cup (2 mm wall, closed base), coloured with a UsdPreviewSurface
  (``inputs:diffuseColor``, which the recorder reads into ``object_color.<name>``);
* ``/cup/collision``: the closed outer frustum, invisible, convex-hull collider. A solid collider is
  intended: stacked cups rest on each other and never nest, which is what a 3-2-1 pyramid needs;
* RigidBodyAPI + MassAPI on the root and a physics material (friction) on the collider.

Run with any Python that has ``pxr``; the ``usd-core`` package is enough (no Isaac Sim needed):

    uv run --no-project --with usd-core python scripts/assets/make_speed_cups.py packages/simulator/assets/objects/speed_cups
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

# The cup constants live in the task's geometry module, shared with the env cfg and the code policy.
# Load that one file directly: importing it as ``simulator.tasks.cup_pyramid.geometry`` would run
# ``simulator/tasks/__init__.py``, which imports Isaac Lab. geometry.py itself needs only the standard library.
_GEOMETRY_PATH = (
    Path(__file__).resolve().parents[2] / "packages" / "simulator" / "src" / "simulator" / "tasks" / "cup_pyramid" / "geometry.py"
)
_spec = importlib.util.spec_from_file_location("_cup_pyramid_geometry", _GEOMETRY_PATH)
geometry = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = geometry  # dataclasses look the module up while building the classes
_spec.loader.exec_module(geometry)

# Geometry (m) and physics. Base Ø 5.6 cm fits the Franka gripper (8 cm max opening).
HEIGHT = geometry.CUP_HEIGHT
R_MOUTH = geometry.CUP_R_MOUTH
R_BASE = geometry.CUP_R_BASE
WALL = geometry.CUP_WALL
BASE_T = geometry.CUP_BASE_T
MASS = geometry.CUP_MASS  # kg
CENTER_OF_MASS_Z = geometry.CUP_CENTER_OF_MASS_Z  # a hollow cup's centre of mass; the solid hull alone would put it lower
MU_STATIC, MU_DYNAMIC = geometry.CUP_MU_STATIC, geometry.CUP_MU_DYNAMIC
N_VIS, N_COL = 64, 32  # 2 * N_COL + 2 hull points stays under PhysX's 64-vertex hull limit

COLORS = geometry.CUP_COLORS


def r_outer(z: float) -> float:
    """Outer radius at height z above the mouth (linear taper)."""
    return R_MOUTH + (R_BASE - R_MOUTH) * z / HEIGHT


def ring(r: float, z: float, n: int) -> list[Gf.Vec3f]:
    return [Gf.Vec3f(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]


def band(a: int, b: int, n: int) -> list[list[int]]:
    """Quads between ring a and ring b."""
    return [[a + i, a + (i + 1) % n, b + (i + 1) % n, b + i] for i in range(n)]


def fan(start: int, centre: int, n: int, up: bool) -> list[list[int]]:
    """Triangles closing a ring with a centre vertex, normal +z (up) or -z."""
    return [[start + i, start + (i + 1) % n, centre] if up else [start + (i + 1) % n, start + i, centre] for i in range(n)]


def set_mesh(mesh: UsdGeom.Mesh, pts: list[Gf.Vec3f], faces: list[list[int]]) -> None:
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(pts)))


def visual_mesh(stage: Usd.Stage, path: str, n: int = N_VIS) -> UsdGeom.Mesh:
    zi = HEIGHT - BASE_T
    pts = (
        ring(R_MOUTH, 0.0, n)  # 0: outer mouth
        + ring(R_BASE, HEIGHT, n)  # n: outer base edge
        + ring(r_outer(zi) - WALL, zi, n)  # 2n: inner ceiling
        + ring(R_MOUTH - WALL, 0.0, n)  # 3n: inner mouth
        + [Gf.Vec3f(0, 0, HEIGHT), Gf.Vec3f(0, 0, zi)]  # 4n: base centre, 4n+1: ceiling centre
    )
    faces = (
        band(0, n, n)  # outer wall
        + fan(n, 4 * n, n, up=True)  # closed base (on top when mouth-down)
        + fan(2 * n, 4 * n + 1, n, up=False)  # inner ceiling
        + band(2 * n, 3 * n, n)  # inner wall
        + band(3 * n, 0, n)  # mouth rim
    )
    mesh = UsdGeom.Mesh.Define(stage, path)
    set_mesh(mesh, pts, faces)
    return mesh


def collision_mesh(stage: Usd.Stage, path: str, n: int = N_COL) -> UsdGeom.Mesh:
    pts = ring(R_MOUTH, 0.0, n) + ring(R_BASE, HEIGHT, n) + [Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 0, HEIGHT)]
    faces = band(0, n, n) + fan(n, 2 * n + 1, n, up=True) + fan(0, 2 * n, n, up=False)
    mesh = UsdGeom.Mesh.Define(stage, path)
    set_mesh(mesh, pts, faces)
    mesh.MakeInvisible()  # not rendered; PhysX still collides with it
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    return mesh


def make_cup(out_path: Path, color: str) -> None:
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/cup")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(MASS)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, CENTER_OF_MASS_Z))

    vis = visual_mesh(stage, "/cup/visual")
    col = collision_mesh(stage, "/cup/collision")

    material = UsdShade.Material.Define(stage, f"/cup/Looks/{color}")
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[color]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(vis.GetPrim()).Bind(material)

    physics_material = UsdShade.Material.Define(stage, "/cup/Looks/PhysicsMaterial")
    pm = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    pm.CreateStaticFrictionAttr(MU_STATIC)
    pm.CreateDynamicFrictionAttr(MU_DYNAMIC)
    pm.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(col.GetPrim()).Bind(
        physics_material, UsdShade.Tokens.weakerThanDescendants, "physics"
    )
    stage.GetRootLayer().Save()


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "packages/simulator/assets/objects/speed_cups")
    out_dir.mkdir(parents=True, exist_ok=True)
    for color in COLORS:
        path = out_dir / f"cup_{color}.usda"
        if path.exists():
            path.unlink()
        make_cup(path, color)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
