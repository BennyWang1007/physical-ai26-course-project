from typing import TypedDict

from gap import NodeContext

SAFE_Z = 1.2


class Output(TypedDict):
    state: str


def run(ctx: NodeContext) -> Output:
    ctx.tool("robot.open_gripper")
    pose = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    # go straight up or down to the safe height, never diagonally under the cabinets
    r = ctx.tool(
        "robot.move_to_pose",
        pose={"position": {"x": pose["x"], "y": pose["y"], "z": SAFE_Z}},
        speed=0.3,
    )
    if r["position_error_m"] > 0.03:
        raise RuntimeError(f"cannot reach safe height: {r}")
    return {"state": "{}"}
