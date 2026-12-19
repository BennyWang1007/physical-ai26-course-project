# Task: a six-cup pyramid

Six plastic cups stand mouth down on a kitchen counter. Stack them into a 3-2-1
pyramid, mouths down, at the pyramid site below. Which colour ends up where does
not matter.

This file describes what is the same in every episode. Where the cups are, and
everything else that changes between episodes, the policy has to find out with
the cameras in each episode. No tool reports a cup's pose.

## Scene (world frame, metres)

- **Counter top:** z = 0.875.
- **Robot:** one Franka Panda with a parallel gripper. Its base stands at
  (9.0, 6.0, 0.9) and faces +y, so the pyramid site is about 0.4 m in front of
  it. The arm starts each episode at its home pose with the gripper open.
- **TCP:** the point between the fingertips. `robot.move_to_pose` and
  `robot.get_ee_pose` use it. The fingers close along the hand's own y axis;
  `robot.grasp_frame` builds a downward hand orientation for a given closing
  direction.
- **Gripper:** opens to 8 cm between the fingers.
- **Cups:** red, orange, yellow, green, blue and purple, all alike: 9.5 cm tall,
  7.5 cm across at the mouth (on the counter when mouth down), 5.6 cm across at
  the closed base (the top when mouth down), 60 g. They start mouth down,
  scattered over the counter around the pyramid site, at least 9 cm apart
  centre to centre and within the arm's reach.
- **Cameras:** `front` is fixed beside the counter and looks along it; `wrist`
  is on the hand and looks along the fingers. Both give 640 x 480 RGB and
  depth with their calibration (`camera.capture`).
- **Wall cabinets:** hang over the back of the counter, undersides at z = 1.545.
  The arm's upper links stand well above the TCP, so over the back half of the
  cup area (y beyond about 6.45) the arm hits the cabinets once the TCP rises
  above about z = 1.25; a diagonal move from higher up can catch the arm
  earlier. Below that height the whole cup area is free. A blocked move ends
  early with `stalled` set.
- **Light:** its brightness and colour temperature change between episodes.

## The pyramid

A cup's position below is the centre of its mouth (its lowest point when mouth
down).

- **Bottom row:** three cups on the counter in a straight line along world x,
  centred on (9.00, 6.40): nominally at x = 8.921, 9.000 and 9.079, y = 6.40.
  Each must be within 2.5 cm of its nominal spot, and the row must be straight
  (within 1 cm). The gap between neighbours only has to let the cup above sit
  across it.
- **Middle row:** two cups, each resting on two neighbouring bottom cups: its
  centre within 1.5 cm (in x and y) of the midpoint of the two cups below it,
  one cup height (9.5 cm) above the counter.
- **Top:** one cup resting on the two middle cups, within 1.5 cm of their
  midpoint, 19 cm above the counter.

## Rule: no hard-coded placement targets

Do not place a cup at hard-coded coordinates. Only the three bottom-row spots
are given in world coordinates (above). Every other placement target, for the
middle row and the top cup, must be computed in each episode from where the
cameras show the cups below it to be, after they have been placed.

## Success

The episode succeeds when all six cups are in place as above, upright (tilted
less than 15 degrees), at rest, with no cup in the gripper and the gripper open,
and this has held for 1 second. The simulator checks this after every control
step; the episode ends as soon as it holds. Reaching an `end` node with status
success counts for nothing by itself.

## Time

The robot is controlled at 60 Hz. An episode may use at most 7800 control steps
(130 s); every motion, gripper action and wait counts, and `robot.get_state`
reports the steps left. Computation between motions (camera captures,
segmentation, your own code) takes no simulated time. When the graph finishes,
the simulator holds the arm still for 2 more seconds to see whether the pyramid
settles.
