# Gesture Lighting simulation

## Run the configuration checks

From the repository root, use Python 3.11 to set up the simulation on macOS.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r simulation/requirements.txt
.venv/bin/python -m pytest -q simulation/tests
```

A fresh checkout runs the tests against the synthetic files in
`simulation/config/examples/`. To use your own measurements, copy both files
once and edit the copies. The commands below preserve existing local files.

```sh
cp -n simulation/config/examples/body.json simulation/config/body.json
cp -n simulation/config/examples/room.json simulation/config/room.json
```

Git ignores the personal copies. Keep the examples synthetic. When either
local file exists, the tests require both and check each pair separately.

## Measurement conventions

- Use inches. Set the origin on the floor where the desk and right walls meet.
- Record positions as [x, y, z]. On the floor plan, x increases leftward,
  y toward the bed and z upward. Width, depth and height follow those axes.
- Lamp positions mark pointing targets. The standing lamp can also have an
  alternative target height for comparison.
- Measure shoulder height from the floor. For a straight arm, add upper arm,
  forearm and wrist-to-index-tip lengths to calculate reach.
- Use null for unknown or inapplicable optional measurements. Zero represents
  a measured value, such as the gap between two touching pieces of furniture.

## Check the upper-body measurements

```sh
.venv/bin/python simulation/skeleton.py
.venv/bin/python simulation/skeleton.py --example
```

The first command uses your local `body.json` when available. The second
always uses the example. Both print straight-arm reach, fingertip span and
the location of each joint along the shoulder line. You can check the span
by stretching both arms out to the sides and measuring between index tips.

`Skeleton.reference(body)` centers the model between the shoulders, facing
the desk wall (negative Y). Your left arm extends toward positive X. Both
arms use the same segment lengths and can bend independently. The straight
arms give us a reference for checking measurements before posing the body.

`skeleton.arm_points` returns a fresh array of shape `(2, 4, 3)`. The first
axis selects the person's left or right arm, in that order. The next selects
the shoulder, elbow, wrist or index fingertip. Each point holds XYZ in inches
relative to the shoulder midpoint. Place the reference in the room before
projecting the points into either camera.

## Calculate joint positions from angles

Forward kinematics starts at the midpoint between the shoulders. It uses
the torso orientation and each arm's angles to locate the elbow, wrist
and index fingertip in the room. All distances use inches and all angles
use degrees.

Run this example from the repository root. It uses your local body file
when available. The right arm reaches forward with a slight elbow bend
while the left arm hangs down. The shoulder position is illustrative.

```sh
(
  cd simulation || exit 1
  ../.venv/bin/python - <<'PYTHON'
import json

from kinematics import ArmAngles, forward_kinematics
from skeleton import CONFIG, BodyMeasurements

path = CONFIG / "body.json"
if not path.exists():
    path = CONFIG / "examples" / "body.json"

body = BodyMeasurements.from_config(json.loads(path.read_text()))
pose = forward_kinematics(
    body,
    shoulder_center=(60, 45, body.seated_shoulder_height),
    right=ArmAngles(elbow_deg=15),
)

print("Right shoulder, elbow, wrist and index tip in room XYZ")
print(pose.right.points.round(2))
PYTHON
)
```

The torso starts upright facing the desk. Apply `yaw_deg` to turn left,
then `lean_deg` to lean forward, then `tilt_deg` to lean sideways to the
left. Negative angles reverse each motion. With `lean_deg=-90`, a forward
reach points at the ceiling as it would when lying on your back.

Omit an arm to leave it alongside the torso. Pass `ArmAngles()` to reach
straight forward. Both arms share the same controls.

| Angle | Effect |
| --- | --- |
| `outward_deg` | Swing toward that arm's side. Use 90 on both sides for the T pose. |
| `elevation_deg` | Raise the upper arm from horizontal. Use -90 for down and 90 for up. |
| `twist_deg` | Rotate the elbow's bending plane. For a forward reach, 90 turns the bend inward. |
| `elbow_deg` | Bend from straight (0) toward a fully folded arm (180). |

The index finger stays aligned with the forearm. These are geometric
rotations. They preserve lengths even for poses that would be uncomfortable
or intersect furniture. The resulting `pose.arm_points` already contains
room coordinates and can go directly into either camera's `project` method.

## Inspect the room geometry

Run these commands from the repository root. The first uses a local room
when available and otherwise falls back to the example. Its output may
contain private measurements. The second always uses synthetic data.

```sh
.venv/bin/python simulation/room.py
.venv/bin/python simulation/room.py --example
```

The report shows floor vertices in order, furniture bounds and lamp centers.
Each furniture box extends from its minimum XYZ corner by its width, depth
and height. Shared faces are valid. Boxes are solid envelopes for layout
checks, so they overstate obstruction beneath open desks and keyboards.

Placement follows the bedroom layout in `build_room`. The dresser and bed
anchor opposite ends of the right wall. The chair sits at the desk center.
For a keyboard, set `layout.keyboard_offset_from_entrance_wall` to the
distance from the outer entrance wall to the keyboard's left edge.

For a wider entrance, supply `room.recess_start_y` and
`room.angled_corner_endpoints` as two XY points ordered from the entrance
wall to the bed wall. An optional top-level `estimates` object can supply
these same keys and `desk_chair_width` or `desk_chair_depth` when measured
values are null. Measurements take precedence.

## Explore the bedroom

From the repository root, open the viewer with the project's Python interpreter.

```sh
.venv/bin/python simulation/visualize.py
```

Drag with the left mouse button to rotate. Press **2** for the floor plan
and **1** to return to the same 3D angle.
Add `--example` to use the synthetic room.

The floor plan uses a 12-inch grid. Its origin is the upper-right corner.
Furniture numbers match the IDs in the room file. Orange letters mark lamp
targets, with their XYZ coordinates listed in inches. The 3D plot uses an
orthographic projection so distant objects retain their scale. Labels stay
visible through obstacles and can overlap from some angles. Use the plan
to check positions. These drawings do not model camera visibility.

To export a static picture, pass a filename to `--save`. The local config
directory is ignored by Git. Exports of your own room include its dimensions.

```sh
.venv/bin/python simulation/visualize.py --view plan --save simulation/config/plan.png
.venv/bin/python simulation/visualize.py --view 3d --save simulation/config/room.png
```

## Place a stereo camera pair

From the repository root, choose a mounting wall. Omit `--wall` to hide the cameras.

```sh
.venv/bin/python simulation/visualize.py --wall desk
.venv/bin/python simulation/visualize.py --wall left --view plan
```

The desk mount sits above the desk center. The left mount uses the straight
section before the doorway. The bed mount sits halfway between the bed edge
and standing lamp. The right mount sits halfway between the dresser and
bedside lamps. The initial 3D angle keeps the selected wall at the back.

L and R refer to the view **from the cameras**. When facing the bar you
see R on your left. The short teal arrows show the lens directions. The
simulation places the lens centers on the wall and checks that both fit on
the same straight segment. It does not check brackets, windows or doors.

The default bar has 24 inches between lenses and sits 84 inches above the
floor. Each lens looks straight into the room with a downward tilt that
reaches 48 inches above the floor halfway across the main room. Each lens
has its own aim point. This keeps the optical axes parallel so a visible
point has the same image row in both ideal cameras.

To try another setup, copy the shared defaults once and edit the local file.

```sh
cp -n simulation/config/examples/cameras.json simulation/config/cameras.json
```

`baseline_in` sets lens spacing, `height_in` sets mounting height and
`aim_height_in` controls tilt. The two cameras share the same resolution
and horizontal field of view. Use `--example` to load both the synthetic
room and the shared camera settings.

Press **3** in either view to compare all four mounting walls at once.
Match each pair and its aim arrows to the colored wall names at the top.
Press **3** again to restore the original pair or the room alone.

## Inspect the desk and closet corner

```sh
.venv/bin/python simulation/visualize.py --wall corner
.venv/bin/python simulation/visualize.py --view detail --corner-spacing 24
```

Press **4** in corner mode for a rotatable close-up and a scaled overhead
diagram. Press **1** to return to the full room. **3** compares the corner
against the desk, bed and right wall. The original `--wall left` option
remains a geometric reference above the center of the straight wall.

The closet dimensions come from `room.json`. Door leaves share the opening
equally. The pink path illustrates a vertical cable on the fixed strip next
to the desk wall. It continues along a support to the center of the bar.
The bottom of the path marks the floor, not a measured outlet location.

The `corner` settings in `cameras.json` specify a separate lens spacing,
distance above the door top, lens offsets from the two walls, downward tilt
and distance one lens extends past the opening edge. At fixed overhang,
changing the spacing also changes the horizontal viewing direction. The
measurement labels refer to optical centers. The door trim, camera housings
and support are illustrative. Door swing and mounting hardware clearance
still need to be checked in the room.

## Compare camera fields of view

```sh
.venv/bin/python simulation/visualize.py --wall corner --fov
.venv/bin/python simulation/visualize.py --wall desk --view plan --slice-height 55
```

With a pair selected, press **5** to show or hide its coverage. Use **1** for
the camera volumes and **2** for a horizontal slice through the room. Press
**[** or **]** to lower or raise the slice by one inch. The starting height
is 40 inches unless you specify `--slice-height`, which also enables coverage.
Comparing mounts or switching to the corner close-up hides the overlay.

Each camera's four image corners define rays into the room. Adjacent rays
bound the viewing pyramid. The 3D view draws the blue and orange sides of
those pyramids and the shared green slice. On the plan, green means both
frames include the point, blue means left only, orange means right only
and gray means neither. Furniture outlines and lamp markers locate objects
on the plan regardless of their height.

The percentage denominator is the entire room footprint, including furniture
and the entrance. The calculation checks image boundaries alone. It does
not test whether a wall, furniture or a person blocks the path to a lens.
The area percentages cannot predict gesture recognition accuracy.

## Analyze coverage across camera placements

Open the interactive comparison from the repository root.

```sh
.venv/bin/python simulation/analyze_coverage.py
```

Click a table cell to map its sample points. Green means both cameras
include the point, amber means one and red means neither. White areas in
the room are outside the selected sample. The dark line marks the bar.

- **1** compares the configured mounts. The left wall is a geometric reference
  even where the closet makes installation impractical.
- **2** varies horizontal field of view at the same resolution.
- **3** varies lens spacing. In the corner, fixing the overhang changes
  the bar angle as well. This changes both viewing direction and spacing.
- **4** varies height. Wall cameras keep the same aim height, changing tilt.
  The corner pair keeps its tilt relative to horizontal.

Select a mount in view 1 before pressing 2, 3 or 4. A dash indicates an
unavailable result. Select it to see why. The sweeps change one input at a
time around the selected mount's defaults. They do not combine settings.

### Interpreting the results

Each percentage counts grid points inside both image rectangles at the
specified shoulder height. The default grid uses half-inch cells. Desk
samples fill the chair footprint. The two bed samples use the half of the
mattress nearest the headboard. In `body.json`, `lying_shoulder_height` and
`upright_bed_shoulder_height` are optional heights above the floor. For
each missing or null value, the analysis estimates the shoulder height
using 7 inches above the mattress when lying down and 25 inches when upright.
Open floor excludes furniture and the entrance recess.
The entrance sample covers only the recess beyond the main room width.
The whole-room column includes all floor space at seated shoulder height.

This measures angular coverage of individual points. It cannot establish
whether a person's whole arm fits, whether anything blocks either lens or
whether a landmark detector can find a wrist. A wider field of view also
reduces the pixels devoted to a given object at fixed resolution.

For a finer grid, use `--step 0.25`. For local experiment settings, copy
`simulation/config/examples/coverage.json` to `simulation/config/coverage.json`.
Use `--example` to ignore personal configurations. The command below writes
a summary image and CSV into the Git-ignored local configuration directory.
The CSV contains counts for each zone, including missing and invalid cases.

```sh
.venv/bin/python simulation/analyze_coverage.py --save simulation/config/coverage.png --csv simulation/config/coverage.csv
```
