# Gesture Lighting simulation

## Run the configuration checks

From the repository root, use Python 3.11 to set up the simulation on macOS.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r simulation/requirements.txt
.venv/bin/python -m pytest -q simulation/tests
```

A fresh checkout runs three checks against the synthetic files in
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
