"""Explore an upper-body pose and its pointing direction in the 3D bedroom.

Run .venv/bin/python simulation/pose_view.py from the project root.
Click the controls or press 1–5 for poses, Tab for the other arm, Space
for rest, T for the next lamp and [ or ] for a different sample.
Press J to cycle through human aim offsets on the same gesture.
Press B to compare a bent elbow with a straight reach on the same sample.
Press V to switch between the room and the two camera projections.
With a stereo pair, press N to cycle through 0, 2, 5, 10 and 20 px of noise.
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from anatomy import DEFAULT_LIMITS, Torso, head_geometry
from closet_view import draw_closet
from direction import angular_error_deg, forearm_ray
from human_aim import AIM_LEVELS_DEG, AimVariation, closest_aim_point, miss_distance
from lamp_selection import Decision, SelectionRules, add_selection_arguments
from landmark_noise import LandmarkNoise, NOISE_LEVELS_PX, add_noise_arguments
from occlusion import build_obstacles, chair_surfaces
from visibility import assess_visibility
from visibility_view import draw_visibility
from placement import DEFAULT_MOUNT, load_camera_settings, place_cameras
from pointing import SIDES, UnreachableTarget, point_at
from poses import PoseGenerator, SCENARIOS
from visualize import INK, LAMP, LAMP_LABELS, MUTED, PAPER, draw_cameras, draw_room
from zones import load_environment


POSE_NAMES = {
    "standing": "Standing",
    "desk": "At the desk",
    "lying": "Lying in bed",
    "upright": "Sitting in bed",
    "entering": "Entering",
}
ACTIVE = "#3056CC"
ESTIMATE = "#8D38BB"
REST = "#364E68"
WARNING = "#AD3826"
BORDER = "#D4DFE7"


@dataclass(frozen=True)
class Selection:
    """Keep the sampled starting position when changing arms and lamps."""

    scenario: str = "standing"
    side: str = "right"
    lamp: str = "standing"
    seed: int = 0
    resting: bool = False


def draw_chair(ax, room, pose):
    """Use a seat and backrest to show swivel inside the chair footprint."""
    center, seat, back = chair_surfaces(room, pose)
    base = center.copy()
    base[2] = 0
    ax.add_collection3d(
        Poly3DCollection(
            [seat, back],
            facecolors=["#85AFD3", "#98C2EA"],
            edgecolors=INK,
            linewidths=0.9,
            zorder=3,
        )
    )
    ax.plot(*np.array([center, base]).T, color=INK, lw=3, zorder=3)


def draw_skeleton(ax, pose, gesture):
    """Show measured arm segments and a short guide for the torso orientation."""
    skeleton = gesture.skeleton if gesture else pose.skeleton()
    center = skeleton.shoulder_center
    forward = pose.axes[0]
    torso = Torso.from_body(pose.body)
    rings = torso.surface(pose)
    ax.plot_surface(
        *np.moveaxis(rings, 2, 0),
        color="#7292AC",
        shade=False,
        antialiased=False,
        linewidth=0,
        zorder=9.5,
    )
    for ring in rings:
        ax.plot(*ring.T, color=REST, lw=1, zorder=10)

    head, _ = head_geometry(pose)
    ax.plot(*np.array([center, head]).T, lw=3, color=REST, zorder=10)
    # The teal arrow shows where the chest faces after turning.
    ax.quiver(
        *center,
        *(forward * 14),
        color="#006D68",
        arrow_length_ratio=0.3,
        lw=2.5,
        zorder=11,
        label="Facing",
    )
    ax.plot(*head, "o", ms=17, color=REST, mec="white", mew=1.5, zorder=11)
    ax.plot(*skeleton.arm_points[:, 0].T, lw=3, color=REST, zorder=10)

    for name, arm in (("left", skeleton.left), ("right", skeleton.right)):
        active = gesture is not None and gesture.side == name
        color = ACTIVE if active else REST
        order = 14 if active else 12

        # White outlines keep the landmarks visible over dark furniture.
        ax.plot(*arm.points.T, color="white", lw=6, zorder=order)
        ax.plot(
            *arm.points.T,
            color=color,
            lw=3.5,
            marker="o",
            ms=7,
            mec="white",
            mew=1.2,
            zorder=order + 1,
            label=f"{name} arm",
        )


def draw_estimate(ax, ray):
    """Show the reconstructed wrist and pointing direction up to the room edge."""
    # In a noisy trial the estimated wrist may be outside the bedroom.
    # Keep the measured angle, but avoid drawing a marker through a wall.
    bounds = np.sort([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
    wrist = ray.origin_in
    if np.any(wrist < bounds[:, 0]) or np.any(wrist > bounds[:, 1]):
        return False

    # Stop at the first wall, floor or ceiling in front of the wrist.
    # The intended lamp plays no part in the estimated line.
    direction = ray.direction
    boundary = np.where(direction > 0, bounds[:, 1], bounds[:, 0])
    distances = np.full(3, np.inf)
    np.divide(boundary - wrist, direction, out=distances, where=direction != 0)
    end = wrist + distances.min() * direction
    line = np.array([wrist, end])
    ax.plot(*line.T, color="white", lw=5, zorder=18)
    ax.plot(*line.T, color=ESTIMATE, lw=2.5, zorder=19, label="Estimated ray")
    ax.plot(*wrist, "o", color=ESTIMATE, mec="white", ms=8, zorder=20)
    return True


def draw_target(ax, room, gesture, selected):
    """Keep the selected lamp visible even when no legal reach exists."""
    if gesture:
        tip = np.array(gesture.arm.index_tip)
        end = closest_aim_point(gesture)
        if np.linalg.norm(end - gesture.target) > 1e-8:
            # The dashed line follows the arm. The dotted segment shows
            # how far the ray passes from the original lamp center.
            gap = np.array([end, gesture.target])
            ax.plot(*gap.T, color=INK, ls=":", lw=2, zorder=17, label="Aim miss")
            ax.plot(*end, "o", color=LAMP, mec="white", ms=6, zorder=18)
        segment = np.array([tip, end])
        ax.plot(*segment.T, lw=4, color="white", zorder=8)
        ax.plot(*segment.T, lw=2.3, ls="--", color=LAMP, zorder=9, label="Pointing ray")

    for name, target in room.lamps.items():
        chosen = name == selected
        color = LAMP if chosen else MUTED
        support = {"dresser": "dresser", "bedside": "nightstand"}.get(name)
        height = room.furniture[support].upper[2] if support else 0
        x, y, z = target
        ax.plot([x, x], [y, y], [height, z], lw=1.5, color=color, zorder=4)
        # A large letter at a nearby target can hide the wrist or fingertip.
        # Raise just the label and leave a ring at the true target height.
        label_height = z
        if chosen and gesture and gesture.beyond_tip_in < 12:
            label_height += 12
            ax.plot([x, x], [y, y], [z, label_height], color=color, lw=1, zorder=16)
            ax.plot(x, y, z, "o", ms=10, mfc="none", mec=color, mew=2, zorder=17)

        ax.text(
            x,
            y,
            label_height,
            LAMP_LABELS[name],
            ha="center",
            va="center",
            fontsize=10 if chosen else 8,
            weight="bold",
            color="white",
            bbox=dict(boxstyle="circle,pad=0.4", fc=color, ec="white", lw=1.5),
            zorder=21 if chosen else 6,
        )


def draw_panel(panel, selection, generator, gesture, blocked):
    """Build clickable rows in panel coordinates so resizing keeps hit areas aligned."""
    panel.clear()
    panel.set(xlim=(0, 1), ylim=(0, 1))
    panel.set_axis_off()
    panel.set_navigate(False)
    buttons = []

    def heading(y, text):
        """Align each section title with the first control."""
        panel.text(0, y, text, color=MUTED, weight="bold", fontsize=9, va="center")

    def button(x, y, width, label, change, active=False, color=INK, enabled=True):
        """Associate each visible button with its change to the current selection."""
        box = FancyBboxPatch(
            (x, y - 0.025),
            width,
            0.05,
            boxstyle="round,pad=0,rounding_size=0.012",
            fc=color if active else "white",
            ec=color if active else BORDER,
        )
        panel.add_patch(box)
        panel.text(
            x + width / 2,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold" if active else "normal",
            color="white" if active else INK if enabled else "#94A4AE",
        )
        if enabled:
            buttons.append((box, change))

    heading(0.966, "BODY POSITION")
    for index, (name, title) in enumerate(POSE_NAMES.items()):
        zone = generator.zones[SCENARIOS[name]]
        available = len(zone.points) > 0
        text = f"{index+1}     {title}" if available else f"{title} unavailable"
        button(
            0,
            0.913 - index * 0.06,
            1,
            text,
            {"scenario": name},
            selection.scenario == name,
            enabled=available,
        )

    heading(0.605, "POINTING ARM")
    for index, side in enumerate((*SIDES, "rest")):
        change = (
            {"resting": True} if side == "rest" else {"side": side, "resting": False}
        )
        current = "rest" if selection.resting else selection.side
        button(index * 0.34, 0.552, 0.32, side.title(), change, current == side, ACTIVE)

    heading(0.483, "LAMP TARGET")
    for index, name in enumerate(generator.room.lamps):
        button(
            index * 0.34,
            0.43,
            0.32,
            f"{LAMP_LABELS[name]}  {name.title()}",
            {"lamp": name, "resting": False},
            selection.lamp == name and not selection.resting,
            LAMP,
        )

    heading(0.36, f"SAMPLE    {selection.seed}")
    button(
        0,
        0.307,
        0.49,
        "‹    Previous",
        {"seed": selection.seed - 1},
        enabled=selection.seed > 0,
    )
    button(0.51, 0.307, 0.49, "Next    ›", {"seed": selection.seed + 1})
    panel.axhline(0.24, color=BORDER)
    message = "Select an arm or a lamp to point."
    if gesture:
        miss = miss_distance(gesture)
        values = (
            ("Outward", f"{gesture.angles.outward_deg:.1f}°"),
            ("Elevation", f"{gesture.angles.elevation_deg:.1f}°"),
            ("Miss distance", f"{miss:.1f} in")
            if miss > 1e-8
            else ("Beyond tip", f"{gesture.beyond_tip_in:.1f} in"),
        )
        for index, (label, value) in enumerate(values):
            x = index * 0.34
            panel.text(x, 0.18, label, fontsize=10, color=MUTED)
            panel.text(x, 0.12, value, fontsize=15, color=INK, weight="bold")
        pivot = "Chair" if selection.scenario == "desk" else "Pivot"
        twist = "Roll" if selection.scenario == "lying" else "Twist"
        message = f"{pivot} {gesture.pivot_deg:+.0f}°     {twist} {gesture.pose.twist_deg:+.0f}°     Elbow {gesture.angles.elbow_deg:.0f}°"
    elif blocked:
        heading(0.16, "UNREACHABLE FROM THIS POSE")
        message = blocked
    else:
        heading(0.15, "BOTH ARMS AT REST")

    panel.text(
        0,
        0.043,
        message,
        color=WARNING if blocked else MUTED,
        fontsize=10,
        va="center",
        wrap=True,
    )
    return buttons


def show_prediction(label, decision, intended, lamps):
    """Keep the predicted lamp separate from the orange target chosen by the user."""
    if decision is None:
        label.set_text("")
        return
    if decision.lamp is None:
        message = f"No selection    /    {decision.reason}"
        color = MUTED
    else:
        message = f"Selected {decision.lamp} lamp"
        color = "#006D68" if decision.lamp == intended else WARNING

    scores = []
    if decision.angles_deg:
        for lamp in lamps:
            angle = decision.angles_deg.get(lamp)
            value = f"{angle:.1f}°" if angle is not None else "—"
            scores.append(f"{LAMP_LABELS[lamp]}  {value}")
    label.set_color(color)
    label.set_text("      ".join([message, *scores]))


def create_pose_viewer(
    generator,
    pair=None,
    selection=Selection(),
    interactive=True,
    limits=DEFAULT_LIMITS,
    cameras=False,
    noise=LandmarkNoise(),
    calibration=None,
    aim=AimVariation(),
    rules=SelectionRules(),
):
    """Keep the room and user's viewing angle intact while changing the pose."""
    if (cameras or calibration is not None) and pair is None:
        raise ValueError("Camera view needs a stereo pair")
    assumed_pair = calibration.apply(pair) if calibration else pair
    use_offset = assumed_pair is not pair
    room = generator.room
    fig = plt.figure(figsize=(13, 8), facecolor=PAPER)
    fig.canvas.manager.set_window_title("Gesture Lighting · Pointing simulator")
    heading = fig.text(
        0.045,
        0.937,
        "GESTURE LIGHTING    /    POINTING SIMULATOR",
        fontsize=9,
        weight="bold",
        color=MUTED,
    )
    title = fig.text(0.045, 0.878, "", fontsize=21, weight="bold", color=INK)
    panel = fig.add_axes([0.69, 0.066, 0.275, 0.89])
    scene = fig.add_axes(
        [-0.015, 0.054, 0.705, 0.82], projection="3d", computed_zorder=False
    )
    scene.set_facecolor(PAPER)
    # The rotating chair replaces the solid block only in this viewer.
    fixed_boxes = {
        name: box for name, box in room.furniture.items() if name != "desk_chair"
    }
    # Show the installed pair against the far wall when opening a new pose.
    mount = (
        "dresser" if pair and pair.left.position[0] < room.floor[1, 0] / 2 else "corner"
    )
    draw_room(scene, replace(room, furniture=fixed_boxes), mount)
    draw_closet(scene, room, True)
    if pair:
        draw_cameras(scene, pair, True)
    scene.tick_params(colors=MUTED, labelsize=8)
    scene.set_box_aspect([*room.floor[:, :2].max(axis=0), room.height], zoom=1.0)
    if selection.scenario in ("lying", "upright"):
        # Start above the foot of the bed so the elbow and the nearby lamp
        # are easy to distinguish. Subsequent changes keep the user's view.
        scene.view_init(elev=51, azim=104)

    switch = None
    if interactive and pair:
        switch = fig.text(
            0.646,
            0.941,
            "",
            ha="right",
            va="center",
            color="white",
            weight="bold",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.55", fc=INK, ec="none"),
        )
    footer = "Drag to rotate     /     1–5   Pose     /     Tab   Arm     /     Space   Rest     /     T   Lamp     /     [  ]   Sample"
    if not interactive:
        footer = "Simulated geometry    /    Estimated body and chair dimensions    /    Measurements in inches"
    instructions = fig.text(0.045, 0.036, footer, fontsize=10, color=MUTED)
    # Create the camera panel only when requested. Hide the room while
    # inspecting the projections so a drag never resets the user's rotation.
    inspection = None

    lamps = list(room.lamps)
    if selection.lamp not in lamps or selection.side not in SIDES:
        plt.close(fig)
        raise ValueError("Choose a configured lamp and a left or right arm")

    # Only the skeleton and targets change. Remove those artists on redraw
    # so a second pose never leaves behind an old arm, label or ray.
    overlay = []
    buttons = []

    # Keep the starting pose fixed when comparing the two movement models.
    bend_limit = limits.elbow_flexion or DEFAULT_LIMITS.elbow_flexion

    def update(candidate):
        """Keep the last valid drawing when a scenario is unavailable."""
        nonlocal selection, buttons, inspection
        try:
            pose = generator.generate(candidate.scenario, seed=candidate.seed)[0]
            gesture = None
            blocked = ""
            if not candidate.resting:
                try:
                    gesture = point_at(
                        pose,
                        room.lamps[candidate.lamp],
                        candidate.side,
                        room=room,
                        limits=limits,
                    )
                    pose = gesture.pose
                    # Change the actual limb before either lens projects it.
                    # A blocked offset must never display the old ideal pose.
                    gesture = aim.apply(
                        gesture,
                        sample=candidate.seed,
                        lamp=candidate.lamp,
                        room=room,
                        limits=limits,
                    )
                except UnreachableTarget as error:
                    # Show the requested sample at rest instead of leaving
                    # the previous lamp's successful reach on screen.
                    gesture = None
                    blocked = str(error)
        except ValueError as error:
            if not overlay:
                plt.close(fig)
                raise
            notice.set_color(WARNING)
            notice.set_text(str(error))
            fig.canvas.draw_idle()
            return

        selection = candidate
        notice.set_color(MUTED)
        report = mesh = None
        observations = result = ray = decision = None
        summary = "Teal arrow   Chest direction     /     Torso shape estimated"
        if gesture and pair:
            mesh = build_obstacles(room, gesture)
            report = assess_visibility(room, pair, gesture, mesh=mesh)
            summary = report.summary
            if report.left.foreshortened or report.right.foreshortened:
                summary += "    /    End-on forearm"
            if not report.forearm_visible:
                notice.set_color(WARNING)

            observations = noise.observe(
                report,
                scenario=selection.scenario,
                sample=selection.seed,
                side=selection.side,
                lamp=selection.lamp,
            )
            # Visibility and measured pixels always come from the physical
            # cameras. Only the solver sees a potentially incorrect calibration.
            result = observations.reconstruct(assumed_pair if use_offset else pair)
            ray = forearm_ray(result.points_in)
            if report.forearm_visible:
                decision = rules.select(ray, room.lamps)
            else:
                decision = Decision(None, "Missing view", {})
        elif blocked and pair:
            decision = Decision(None, "Reach blocked", {})

        show_prediction(prediction, decision, selection.lamp, room.lamps)

        if calibration:
            label = calibration.label if use_offset else "Correct calibration"
            prompt = "    /    C   Toggle" if interactive and calibration.amount else ""
            heading.set_text(f"CALIBRATION    /    {label}{prompt}")
        elif aim.angle_deg:
            heading.set_text(
                f"HUMAN AIM    /    {aim.angle_deg:g}° offset    /    Seed {aim.seed}"
            )
        else:
            heading.set_text("GESTURE LIGHTING    /    POINTING SIMULATOR")

        scene.set_visible(not cameras)
        if switch:
            switch.set_text("V    Show room" if cameras else "V    Camera views")
        if cameras:
            if inspection is None:
                inspection = fig.add_axes([0.045, 0.09, 0.6, 0.71])
            draw_visibility(
                inspection,
                pair,
                gesture,
                report,
                mesh,
                blocked,
                observations,
                noise,
                result,
            )
        if inspection is not None:
            inspection.set_visible(cameras)
        hints = (
            footer.replace("Drag to rotate", "N   Cycle noise") if cameras else footer
        )
        if interactive:
            mode = "Bend allowed" if limits.elbow_flexion else "Straight only"
            hints += f"     /     B   {mode}"
            if pair and not cameras:
                hints += "     /     N   Noise"
            hints += "     /     J   Aim"
        instructions.set_text(hints)
        for artist in overlay:
            artist.remove()
        fixed = set(scene.get_children())
        draw_chair(scene, room, pose)
        draw_skeleton(scene, pose, gesture)
        draw_target(scene, room, gesture, None if selection.resting else selection.lamp)

        if ray is not None:
            if not cameras and (noise.sigma_px or use_offset):
                if ray.valid:
                    summary = "Purple = estimate    /    Orange = aim"
                    if not draw_estimate(scene, ray):
                        summary = "Estimated wrist outside room"
                summary += f"    /    {noise.sigma_px:g} px noise"
            elif not cameras and aim.angle_deg and ray.valid:
                summary = "Orange = aim    /    Dots = miss"

            if ray.valid:
                # Compare the estimate to the actual arm, even when the
                # physical pointing direction misses the intended lamp.
                angle = angular_error_deg(ray.direction, gesture.direction)
                metric = "Camera error" if aim.angle_deg else "Direction error"
                summary += f"    /    {metric} {angle:.1f}°"
            else:
                summary += "    /    Direction unavailable"
                notice.set_color(WARNING)

        if aim.angle_deg and gesture and calibration:
            summary += f"    /    Aim offset {aim.angle_deg:g}°"
        notice.set_text(summary if not cameras or report else "Camera views")
        overlay[:] = [artist for artist in scene.get_children() if artist not in fixed]
        state = (
            f"{selection.side.title()} arm → {selection.lamp} lamp"
            if not selection.resting
            else "arms at rest"
        )
        title.set_text(f"{POSE_NAMES[selection.scenario]}  ·  {state}")
        buttons = draw_panel(panel, selection, generator, gesture, blocked)
        fig.canvas.draw_idle()

    notice = fig.text(0.045, 0.836, "", fontsize=10, color=WARNING)
    prediction = fig.text(
        0.045,
        0.797,
        "",
        fontsize=10,
        weight="bold",
        bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.5),
    )

    def toggle_cameras():
        """Inspect this same pose and seed from the actual lens positions."""
        nonlocal cameras
        cameras = not cameras
        update(selection)

    def on_click(event):
        """Only handle clicks inside enabled controls, leaving 3D drags alone."""
        if switch and event.button == 1 and switch.get_bbox_patch().contains(event)[0]:
            toggle_cameras()
        elif event.inaxes is panel and event.button == 1:
            for box, change in buttons:
                if box.contains(event)[0]:
                    update(replace(selection, **change))
                    break

    def on_key(event):
        """Use the same selection updates for keyboard and panel controls."""
        nonlocal limits, noise, use_offset, aim
        changes = {str(i): {"scenario": name} for i, name in enumerate(POSE_NAMES, 1)}
        changes.update(
            {
                "tab": {
                    "side": "right" if selection.side == "left" else "left",
                    "resting": False,
                },
                " ": {"resting": not selection.resting},
                "t": {
                    "lamp": lamps[(lamps.index(selection.lamp) + 1) % len(lamps)],
                    "resting": False,
                },
                "[": {"seed": max(0, selection.seed - 1)},
                "]": {"seed": selection.seed + 1},
            }
        )
        if event.key == "v" and pair:
            toggle_cameras()
        elif event.key == "c" and calibration and calibration.amount:
            # Compare the same measured pixels with and without the offset.
            use_offset = not use_offset
            update(selection)
        elif event.key == "j":
            angle = next(
                (level for level in AIM_LEVELS_DEG if level > aim.angle_deg), 0
            )
            aim = replace(aim, angle_deg=angle)
            update(selection)
        elif event.key == "n" and pair:
            # Keep the pose and random draw fixed as the error grows.
            level = next((px for px in NOISE_LEVELS_PX if px > noise.sigma_px), 0)
            noise = replace(noise, sigma_px=level)
            update(selection)
        elif event.key == "b":
            maximum = 0 if limits.elbow_flexion else bend_limit
            limits = replace(limits, elbow_flexion=maximum)
            update(selection)
        elif event.key in changes:
            update(replace(selection, **changes[event.key]))

    update(selection)
    if interactive:
        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
    return fig


def main():
    """Open a rotatable pose viewer or save a snapshot for comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example", action="store_true", help="Use synthetic measurements"
    )
    parser.add_argument(
        "--cameras", action="store_true", help="Start with the stereo visibility report"
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="standing")
    parser.add_argument("--arm", choices=(*SIDES, "rest"), default="right")
    parser.add_argument("--lamp", choices=LAMP_LABELS, default="standing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--chair-swivel",
        type=float,
        default=DEFAULT_LIMITS.chair_swivel,
        help="Maximum chair turn in either direction, 0 for a fixed seat",
    )
    parser.add_argument(
        "--save", type=Path, help="Save a snapshot instead of opening a window"
    )
    parser.add_argument(
        "--mount",
        choices=("dresser", "corner"),
        default=DEFAULT_MOUNT,
        help="Choose the dresser or the original closet corner",
    )
    parser.add_argument(
        "--max-elbow",
        type=float,
        default=DEFAULT_LIMITS.elbow_flexion,
        help="Maximum pointing elbow bend in degrees, 0 for straight arms only",
    )
    parser.add_argument(
        "--aim-deg", type=float, default=0, help="Physical pointing offset in degrees"
    )
    parser.add_argument(
        "--aim-seed", type=int, default=0, help="Choose the direction of the miss"
    )
    add_noise_arguments(parser)
    add_selection_arguments(parser)
    args = parser.parse_args()

    try:
        noise = LandmarkNoise(args.noise_px or 0, args.noise_seed)
        generator = PoseGenerator(*load_environment(args.example))
        pair = place_cameras(
            generator.room, args.mount, load_camera_settings(args.example)
        )
        resting = args.arm == "rest"
        selection = Selection(
            args.scenario,
            "right" if resting else args.arm,
            args.lamp,
            args.seed,
            resting,
        )
        figure = create_pose_viewer(
            generator,
            pair,
            selection,
            interactive=args.save is None,
            limits=replace(
                DEFAULT_LIMITS,
                chair_swivel=args.chair_swivel,
                elbow_flexion=args.max_elbow,
            ),
            cameras=args.cameras or args.noise_px is not None,
            noise=noise,
            aim=AimVariation(args.aim_deg, args.aim_seed),
            rules=SelectionRules(args.max_angle, args.min_gap),
        )
    except ValueError as error:
        parser.error(str(error))

    if args.save:
        figure.savefig(args.save, dpi=160)
        plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
