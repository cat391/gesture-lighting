"""Compare both pointing arms across lamps and postures on the same trials.

Press H in the Monte Carlo window or run
.venv/bin/python simulation/selection_study.py --heatmap --aim-deg 3 --noise-px 2
"""

from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np

from pointing import SIDES
from pose_view import POSE_NAMES
from selection_view import CORRECT, WRONG, SKIPPED, replay_attempt
from visualize import INK, MUTED, PAPER


# The last three filters partition "No selection". A missed camera view
# requires a physical gesture, so impossible reaches never inflate that count.
METRICS = {
    "Correct": CORRECT,
    "Wrong lamp": WRONG,
    "No selection": SKIPPED,
    "Blocked reach": "#7B5390",
    "Missing view": "#315AA1",
    "Rejected ray": "#975112",
}


def category(trial):
    """Assign one outcome even when both cameras lost more than one joint."""
    if trial.decision.lamp is not None:
        return "Correct" if trial.outcome == "Correct" else "Wrong lamp"
    if trial.decision.reason in ("Unreachable", "Blocked offset"):
        return "Blocked reach"
    if trial.decision.reason == "Missing view":
        return "Missing view"
    return "Rejected ray"


def counts(trials):
    totals = Counter(category(trial) for trial in trials)
    totals["No selection"] = sum(t.decision.lamp is None for t in trials)
    return totals


def group_attempts(attempts):
    """Keep the original samples so each cell can replay the exact gesture."""
    groups = defaultdict(list)
    for trial in attempts:
        groups[trial.scenario, trial.side, trial.intended].append(trial)
    return dict(groups)


def wrong_choices(trials):
    """Check both directions of the desk-side dresser and bedside mix-up."""
    pairs = {("dresser", "bedside"): [], ("bedside", "dresser"): [], None: []}
    for trial in trials:
        if trial.outcome == "Wrong":
            pair = trial.intended, trial.decision.lamp
            pairs[pair if pair in pairs else None].append(trial)
    return pairs


def draw_results(
    attempts, generator, pair, settings, interactive=True, *, heading=None
):
    """Each percentage uses every attempted gesture in that cell."""
    if not attempts:
        raise ValueError("The accuracy chart needs at least one attempt")

    groups = group_attempts(attempts)
    lamps = tuple(generator.room.lamps)
    scenarios = [
        name for name in POSE_NAMES if any(t.scenario == name for t in attempts)
    ]
    swaps = wrong_choices(attempts)
    summary = counts(attempts)
    by_cell = {key: counts(group) for key, group in groups.items()}
    metric = "Correct"
    selected = None
    buttons = []

    figure = plt.figure(figsize=(13.6, 8.3), facecolor=PAPER)
    figure.canvas.manager.set_window_title(
        heading or "Gesture Lighting · Accuracy by arm"
    )
    panel = figure.add_axes([0, 0, 1, 1])
    panel.set_navigate(False)

    def label(x, y, text, size=11, color=INK, bold=False, align="left"):
        panel.text(
            x,
            y,
            text,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def box(x, y, width, height, color, action=None, edge="none"):
        patch = Rectangle((x, y), width, height, facecolor=color, edgecolor=edge, lw=2)
        panel.add_patch(patch)
        if action is not None:
            buttons.append((patch, action))

    def heatmap():
        # Use one color scale for both arms. A dash denotes no sampled pose,
        # whereas 0% means poses were tried and none matched the metric.
        for column, side in enumerate(SIDES):
            start = 0.15 + 0.266 * column
            label(
                start + 0.12,
                0.656,
                f"{side.title()} arm",
                14,
                bold=True,
                align="center",
            )
            for index, lamp in enumerate(lamps):
                x = start + index * 0.081
                label(x + 0.039, 0.607, lamp.title(), 10.5, MUTED, align="center")
                for row, scenario in enumerate(scenarios):
                    key = scenario, side, lamp
                    group = groups.get(key)
                    y = 0.54 - row * 0.072
                    if column == index == 0:
                        label(0.035, y, POSE_NAMES[scenario], bold=True)
                    if not group:
                        label(x + 0.039, y, "—", color=MUTED, align="center")
                        continue

                    rate = by_cell[key][metric] / len(group)
                    tone = np.sqrt(rate) if metric == "Wrong lamp" else rate
                    fill = (1 - tone) * np.array(to_rgb("#E3EBF0")) + tone * np.array(
                        to_rgb(METRICS[metric])
                    )
                    box(
                        x,
                        y - 0.034,
                        0.078,
                        0.068,
                        fill,
                        key,
                        INK if selected == key else "none",
                    )
                    label(
                        x + 0.039,
                        y,
                        f"{rate:.1%}",
                        12,
                        "white" if tone > 0.56 else INK,
                        True,
                        "center",
                    )

    def details():
        group = groups[selected] if selected else attempts
        title = "All gestures"
        if selected:
            scenario, side, lamp = selected
            title = f"{POSE_NAMES[scenario]} · {side} · {lamp}"
        label(0.69, 0.656, title, 13, bold=True)
        label(0.69, 0.609, f"{len(group):,} attempts", color=MUTED)

        # Mixed framing and occlusion counts once. Preserve the individual
        # lens and joint diagnostics separately for the most common loss.
        reasons = defaultdict(list)
        losses = Counter()
        for trial in group:
            reason = trial.decision.reason
            if reason == "Missing view":
                reason = trial.detail
                losses.update(trial.missing_joints)
            elif trial.decision.lamp is not None:
                reason = category(trial)
            reasons[reason].append(trial)

        rows = sorted(reasons.items(), key=lambda item: -len(item[1]))
        step = min(0.048, 0.308 / len(rows))
        for row, (name, matches) in enumerate(rows):
            y = 0.566 - (row + 0.5) * step
            color = METRICS[category(matches[0])]
            box(
                0.685,
                y - step / 2,
                0.28,
                step,
                "#E9EFF3" if row % 2 == 0 else PAPER,
                matches[0],
            )
            label(0.695, y, name, 10.5, color)
            label(0.955, y, f"{len(matches):,}", 11, color, True, "right")

        if losses:
            sightline, n = losses.most_common(1)[0]
            label(0.69, 0.228, f"Most frequent loss  ·  {n:,}", 10, MUTED)
            label(0.69, 0.193, sightline, 10, bold=True)

    def redraw():
        panel.clear()
        panel.set_axis_off()
        buttons.clear()
        label(
            0.035,
            0.945,
            heading or "GESTURE LIGHTING     /     ACCURACY",
            12,
            MUTED,
            True,
        )
        label(
            0.965,
            0.945,
            f"{pair.baseline:.0f} in spacing    /    {pair.left.position[2]:g} in high    /    {len(attempts):,} attempts",
            color=MUTED,
            align="right",
        )
        title = {"Correct": "Correct picks", "Wrong lamp": "Wrong picks"}.get(
            metric, metric
        )
        label(0.035, 0.872, f"{title} by posture and lamp", 21, bold=True)
        label(
            0.965,
            0.872,
            f"{settings.aim.angle_deg:g}° aim   /   {settings.noise.sigma_px:g} px noise   /   {settings.rules.max_angle_deg:g}° cutoff   /   {settings.rules.min_gap_deg:g}° lead",
            color=MUTED,
            align="right",
        )

        for index, (name, color) in enumerate(METRICS.items()):
            x = 0.035 + index * 0.153 + (0.018 if index >= 3 else 0)
            active = name == metric
            text_color = "white" if active else color
            box(x, 0.718, 0.147, 0.102, color if active else "white", name)
            label(x + 0.012, 0.791, name, 11, text_color, True)
            label(
                x + 0.012,
                0.749,
                f"{summary[name] / len(attempts):.2%}",
                14,
                text_color,
                True,
            )
            label(x + 0.135, 0.749, f"{summary[name]:,}", 10, text_color, align="right")

        heatmap()
        details()
        label(
            0.035,
            0.185,
            "No selection includes blocked reaches, missing views and rejected rays.",
            10.5,
            MUTED,
        )
        label(0.035, 0.119, "Wrong picks across all gestures", 12, bold=True)
        for index, (swap, matches) in enumerate(swaps.items()):
            x = 0.324 + index * 0.216
            title = " → ".join(s.title() for s in swap) if swap else "Other wrong picks"
            box(
                x,
                0.09,
                0.208,
                0.059,
                "#FBE6D9" if matches else "#E9EFF3",
                matches[0] if matches else None,
            )
            label(x + 0.012, 0.119, title, 10.5, MUTED)
            label(
                x + 0.196,
                0.119,
                f"{len(matches):,}",
                12,
                WRONG if matches else MUTED,
                True,
                "right",
            )

        hint = "All attempts count, including blocked reaches. Each cell uses the attempts for that posture, arm and intended lamp. Calibration is ideal."
        if interactive:
            hint = "Choose a metric above     /     Click a cell to inspect or clear     /     Click a breakdown row or a wrong pick to replay a gesture"
        label(0.035, 0.045, hint, 10.5, MUTED)
        figure.canvas.draw_idle()

    def choose(event):
        nonlocal metric, selected
        if event.button != 1 or event.inaxes is not panel:
            return
        for patch, action in buttons:
            if not patch.contains(event)[0]:
                continue
            if isinstance(action, str):
                metric = action
            elif isinstance(action, tuple):
                selected = None if selected == action else action
            else:
                replay_attempt(action, generator, pair, settings)
                return
            redraw()
            return

    redraw()
    if interactive:
        figure.canvas.mpl_connect("button_press_event", choose)
    return figure


def show_results(attempts, generator, pair, settings, path=None, *, heading=None):
    figure = draw_results(
        attempts, generator, pair, settings, interactive=path is None, heading=heading
    )
    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=120)
        plt.close(figure)
