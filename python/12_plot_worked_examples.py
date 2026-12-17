"""Create standalone report figures from the checked FE-04 extraction."""
from __future__ import annotations

import argparse
import importlib
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

extractor = importlib.import_module("09_extract_final_features")
sensitivity = importlib.import_module("10_compare_extraction_settings")
descriptive = importlib.import_module("11_plot_descriptive_features")
core = extractor.fe01
KEY = list(extractor.TRIAL_ID)
GRAB_FIELDS = [
    "canonical_product_name", "hand", "grab_start_seconds", "grab_release_seconds",
    "grab_duration_seconds", "is_on_list", "is_first_time_on_list",
    "search_start_seconds", "first_target_focus_seconds", "search_interval_valid",
    "reach_start_seconds", "reach_duration_seconds", "reach_path_ratio", "reach_interval_valid",
]
LIST_FIELDS = list(core.ListVisit._fields)
COLOURS = {"List focus": "#B87516", "Search": "#0072B2", "Reach": "#007454",
           "Grab": "#333333", "Non-task focus": "#9256A8", "Other focus": "#B7BEC8",
           "Target-labelled focus": "#0072B2"}
STYLE = {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
         "axes.spines.right": False, "axes.linewidth": .65}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def records(frame):
    # JSON null preserves unavailable values instead of inventing zeros.
    return json.loads(frame.to_json(orient="records", double_precision=15))


def trial_rows(table, trial):
    keep = pd.Series(True, index=table.index)
    for key in KEY:
        keep &= table[key].eq(trial[key])
    return table.loc[keep].reset_index(drop=True)


def ordered_trials(trials):
    """Fixed order, independent of the measurement values."""
    order = {c: i for i, c in enumerate(descriptive.CONDITIONS)}
    return sorted(trials.to_dict("records"),
                  key=lambda r: (order[r["condition_name"]],
                                 abs(r["difficulty_level"] - 2), r["difficulty_level"]))


def eligible_grabs(grabs, visits, median_search):
    """Return candidate row positions, nearest to the trial's search median first."""
    candidates = []
    for i, g in grabs.iterrows():
        times = [g[k] for k in ("search_start_seconds", "first_target_focus_seconds",
                                "reach_start_seconds", "grab_start_seconds", "reach_path_ratio")]
        if not all(pd.notna(v) and np.isfinite(v) for v in times):
            continue
        start, focus, reach, end, ratio = times
        if not (start <= focus <= end and start <= reach <= end and ratio >= 1):
            continue
        previous = grabs.loc[grabs.grab_start_seconds.lt(end), "grab_start_seconds"]
        if previous.empty:
            continue
        if not ((visits.list_visit_end_seconds >= previous.max())
                & (visits.list_visit_end_seconds <= end)
                & np.isclose(visits.list_visit_end_seconds, start, atol=1e-9, rtol=0)).any():
            continue
        candidates.append((abs((focus - start) - median_search), end, str(g.hand), i))
    return [i for _, _, _, i in sorted(candidates)]


def assert_events(actual, saved, fields):
    pd.testing.assert_frame_equal(actual[fields].reset_index(drop=True),
                                  saved[fields].reset_index(drop=True),
                                  check_dtype=False, check_exact=False, atol=1e-9, rtol=0)


def reproduce(trial, saved_grabs, saved_visits, raw_root, catalogue, settings):
    """Read one tracker and reuse the exact maintained detection and aggregation functions."""
    meta = dict(trial)
    meta["difficulty_level"] = int(trial["recorded_difficulty_code"])
    meta.update(language=saved_grabs.iloc[0].language,
                participant_group=saved_grabs.iloc[0].participant_group)
    tracker_path = core.build_trial_paths(meta, raw_root).tracker
    tracker = core.load_tracker_table(tracker_path).table
    cache = core._TrialSignalCache(tracker)
    events = core._detect_product_grab_events_with_cache(
        tracker, catalogue, meta["difficulty_level"], meta["language"],
        core.GrabDetectionConfig(settings.grab_duration_s, settings.grab_merge_s), cache=cache).events
    episodes = core._detect_focus_episodes_with_cache(tracker, catalogue, cache=cache).episodes
    visits = core.detect_list_visits(core.minimum_focus_duration(episodes, settings.list_focus_s))
    searches = core._detect_search_intervals_with_cache(
        tracker, events, visits, core.minimum_focus_duration(episodes, settings.target_focus_s),
        cache=cache, all_grabs=True, use_previous_grab_release=settings.use_previous_grab_release).intervals
    reaches = core._detect_reach_intervals_with_cache(
        tracker, events, core.ReachDetectionConfig(settings.reach_floor_m_s,
        settings.reach_peak_fraction, settings.reach_sustained_s),
        search_intervals=searches, cache=cache, all_grabs=True).intervals
    grabs = core._build_product_grab_features_with_cache(
        meta, events, searches, reaches, tracker, cache=cache, all_grabs=True,
        minimum_straight_distance_meters=settings.path_displacement_m).table
    assert_events(grabs, saved_grabs, GRAB_FIELDS)
    assert_events(pd.DataFrame(visits, columns=LIST_FIELDS), saved_visits, LIST_FIELDS)
    pace = core.aggregate_trial_pace_and_list_rechecks(events, visits)
    locate = core._aggregate_trial_locating_features_with_cache(
        searches, episodes, tracker, catalogue, cache=cache)
    motor = core._aggregate_trial_reach_features_with_cache(
        reaches, tracker, settings.path_displacement_m, cache=cache)
    values = [np.median(np.diff(grabs.grab_start_seconds)), pace.list_recheck_count,
              pace.total_list_recheck_duration_seconds, locate.median_time_to_target_seconds,
              locate.median_irrelevant_focus_duration_seconds, locate.median_head_turning_degrees,
              motor.median_reach_duration_seconds, motor.median_reach_path_ratio]
    np.testing.assert_allclose(np.asarray(values, dtype=float),
                               np.asarray([trial[k] for k in extractor.FEATURE_ORDER[2:]], dtype=float),
                               rtol=0, atol=1e-9, equal_nan=True)
    return meta, cache, episodes, visits, grabs, tracker_path


def detail_trace(meta, cache, episodes, visits, grabs, index, settings, catalogue):
    """Extend the existing exact worked trace without changing event detection."""
    trace = extractor._make_worked_trace(meta, cache, visits, grabs, index + 1,
                                         all_grabs=True, settings=settings)
    g = grabs.iloc[index]
    start, target, reach, end = [float(g[k]) for k in (
        "search_start_seconds", "first_target_focus_seconds", "reach_start_seconds", "grab_start_seconds")]
    left = start - trace["events"]["search_start"]
    path = np.asarray(trace["reach_path_xyz_m"], dtype=float)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    chord = float(np.linalg.norm(path[-1] - path[0]))
    if chord < settings.path_displacement_m or not np.isclose(
            max(1., length / chord), trace["reach_path_ratio"], atol=1e-9, rtol=0):
        raise ValueError("Selected path cannot be drawn as a continuous trajectory.")
    focus_rows = []
    for e in episodes:
        a, b = max(left, e.focus_start_seconds), min(end, e.focus_end_seconds)
        if b <= a:
            continue
        if core._is_explicitly_irrelevant_focus(e):
            category = "Non-task focus"
        elif core._focus_name_key(e.canonical_focus_name) == core._focus_name_key(g.canonical_product_name):
            category = "Target-labelled focus"
        elif core.detect_list_visits([e]):
            category = "List focus"
        else:
            category = "Other focus"
        focus_rows.append([a-left, b-left, category])
    rotations = [(t, q) for t, q in cache.head_rotations([]) if start <= t <= target]
    if len(rotations) < 2:
        raise ValueError("Selected interaction has insufficient head-rotation samples.")
    cumulative = [0.]
    for (_, a), (_, b) in zip(rotations, rotations[1:]):
        cumulative.append(cumulative[-1] + float(2*np.degrees(np.arccos(
            np.clip(abs(np.dot(a, b)), -1., 1.)))))
    search = core.SearchInterval(str(g.canonical_product_name), end, start, target, True)
    values = core._aggregate_trial_locating_features_with_cache(
        [search], episodes, cache.tracker, catalogue, cache=cache)
    non_task = sum(max(0., min(b, target-left)-max(a, start-left))
                   for a, b, category in focus_rows if category == "Non-task focus")
    np.testing.assert_allclose([non_task, cumulative[-1]], [
        values.median_irrelevant_focus_duration_seconds, values.median_head_turning_degrees],
        rtol=0, atol=1e-9)
    trace.update(time_origin_seconds=left, focus=focus_rows,
                 head_rotation=[[t-left, v] for (t, _), v in zip(rotations, cumulative)],
                 non_task_seconds=non_task, head_rotation_degrees=cumulative[-1],
                 path_length_m=length, endpoint_distance_m=chord)
    return trace


def finite_number(value):
    return "Unavailable" if value is None or pd.isna(value) else f"{value:.3g}"


def panel(ax):
    ax.grid(axis="y", color="#E5E7EB", lw=.55)
    ax.set_axisbelow(True)


def figure(height):
    return plt.subplots(figsize=(7.1, height), layout="constrained")


def trial_clock(trace):
    # All time-based figures use the same zero: first recorded trial sample.
    d = trace["detail"]
    offset = d["time_origin_seconds"] - trace["recording_bounds_seconds"][0]
    return offset, {k: v + offset if v is not None else None
                    for k, v in d["events"].items()}


TIME_LABEL = "Session time (s)"


def number_events(ax, times, y, duration, *, selected=None, colour="#333333"):
    """Label chronological events where space permits, never shift event positions."""
    last = -np.inf
    for i, t in enumerate(times, 1):
        if selected is not None and i != selected and abs(t-times[selected-1]) < .037*duration:
            continue
        if i == selected or (t-last >= .037*duration and t <= .99*duration):
            ax.text(t, y, str(i), ha="center", va="center", fontsize=7, color=colour)
            last = t


def timeline(trace):
    g, v = pd.DataFrame(trace["grabs"]), pd.DataFrame(trace["visits"])
    origin, finish = trace["recording_bounds_seconds"]
    duration = finish-origin
    offset, e = trial_clock(trace)
    fig, ax = figure(2.65)
    ax.axvspan(offset, e["grab_start"], facecolor="#DCEAF3", alpha=.55, zorder=0,
               edgecolor="#0072B2", linestyle="--", linewidth=1.2,
               label="Selected interaction")
    rows = [("Shopping list viewing", "List focus", v.list_visit_start_seconds, v.list_visit_end_seconds),
            ("Locating a product", "Search", g.search_start_seconds, g.first_target_focus_seconds),
            ("Reaching for a product", "Reach", g.reach_start_seconds, g.grab_start_seconds)]
    for y, (_, colour, starts, ends) in enumerate(rows):
        for i, (a, b) in enumerate(zip(starts, ends)):
            if pd.notna(a) and pd.notna(b):
                fill = "#B7BEC8" if y == 0 and v.is_initial_view.iloc[i] else COLOURS[colour]
                ax.broken_barh([(a-origin, b-a)], (y-.18, .36), facecolors=fill)
                if a == b:
                    ax.plot(a-origin, y, marker="|", color=COLOURS[colour], markersize=6)
    starts = g.grab_start_seconds.to_numpy()-origin
    ax.vlines(starts, 2.80, 3.14, color="#222222", lw=1.15)
    ax.scatter(starts, np.full(len(starts), 3.0), marker="o", s=12, color="#222222", zorder=4)
    number_events(ax, starts, 3.38, duration, selected=trace["grab_number"])
    number_events(ax, (v.list_visit_start_seconds+v.list_visit_end_seconds)/2-origin,
                  -.36, duration, selected=selected_visit(trace), colour="#81500F")
    ax.set(yticks=range(4), yticklabels=[r[0] for r in rows]+["Product grabs"],
           ylim=(3.62, -.60), xlim=(0, duration), xlabel=TIME_LABEL)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E5E7EB", lw=.55)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.01),
              fontsize=8, borderaxespad=0)
    return fig


def interaction_axes(trace, ax):
    offset, e = trial_clock(trace)
    pad = .025*(e["grab_start"]-offset)
    ax.set(xlim=(offset-pad, e["grab_start"]+pad), xlabel=TIME_LABEL)
    return offset, e


EVENT_STYLES = {
    "search_start": ("Start of search", "#737780", ":"),
    "first_target_focus": ("Product focus", COLOURS["Search"], "--"),
    "reach_start": ("Start of reaching", COLOURS["Reach"], "-."),
    "grab_start": ("Product grab", "#222222", "-"),
}


def guides(ax, events, keys):
    for key in keys:
        label, colour, style = EVENT_STYLES[key]
        ax.axvline(events[key], color=colour, ls=style,
                   lw=1.05 if key == "grab_start" else .85, label=label)


def selected_visit(trace):
    """Return the chronological visit ending at the selected search start."""
    v = pd.DataFrame(trace["visits"])
    start = trace["detail"]["time_origin_seconds"] + trace["detail"]["events"]["search_start"]
    matches = np.flatnonzero(np.isclose(v.list_visit_end_seconds, start, atol=1e-9, rtol=0))
    return int(matches[-1]+1) if len(matches) else None


def zoom(trace):
    d = trace["detail"]
    fig, ax = figure(3.1)
    offset, e = interaction_axes(trace, ax)
    for a, b, category in d["focus"]:
        ax.broken_barh([(a+offset, b-a)], (2.76, .48), facecolors=COLOURS[category])
    for y, a, b, colour in [(2, e["search_start"], e["first_target_focus"], "Search"),
                            (1, e["reach_start"], e["grab_start"], "Reach")]:
        ax.broken_barh([(a, b-a)], (y-.24, .48), facecolors=COLOURS[colour])
        if a == b:
            ax.plot(a, y, marker="|", color=COLOURS[colour], markersize=7)
    origin = trace["recording_bounds_seconds"][0]
    grabs = pd.DataFrame(trace["grabs"]).grab_start_seconds.to_numpy()-origin
    for t in np.unique(grabs):
        if offset-1e-9 <= t <= e["grab_start"]+1e-9:
            numbers = np.flatnonzero(grabs == t)+1
            ax.plot(t, 0, "o", color="#222222", markersize=4, zorder=5)
            ax.text(t, -.30, ", ".join(map(str, numbers)), ha="center", va="center", fontsize=8)
    ax.set(yticks=[0, 1, 2, 3], yticklabels=["Product grabs", "Reaching for a product",
           "Locating a product", "Focused objects"], ylim=(-.55, 4.55))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    guides(ax, e, tuple(EVENT_STYLES))
    patches = [Patch(color=COLOURS[k], label=l) for k,l in
               [("List focus", "Shopping list"), ("Other focus", "Other objects"),
                ("Non-task focus", "Non-task objects"), ("Target-labelled focus", "Target product")]]
    ax.legend(handles=patches, frameon=False, ncol=4, fontsize=8, loc="lower center",
              bbox_to_anchor=(.5, 1.015), borderaxespad=0, columnspacing=.9)
    # Label event positions directly, even when timestamps are close. Use two
    # staggered rows to keep short labels apart and preserve actual event times.
    times = sorted([(e[k], label, colour) for k, (label, colour, _) in EVENT_STYLES.items()])
    span = e["grab_start"]-offset
    xs = np.asarray([(t-offset)/span for t, _, _ in times])
    pos = np.clip(xs, .08, .86)
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i-1]+.18)
    if pos[-1] > .88:
        pos -= pos[-1]-.88
    for i, ((t, label, colour), x) in enumerate(zip(times, pos)):
        ax.annotate(label, xy=(t, 3.27), xytext=(offset+x*span, 3.65+.55*(i%2)),
                    ha="center", va="center", fontsize=8, color=colour,
                    arrowprops={"arrowstyle": "-", "color": colour, "lw": .6})
    visit = selected_visit(trace)
    if visit is not None:
        v = trace["visits"][visit-1]
        left = max(offset, v["list_visit_start_seconds"]-origin)
        right = v["list_visit_end_seconds"]-origin
        if right > left:
            ax.text((left+right)/2, 3, str(visit), ha="center", va="center",
                    fontsize=8, color="white", weight="bold")
    return fig


def head_rotation(trace):
    fig, ax = figure(2.45)
    offset, e = interaction_axes(trace, ax)
    h = np.asarray(trace["detail"]["head_rotation"], dtype=float)
    ax.axvspan(e["search_start"], e["first_target_focus"], color=COLOURS["Search"],
               alpha=.08, label="Locating a product")
    ax.plot(h[:, 0]+offset, h[:, 1], color=COLOURS["Search"], lw=1.6)
    ax.scatter(h[-1, 0]+offset, h[-1, 1], color=COLOURS["Search"], s=14, zorder=4)
    guides(ax, e, ("search_start", "first_target_focus"))
    ax.set(ylabel="Cumulative head rotation (°)", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.015))
    panel(ax)
    return fig


def controller_speed(trace):
    fig, ax = figure(3.0)
    offset, e = interaction_axes(trace, ax)
    d = trace["detail"]
    s = np.asarray(d["hand_speed"], dtype=float)
    ax.axvspan(e["reach_start"], e["grab_start"], color=COLOURS["Reach"],
               alpha=.10, label="Reaching for a product")
    times = s[:, 0]+offset
    before = times < e["search_start"]
    ax.plot(times, np.where(before, s[:, 1], np.nan), color="#9CA3AF", lw=1.1,
            label="Movement before search")
    ax.plot(times, np.where(~before, s[:, 1], np.nan), color=COLOURS["Reach"], lw=1.1,
            label="Movement during detection window")
    ax.hlines(d["speed_threshold_m_s"], e["search_start"], e["grab_start"],
              color="#B87516", linestyles="--", lw=1.1, label="Effective speed threshold")
    guides(ax, e, ("search_start", "reach_start", "grab_start"))
    ax.set(ylabel="Controller speed (m/s)", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.015))
    panel(ax)
    return fig


def controller_path(trace):
    """Show the recorded 3-D path and the chord used by the reach path ratio."""
    d = trace["detail"]
    xyz = np.asarray(d["reach_path_xyz_m"], dtype=float)
    xyz = xyz-xyz[0]
    fig = plt.figure(figsize=(7.1, 3.65), layout="constrained")
    grid = fig.add_gridspec(1, 2, width_ratios=(2.25, 1))
    ax = fig.add_subplot(grid[0], projection="3d")
    key = fig.add_subplot(grid[1])
    key.set_axis_off()
    ax.plot(*xyz.T, color=COLOURS["Reach"], lw=2, label="Controller path")
    ax.plot(*xyz[[0, -1]].T, color="#222222", ls="--", lw=1.25, label="Straight-line distance")
    ax.scatter(*xyz[[0, -1]].T, color=COLOURS["Reach"], s=22, marker="o", depthshade=False)
    span = max(float(np.ptp(xyz, axis=0).max()), .01)
    for setter, component in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), xyz.T):
        middle = (component.max()+component.min())/2
        setter(middle-.62*span, middle+.62*span)
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("ortho")
    ax.set(xlabel="X position (m)", ylabel="Y position (m)", zlabel="Z position (m)")
    ax.tick_params(labelsize=8, pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
        axis.pane.fill = False
        axis.pane.set_edgecolor("#E5E7EB")
    # Keep endpoint labels outside the data line as far as the actual
    # geometry permits; their anchor remains the recorded endpoint.
    ax.text(*xyz[0], "  Start of reaching", fontsize=8, ha="left")
    ax.text(*xyz[-1], "  Product grab", fontsize=8, ha="left")
    handles, labels = ax.get_legend_handles_labels()
    key.legend(handles, labels, frameon=False, loc="center left", fontsize=9)
    return fig


def grab_intervals(trace):
    fig, ax = figure(2.35)
    starts = pd.DataFrame(trace["grabs"]).grab_start_seconds.to_numpy()
    intervals = np.diff(starts)
    bars = ax.bar(np.arange(1, len(intervals)+1), intervals, color=COLOURS["Search"], width=.68)
    # Highlight only a consecutive pair with exactly the displayed boundaries.
    # This avoids assigning a zero-duration pair to a selected simultaneous grab.
    d = trace["detail"]
    left = d["time_origin_seconds"]
    end = left + d["events"]["grab_start"]
    matches = np.flatnonzero(np.isclose(starts[:-1], left, rtol=0, atol=1e-9)
                             & np.isclose(starts[1:], end, rtol=0, atol=1e-9))
    if len(matches) == 1:
        selected = matches[0]
        bars[selected].set_edgecolor("#20242A")
        bars[selected].set_linewidth(1.5)
        bars[selected].set_label("Selected grab interval")
    ax.axhline(trace["trial"][extractor.PACE], color="#333333", lw=.9, ls="--",
               label=f'Session median: {trace["trial"][extractor.PACE]:.2f} s')
    ax.set(xlabel="Consecutive product grab numbers", ylabel="Time between grab starts (s)",
           ylim=(0, max(float(intervals.max()), .01)*1.12), xlim=(.5, len(intervals)+.5))
    stride = max(1, int(np.ceil(len(intervals)/12)))
    ticks = np.arange(1, len(intervals)+1, stride)
    ax.set_xticks(ticks, [f"{i}–{i+1}" for i in ticks])
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.015))
    panel(ax)
    return fig


def list_visits(trace):
    fig, ax = figure(2.35)
    v = pd.DataFrame(trace["visits"])
    bars = ax.bar(np.arange(1, len(v)+1), v.list_visit_duration_seconds,
           color=["#9CA3AF" if initial else COLOURS["List focus"] for initial in v.is_initial_view],
           width=.68)
    visit = selected_visit(trace)
    if visit is not None:
        bars[visit-1].set_edgecolor("#20242A")
        bars[visit-1].set_linewidth(1.5)
    ax.set(xlabel="Shopping list visit number", ylabel="List viewing duration (s)",
           ylim=(0, max(float(v.list_visit_duration_seconds.max()), .01)*1.12),
           xlim=(.5, len(v)+.5))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    ax.legend(handles=[Patch(color="#9CA3AF", label="Initial visit (excluded from rechecks)"),
                       Patch(color=COLOURS["List focus"], label="Rechecks"),
                       Patch(facecolor="none", edgecolor="#20242A", label="Selected interaction")],
              fontsize=8, frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.015))
    panel(ax)
    return fig


def trial_summary(trace):
    fig, ax = figure(3.0)
    ax.set_axis_off()
    table = [[label, finite_number(trace["trial"][key]), unit]
             for key, label, unit, *_ in descriptive.FEATURES]
    tab = ax.table(cellText=table, colLabels=["Measurement", "Value", "Unit"],
                   cellLoc="left", colLoc="left", colWidths=[.70, .13, .17], bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    for (r, c), cell in tab.get_celld().items():
        cell.set_linewidth(.25)
        cell.set_edgecolor("#E1E5EA")
        if r == 0:
            cell.set_facecolor("#EDF0F3")
            cell.set_text_props(weight="bold")
    return fig


FIGURES = (
    ("01_shopping_session_timeline.pdf", timeline),
    ("02_selected_product_interaction.pdf", zoom),
    ("03_head_rotation.pdf", head_rotation),
    ("04_controller_speed.pdf", controller_speed),
    ("05_controller_path.pdf", controller_path),
    ("06_grab_intervals.pdf", grab_intervals),
    ("07_shopping_list_visits.pdf", list_visits),
    ("08_session_measurements.pdf", trial_summary),
)


def render(trace, directory, combined):
    directory.mkdir()
    with plt.rc_context(STYLE), PdfPages(directory / "worked_example_all.pdf") as individual:
        for filename, draw in FIGURES:
            fig = draw(trace)
            try:
                fig.savefig(directory / filename, bbox_inches="tight", pad_inches=.08)
                trial = trace["trial"]
                # Identify the example in the combined archive only; leave standalone
                # report figures free of participant headers and internal file titles.
                fig.text(.01, -.045, f'{trial["participant_id"]} | {trial["condition_name"]} | '
                         f'Difficulty level {trial["difficulty_level"]} | {filename[:-4].replace("_", " ")}',
                         fontsize=8, color="#555555", ha="left", va="top")
                individual.savefig(fig, bbox_inches="tight", pad_inches=.08)
                combined.savefig(fig, bbox_inches="tight", pad_inches=.08)
            finally:
                plt.close(fig)


def run(measurements, sensitivity_dir, split_path, raw_root, correct_lists, output, *, participant=None):
    if output.exists():
        raise FileExistsError("Choose a new worked-example directory.")
    data, source_hash, manifest = descriptive.load_trials(measurements / "trial_features.csv")
    selection = json.loads((sensitivity_dir / "sensitivity_manifest.json").read_text(encoding="utf-8"))
    if selection.get("threshold_selected") is not True:
        raise ValueError("Use the checked final extraction configuration.")
    train, split_hash = descriptive.training_trials(data, split_path,
        sensitivity_dir / "sensitivity_manifest.json", manifest)
    settings = core.ExtractionSettings(**manifest["extraction_settings"])
    if digest(correct_lists) != manifest["input_sha256"]["correct_lists"]:
        raise ValueError("Product catalogue differs from final extraction.")
    for module in (core, extractor):
        path = Path(module.__file__)
        if digest(path) != manifest["code_sha256"][path.name]:
            raise ValueError(f"Extraction code differs from final extraction: {path.name}")
    catalogue = core.parse_correct_lists(correct_lists)
    grab_path = measurements / "product_grab_events.csv"
    visit_path = measurements / "shopping_list_visits.csv"
    grabs = pd.read_csv(grab_path, float_precision="round_trip")
    visits = pd.read_csv(visit_path, float_precision="round_trip")
    if len(grabs) != manifest["grab_count"]:
        raise ValueError("Saved grab count differs from the extraction manifest.")
    if participant is not None:
        if participant not in set(train.participant_id):
            raise ValueError("A single-participant design preview must use a development participant ID.")
        data = data.loc[data.participant_id.eq(participant)]
    output.mkdir(parents=True)
    (output / "traces").mkdir()
    summaries = []
    notes = ["# Worked examples", "", "One deterministic illustration per participant. "
             "These figures illustrate measurement extraction, not independent event annotations or model evaluation. "
             "Session time is relative to the first recorded sample, including inactive periods. "
             "Figure 01 highlights the interval shown in Figures 02–04. Black markers indicate the start of each valid "
             "product grab. Grab and list visit numbers are displayed where space permits. "
             "Grey denotes the initial list visit, which is excluded from rechecks. "
             "Figure 02 shows complete recorded object-focus episodes, not physiological fixations. "
             "Gaps are not classified as non-task objects. Product focus marks the first focus episode "
             "that satisfies the minimum product-focus duration. The blue and green bars indicate locating "
             "and reaching intervals, which may overlap. Figure 03 shows cumulative head rotation only "
             "during the locating interval. Figure 04 shows controller speed before and during the detection "
             "window; the threshold applies only from the start of search to the product grab. "
             "The start of reaching is obtained from the final qualifying sustained movement block, not "
             "necessarily the first threshold crossing. Figure 05 shows the recorded three-dimensional "
             "controller path relative to its first recorded position within the reaching interval. The dashed "
             "line joins the first and last valid controller positions, not the product centre; the axes have "
             "equal metric scales. Endpoint labels refer to these recorded samples. Figure 06 shows time between "
             "consecutive grab starts, outlining the pair that matches the selected interval when present. Figure 07 shows list visit durations, "
             "with the selected list visit outlined. Figure 08 reports all ten session-level measurements.", ""]
    development = set(train.participant_id)
    with PdfPages(output / "worked_examples_all.pdf") as combined:
        for participant, group in data.groupby("participant_id", sort=True):
            attempts = []
            chosen = None
            for trial in ordered_trials(group):
                g = trial_rows(grabs, trial).sort_values(["grab_start_seconds", "hand"], kind="stable").reset_index(drop=True)
                v = trial_rows(visits, trial).sort_values(["list_visit_start_seconds", "list_visit_end_seconds"]).reset_index(drop=True)
                candidates = eligible_grabs(g, v, trial["median_product_search_duration_seconds"])
                if not candidates:
                    attempts.append([trial["condition_name"], trial["difficulty_level"], "No eligible grab"])
                    continue
                meta, cache, episodes, vv, gg, raw_path = reproduce(
                    trial, g, v, raw_root, catalogue, settings)
                for index in candidates:
                    try:
                        d = detail_trace(meta, cache, episodes, vv, gg, index, settings, catalogue)
                    except ValueError as error:
                        attempts.append([trial["condition_name"], trial["difficulty_level"], str(error)])
                        continue
                    times = cache.time_seconds()
                    times = times[np.isfinite(times)]
                    chosen = {"trial": trial, "partition": "development" if participant in development else "reserved",
                              "grabs": records(g[GRAB_FIELDS]), "visits": records(v[LIST_FIELDS]),
                              "recording_bounds_seconds": [float(times.min()), float(times.max())],
                              "grab_number": int(index+1), "detail": d, "raw_sha256": digest(raw_path)}
                    # Convert NaN in saved trial values to null for portable JSON.
                    chosen["trial"] = records(pd.DataFrame([trial]))[0]
                    break
                if chosen is not None:
                    break
            if chosen is None:
                summaries.append({"participant_id": participant, "status": "Unavailable", "attempts": attempts})
                notes.append(f"- {participant}: no qualifying example; see manifest.")
                continue
            trace_path = output / "traces" / f"{participant}.json"
            trace_path.write_text(json.dumps(chosen, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            render(chosen, output / participant, combined)
            summaries.append({"participant_id": participant, "status": "Available", "partition": chosen["partition"],
                              "condition": chosen["trial"]["condition_name"], "level": chosen["trial"]["difficulty_level"],
                              "grab_number": chosen["grab_number"], "trace_sha256": digest(trace_path), "attempts": attempts})
            notes.append(f'- {participant}: {chosen["trial"]["condition_name"]}, difficulty '
                         f'{chosen["trial"]["difficulty_level"]}, interaction {chosen["grab_number"]} '
                         f'({chosen["partition"]}).')
            notes.extend(["", "| Measurement | Value | Unit |", "|---|---:|---|"])
            for key, label, unit, *_ in descriptive.FEATURES:
                notes.append(f'| {label} | {finite_number(chosen["trial"][key])} | {unit} |')
            e = d["events"]
            notes.extend(["", f'Interaction: locating {e["first_target_focus"]-e["search_start"]:.3f} s; '
                          f'non-task focus {d["non_task_seconds"]:.3f} s; '
                          f'head rotation {d["head_rotation_degrees"]:.3f}°; '
                          f'reaching {e["grab_start"]-e["reach_start"]:.3f} s; '
                          f'path {d["path_length_m"]:.4f} m; endpoint distance '
                          f'{d["endpoint_distance_m"]:.4f} m; ratio {d["reach_path_ratio"]:.4f}.', ""])
            print(f"Worked example: {participant}", flush=True)
    (output / "figure_captions.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    (output / "worked_example_manifest.json").write_text(json.dumps({
        "trial_features_sha256": source_hash, "split_sha256": split_hash,
        "grab_audit_sha256": digest(grab_path), "list_audit_sha256": digest(visit_path),
        "extraction_settings": manifest["extraction_settings"], "extraction_code_sha256": manifest["code_sha256"],
        "plot_code_sha256": digest(__file__), "selection": "Visual first; level nearest 2; nearest median search among eligible grabs",
        "preview_participant": participant, "figure_files": [name for name, _ in FIGURES], "examples": summaries}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f'Generated {sum(r["status"] == "Available" for r in summaries)}/{len(summaries)} worked examples.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurements", "sensitivity-dir", "holdout-split", "raw-root", "correct-lists", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--participant", help="Render one development participant for design review (e.g. P01).")
    a = parser.parse_args()
    run(a.measurements, a.sensitivity_dir, a.holdout_split, a.raw_root, a.correct_lists, a.output_dir,
        participant=a.participant)


if __name__ == "__main__":
    main()
