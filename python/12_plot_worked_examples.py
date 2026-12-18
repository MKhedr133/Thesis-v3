"""Create standalone worked-example figures for all sessions from the checked extraction."""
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
from matplotlib.lines import Line2D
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


def eligible_grabs(grabs, visits, median_search):
    """Return candidate row positions, nearest to the trial's search median first."""
    candidates = []
    if pd.isna(median_search) or not np.isfinite(median_search):
        return candidates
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


def reproduce(trial, saved_grabs, saved_visits, raw_root, catalogue, settings, reach_method="raw", *, qc):
    """Read one tracker and reuse the exact maintained detection and aggregation functions."""
    meta = dict(trial)
    meta["difficulty_level"] = int(trial["recorded_difficulty_code"])
    meta.update(language=qc["language"], participant_group=qc["participant_group"])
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
        search_intervals=searches, cache=cache, all_grabs=True, reach_method=reach_method).intervals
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
    values = [np.median(np.diff(grabs.grab_start_seconds)) if len(grabs) > 1 else np.nan,
              pace.list_recheck_count if episodes else np.nan,
              pace.total_list_recheck_duration_seconds if episodes else np.nan,
              locate.median_time_to_target_seconds,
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


FOCUS_COLOURS = {
    "Shopping list": "#B87516", "Shopping cart": "#56B4E9", "Shelves": "#A6A09A",
    "Products": "#0072B2", "Non-task objects": "#9256A8", "Other / unclassified": "#D1D5DB",
}
SHELF_NAMES = {"mainshelf", "main shelf", "first shelf", "second shelf",
               "third shelf", "fourth shelf", "shelf"}
CART_NAMES = {"cart", "shopping_basket", "basket", "shopping cart", "shopping basket"}
# Additional product identities verified in recorded focus names. This is a
# display-only inventory, not an extension of the shopping-list catalogue.
DISPLAY_PRODUCTS = {
    "blue yogurt cup", "brown sandwich", "orange santa bottle", "red chips can",
    "red peanut butter jar", "white milk carton", "yellow lemon", "blue pizza dough roll",
}


def display_focus_category(episode, catalogue, grabbed_products):
    """Visual classification only; never use the shared MainShelf tag as a shelf label."""
    name = core._focus_name_key(episode.canonical_focus_name)
    raw_name = core._focus_name_key(episode.raw_focus_name)
    tag = core._focus_name_key(episode.cleaned_focus_tag)
    raw_tag = core._focus_name_key(episode.raw_focus_tag)
    if core._is_explicitly_irrelevant_focus(episode):
        return "Non-task objects"
    if core.detect_list_visits([episode]):
        return "Shopping list"
    # Check the original engine labels too; the catalogue may canonicalise a
    # name. Exact matching avoids classifying an NPC cart as the shopping cart.
    if CART_NAMES.intersection((name, raw_name, tag, raw_tag)):
        return "Shopping cart"
    if (catalogue.canonicalize(name) in catalogue.all_canonical_products
            or name in grabbed_products or raw_name in DISPLAY_PRODUCTS):
        return "Products"
    if name in SHELF_NAMES:
        return "Shelves"
    return "Other / unclassified"


def active_recording(cache):
    """Use a verified contiguous active window, never assume that the first 90 s are the task."""
    times = np.asarray(cache.time_seconds(), dtype=float)
    finite = np.isfinite(times)
    if not finite.any():
        raise ValueError("No recorded timestamps.")
    lo, hi = float(times[finite].min()), float(times[finite].max())
    blackout = cache.blackout_values()
    # The source notes define screen-off data as active. A single observed
    # contiguous screen-off period can establish its boundaries, not the
    # nominal 90-second protocol duration.
    if blackout is not None:
        active = np.flatnonzero(finite & ~blackout)
        if len(active) and np.all(np.diff(active) == 1):
            start, last = int(active[0]), int(active[-1])
            end = float(times[last+1]) if last+1 < len(times) and finite[last+1] else float(times[last])
            begin = float(times[start])
            if end > begin:
                step = np.diff(times[active])
                step = step[np.isfinite(step) & (step > 0)]
                tolerance = max(.10, 2*float(np.median(step))) if len(step) else .10
                verified = abs((end-begin)-90.) <= tolerance
                return {"bounds_seconds": [begin, end],
                        "nominal_90s_verified": bool(verified),
                        "source": "contiguous_screen_off"}
    return {"bounds_seconds": [lo, hi], "nominal_90s_verified": False,
            "source": "recorded_span_no_unique_active_window"}


def session_focus(episodes, catalogue, grabs, cache):
    """Save complete recorded focus episodes and explicit category mapping for audit."""
    products = {core._focus_name_key(v) for v in grabs.canonical_product_name}
    rows, mapping = [], {}
    for ep in episodes:
        cat = display_focus_category(ep, catalogue, products)
        name = core._focus_name_key(ep.canonical_focus_name)
        rows.append([float(ep.focus_start_seconds), float(ep.focus_end_seconds), cat, name])
        mapping[(ep.raw_focus_name, ep.raw_focus_tag)] = cat
    # Keep blackout intervals blank in the visualization, without changing
    # the complete focus episodes used by the frozen extractor.
    times = np.asarray(cache.time_seconds(), dtype=float)
    blackout = cache.blackout_values()
    if blackout is not None:
        active = np.flatnonzero(np.isfinite(times) & ~blackout)
        runs = np.split(active, np.flatnonzero(np.diff(active) != 1)+1)
        windows = []
        for run in runs:
            if len(run):
                last = int(run[-1])
                end = times[last+1] if last+1 < len(times) and np.isfinite(times[last+1]) else times[last]
                windows.append((float(times[run[0]]), float(end)))
        rows = [[max(a,l), min(b,r), cat, name] for a,b,cat,name in rows
                for l,r in windows if min(b,r) > max(a,l)]
    return rows, [[name, tag, category] for (name,tag),category in sorted(mapping.items())]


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
    offset = d["time_origin_seconds"] - trace["session_window"]["bounds_seconds"][0]
    return offset, {k: v + offset if v is not None else None
                    for k, v in d["events"].items()}


TIME_LABEL = "Session time (s)"


def number_events(ax, times, y, duration):
    """Number all visible grabs in order, staggering only crowded labels."""
    last = []
    for i, t in enumerate(times, 1):
        if not 0 <= t <= duration:
            continue
        row = next((j for j, previous in enumerate(last)
                    if t - previous >= .037 * duration), len(last))
        if row == len(last):
            last.append(t)
        else:
            last[row] = t
        ax.text(t, y - .20 * row, str(i), ha="center", va="center",
                fontsize=7, color="#333333")
    return max(0, len(last) - 1)


def focus_strip(ax, trace, origin, lo, hi, y, *, target=None):
    """One category strip, using complete episodes and actual session timestamps."""
    grouped = {cat: [] for cat in FOCUS_COLOURS}
    target_rows = []
    for a,b,category,name in trace["session_focus"]:
        left,right = max(a-origin,lo), min(b-origin,hi)
        if right <= left:
            continue
        grouped[category].append((left,right-left))
        if target is not None and category == "Products" and name == target:
            target_rows.append((left,right-left))
    for category, spans in grouped.items():
        if spans:
            ax.broken_barh(spans, (y-.24,.48), facecolors=FOCUS_COLOURS[category], linewidths=0)
    if target_rows:
        ax.broken_barh(target_rows, (y-.24,.48), facecolors="#00456C", linewidths=0)


def focus_key(*, target=False):
    patches = [Patch(facecolor=c,label=k) for k,c in FOCUS_COLOURS.items()]
    if target:
        patches.append(Patch(facecolor="#00456C", label="Target product"))
    return patches


def lanes(ax, grabs, origin, lo, hi):
    for y, colour, start, end in [(2,"Search","search_start_seconds","first_target_focus_seconds"),
                                  (1,"Reach","reach_start_seconds","grab_start_seconds")]:
        for a,b in zip(grabs[start],grabs[end]):
            if pd.notna(a) and pd.notna(b):
                a,b = max(a-origin,lo), min(b-origin,hi)
                if b > a:
                    ax.broken_barh([(a,b-a)], (y-.24,.48), facecolors=COLOURS[colour])
                elif a == b:
                    ax.plot(a,y,marker="|",color=COLOURS[colour],markersize=7)
    starts = grabs.grab_start_seconds.to_numpy()-origin
    for t in np.unique(starts):
        if lo <= t <= hi:
            ax.plot(t,0,"o",color="#222222",markersize=4,zorder=5)
    ax.set(yticks=[0,1,2,3], yticklabels=["Product grabs","Reaching for a product",
           "Locating a product","Focused objects"], ylim=(-.45,3.55))
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x",color="#E5E7EB",lw=.5)
    ax.set_axisbelow(True)


def session_axes(trace, height):
    origin, finish = trace["session_window"]["bounds_seconds"]
    duration = finish-origin
    fig, ax = figure(height)
    if trace["detail"] is not None:
        _, events = trial_clock(trace)
        ax.axvspan(events["search_start"], events["grab_start"], facecolor="#DCEAF3",
                   edgecolor="#0072B2", alpha=.55, linestyle="--", linewidth=1.1, zorder=0)
    ax.set(xlim=(0, duration), xlabel=TIME_LABEL)
    if np.isclose(duration, 90.):
        ax.set_xticks(np.arange(0,91,15))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#E5E7EB", lw=.5)
    ax.set_axisbelow(True)
    return fig, ax, origin, duration


def selection_patch(label="Selected interaction"):
    return Patch(facecolor="#DCEAF3", edgecolor="#0072B2", linestyle="--",
                 label=label)


def timeline(trace):
    """Separate rows for recorded focus, with no shopping activity overlay."""
    fig, ax, origin, duration = session_axes(trace, 3.2)
    categories = list(FOCUS_COLOURS)
    for i, category in enumerate(categories):
        spans = [(max(a-origin,0), min(b-origin,duration)-max(a-origin,0))
                 for a,b,cat,_ in trace["session_focus"] if cat == category
                 and min(b-origin,duration)>max(a-origin,0)]
        if spans:
            ax.broken_barh(spans,(i-.24,.48),facecolors=FOCUS_COLOURS[category],linewidths=0)
    ax.set(yticks=range(len(categories)), yticklabels=categories,
           ylim=(len(categories)-.5,-.5))
    if trace["detail"] is not None:
        ax.legend(handles=[selection_patch()], frameon=False, loc="lower right",
                  bbox_to_anchor=(1,1.01), fontsize=8)
    return fig


def activities(trace):
    fig, ax, origin, duration = session_axes(trace, 2.8)
    grabs = pd.DataFrame(trace["grabs"], columns=GRAB_FIELDS)
    for y, start, end, colour in (
        (2,"search_start_seconds","first_target_focus_seconds",COLOURS["Search"]),
        (1,"reach_start_seconds","grab_start_seconds",COLOURS["Reach"]),
        (0,"grab_start_seconds","grab_release_seconds","#6B7280")):
        for a,b in zip(grabs[start],grabs[end]):
            if pd.notna(a) and pd.notna(b):
                a,b=max(a-origin,0),min(b-origin,duration)
                if b>a:
                    ax.broken_barh([(a,b-a)],(y-.22,.44),facecolors=colour)
    starts = grabs.grab_start_seconds.to_numpy(dtype=float)-origin
    for t in starts:
        if 0 <= t <= duration:
            ax.plot(t,0,"o",color="#222222",markersize=3.5,zorder=5)
    extra_rows = number_events(ax, starts, -.35, duration)
    ax.set(yticks=[0,1,2], yticklabels=["Holding a product","Reaching for a product","Locating a product"],
           ylim=(-.55 - .20 * extra_rows,2.55))
    handles = [Line2D([0],[0],marker="o",ls="none",color="#222222",
                      label="Grab start (numbered in order)")] if len(grabs) else []
    if trace["detail"] is not None:
        handles.append(selection_patch(f'Grab {trace["grab_number"]}: interaction shown in detail'))
    if handles:
        ax.legend(handles=handles, frameon=False,ncol=2,loc="lower right",
                  bbox_to_anchor=(1,1.01),fontsize=8)
    return fig


def interaction_axes(trace, ax):
    offset, e = trial_clock(trace)
    pad = .025*(e["grab_start"]-offset)
    ax.set(xlim=(offset-pad, e["grab_start"]+pad), xlabel=TIME_LABEL)
    return offset, e


EVENT_STYLES = {
    "search_start": ("Start of search", "#737780", ":"),
    "first_target_focus": ("First valid product focus", COLOURS["Search"], "--"),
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
    """Show the recorded controller speed and the selected reaching interval."""
    d = trace["detail"]
    fig, ax = figure(3.8)
    offset, e = interaction_axes(trace, ax)
    ax.set_title(f'Grab {trace["grab_number"]}: {d["target_product"]} ({d["hand"]} controller)',
                 loc="left")
    s = np.asarray(d["hand_speed"], dtype=float)
    reach_duration = e["grab_start"] - e["reach_start"]
    reach = ax.axvspan(e["reach_start"], e["grab_start"], facecolor=COLOURS["Reach"],
                      edgecolor=COLOURS["Reach"], alpha=.12,
                      label=f"Reaching ({reach_duration:.2f} s)")
    ax.plot(s[:, 0] + offset, s[:, 1], color="#343E4C", lw=1.1)
    threshold = d["speed_threshold_m_s"]
    ax.hlines(threshold, e["search_start"], e["grab_start"],
              color="#B87516", linestyles="--", lw=1.1)
    guides(ax, e, tuple(EVENT_STYLES))
    ax.set(ylabel="Controller speed (m/s)", ylim=(0, None))
    panel(ax)
    # Matplotlib fills legend columns first: reach/threshold, search/reach start,
    # first valid focus/grab. The event boundaries remain at their recorded times.
    handles = [reach, Line2D([0], [0], color="#B87516", ls="--",
                             label=f"Speed threshold ({threshold:.3f} m/s)")]
    for key in ("search_start", "reach_start", "first_target_focus", "grab_start"):
        label, colour, style = EVENT_STYLES[key]
        handles.append(Line2D([0], [0], color=colour, ls=style, label=label))
    ax.legend(handles=handles, frameon=False, ncol=3, fontsize=8,
              loc="upper center", bbox_to_anchor=(.5, -.22), columnspacing=1.1)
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
    ax.scatter(*xyz[0], facecolors="white", edgecolors=COLOURS["Reach"],
               s=34, marker="o", linewidths=1.3, depthshade=False, label="Start of reaching")
    ax.scatter(*xyz[-1], color=COLOURS["Reach"], s=28, marker="o",
               depthshade=False, label="Product grab")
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
    # Endpoint marker labels in the key avoid overlap with metric axes.
    handles, labels = ax.get_legend_handles_labels()
    key.legend(handles, labels, frameon=False, loc="center left", fontsize=9)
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
    ("01_session_focus.pdf", timeline),
    ("02_session_activities.pdf", activities),
    ("03_selected_product_interaction.pdf", zoom),
    ("04_controller_path.pdf", controller_path),
)


def render(trace, directory, combined):
    directory.mkdir(parents=True)
    with plt.rc_context(STYLE):
        summary = trial_summary(trace)
        try:
            summary.savefig(directory / "session_measurements.pdf", bbox_inches="tight", pad_inches=.08)
        finally:
            plt.close(summary)
        if trace["session_window"] is None:
            return ["session_measurements.pdf"]
        figures = FIGURES if trace["detail"] is not None else FIGURES[:2]
        with PdfPages(directory / "worked_example_all.pdf") as individual:
            for filename, draw in figures:
                fig = draw(trace)
                try:
                    fig.savefig(directory / filename, bbox_inches="tight", pad_inches=.08)
                    trial = trace["trial"]
                    fig.text(.01, -.045, f'{trial["participant_id"]} | {trial["condition_name"]} | '
                             f'Difficulty level {trial["difficulty_level"]} | {filename[:-4].replace("_", " ")}',
                             fontsize=8, color="#555555", ha="left", va="top")
                    individual.savefig(fig, bbox_inches="tight", pad_inches=.08)
                    combined.savefig(fig, bbox_inches="tight", pad_inches=.08)
                finally:
                    plt.close(fig)
        return ["session_measurements.pdf", "worked_example_all.pdf", *[name for name, _ in figures]]


def session_trace(trial, grabs, visits, qc, raw_root, catalogue, settings, reach_method,
                  partition, display_seconds):
    """Build one session trace; never substitute a different session for missing detail."""
    trace = {"trial": records(pd.DataFrame([trial]))[0], "partition": partition,
             "grabs": records(grabs[GRAB_FIELDS]), "visits": records(visits[LIST_FIELDS]),
             "recording_bounds_seconds": None, "grab_number": None, "detail": None,
             "raw_sha256": None, "session_window": None, "session_focus": [], "focus_mapping": []}
    attempts = []
    # The extraction QC records whether the tracker was processed, including
    # zero-grab sessions. Never infer unavailable metadata from a grab row.
    if not qc["tracker_loaded"] or pd.isna(qc["real_product_grab_count"]):
        return trace, ["Tracker unavailable in saved extraction QC."]
    meta, cache, episodes, vv, gg, raw_path = reproduce(
        trial, grabs, visits, raw_root, catalogue, settings, reach_method, qc=qc)
    times = np.asarray(cache.time_seconds(), dtype=float)
    times = times[np.isfinite(times)]
    trace["raw_sha256"] = digest(raw_path)
    if not len(times):
        return trace, ["No finite recorded timestamps."]
    trace["recording_bounds_seconds"] = [float(times.min()), float(times.max())]
    window = active_recording(cache)
    lo, hi = window["bounds_seconds"]
    if hi <= lo:
        return trace, ["No positive recorded session duration."]
    if display_seconds is not None:
        if hi-lo < display_seconds-1e-9:
            raise ValueError("Recorded display window is shorter than requested.")
        window = {**window, "bounds_seconds": [lo, lo+display_seconds],
                  "source": window["source"] + "; display crop",
                  "display_crop_seconds": display_seconds}
    focus, mapping = session_focus(episodes, catalogue, gg, cache)
    trace.update(session_window=window, session_focus=focus, focus_mapping=mapping)
    candidates = eligible_grabs(grabs, visits, trial["median_product_search_duration_seconds"])
    for index in candidates:
        try:
            detail = detail_trace(meta, cache, episodes, vv, gg, index, settings, catalogue)
            detail["target_product"] = core._focus_name_key(gg.iloc[index].canonical_product_name)
            lo, hi = window["bounds_seconds"]
            if (detail["time_origin_seconds"] < lo-1e-9
                    or detail["time_origin_seconds"]+detail["events"]["grab_start"] > hi+1e-9):
                raise ValueError("Selected interaction outside the display window.")
        except ValueError as error:
            attempts.append(f"Grab {index+1}: {error}")
            continue
        trace.update(grab_number=int(index+1), detail=detail)
        break
    if not candidates:
        attempts.append("No eligible grab in this session.")
    return trace, attempts


def run(measurements, sensitivity_dir, split_path, raw_root, correct_lists, output, *, participant=None, condition=None, level=None, display_seconds=None):
    if output.exists():
        raise FileExistsError("Choose a new worked-example directory.")
    data, source_hash, manifest = descriptive.load_trials(measurements / "trial_features.csv")
    selection = json.loads((sensitivity_dir / "sensitivity_manifest.json").read_text(encoding="utf-8"))
    if selection.get("threshold_selected") is not True:
        raise ValueError("Use the checked final extraction configuration.")
    train, split_hash = descriptive.training_trials(data, split_path,
        sensitivity_dir / "sensitivity_manifest.json", manifest)
    settings = core.ExtractionSettings(**manifest["extraction_settings"])
    reach_method = manifest.get("reach_method", "raw")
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
    qc_path = measurements / "feature_extraction_qc.csv"
    qc = pd.read_csv(qc_path, float_precision="round_trip")
    if len(qc) != len(data) or qc.duplicated(KEY).any() or not (
            pd.MultiIndex.from_frame(data[KEY]).difference(pd.MultiIndex.from_frame(qc[KEY])).empty):
        raise ValueError("Extraction QC must contain exactly one row per saved trial.")
    if len(grabs) != manifest["grab_count"]:
        raise ValueError("Saved grab count differs from the extraction manifest.")
    if participant is not None:
        if participant not in set(train.participant_id):
            raise ValueError("A single-participant design preview must use a development participant ID.")
        data = data.loc[data.participant_id.eq(participant)]
    if (condition is None) != (level is None) or (condition is not None and participant is None):
        raise ValueError("Select participant, condition and difficulty together.")
    if condition is not None:
        data = data.loc[data.condition_name.eq(condition) & data.difficulty_level.eq(level)]
        if len(data) != 1:
            raise ValueError("Expected exactly one worked-example session.")
    if display_seconds is not None and participant is None:
        raise ValueError("A display crop is only supported for development previews.")
    if display_seconds is not None and (not np.isfinite(display_seconds) or display_seconds <= 0):
        raise ValueError("Display duration must be positive.")
    output.mkdir(parents=True)
    summaries = []
    notes = ["# Worked example", "",
             "Illustration of measurement extraction, not independently annotated events or model performance.",
             f"Reach detector: {reach_method}.",
             "Figures 01 and 02 share the same displayed session-time axis. "
             "Focus rows show complete engine-labelled episodes; blank regions are unassigned, incomplete or unavailable. "
             "Holding extends from a valid grab start to release; locating and reaching may overlap. "
             "Figure 03 shows recorded controller speed, the speed threshold and the detected reaching interval, "
             "with the start of search, first valid product focus, start of reaching and product grab marked. "
             "The reach threshold is applied within the accepted search-to-grab window. "
             "Isolated zero-speed samples can be bridged under the approved detector without changing coordinates or speeds. "
             "Figure 04 uses equal metric scales and shows the recorded trajectory and endpoint chord. "
             "Session measurement values are calculated from the entire recorded trial, not the display crop.", ""]
    development = set(train.participant_id)
    with PdfPages(output / "worked_examples_all.pdf") as combined:
        for trial in data.sort_values(["participant_id", "condition_name", "difficulty_level"]).to_dict("records"):
            participant_id = trial["participant_id"]
            condition_name = trial["condition_name"]
            difficulty_level = int(trial["difficulty_level"])
            partition = "development" if participant_id in development else "reserved"
            g = trial_rows(grabs, trial).sort_values(["grab_start_seconds", "hand"], kind="stable").reset_index(drop=True)
            v = trial_rows(visits, trial).sort_values(["list_visit_start_seconds", "list_visit_end_seconds"]).reset_index(drop=True)
            q = trial_rows(qc, trial).iloc[0]
            trace, attempts = session_trace(trial, g, v, q, raw_root, catalogue, settings,
                                            reach_method, partition, display_seconds)
            relative = Path(participant_id) / condition_name / f"Level_{difficulty_level}"
            directory = output / relative
            files = render(trace, directory, combined)
            trace_path = directory / "trace.json"
            trace_path.write_text(json.dumps(trace, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            detail = trace["detail"]
            status = "Available" if detail is not None else "Unavailable"
            summaries.append({"participant_id": participant_id, "status": status, "partition": partition,
                              "condition": condition_name, "level": difficulty_level,
                              "grab_number": trace["grab_number"], "trace_sha256": digest(trace_path),
                              "attempts": attempts, "session_window": trace["session_window"],
                              "directory": relative.as_posix(), "files": [*files, "trace.json"],
                              "session_figures_available": trace["session_window"] is not None})
            notes.append(f"- {participant_id}: {condition_name}, difficulty {difficulty_level} "
                         f"({partition}); detailed interaction {status.lower()}.")
            window = trace["session_window"]
            if window is not None:
                lo, hi = window["bounds_seconds"]
                notes.append(f"Displayed period: {hi-lo:.2f} s; source: {window['source']}; "
                             f"90-second duration verified: {window['nominal_90s_verified']}.")
            if detail is None:
                notes.append("Interaction detail unavailable: " + "; ".join(attempts))
            notes.extend(["", "| Measurement | Value | Unit |", "|---|---:|---|"])
            for key, label, unit, *_ in descriptive.FEATURES:
                notes.append(f'| {label} | {finite_number(trace["trial"][key])} | {unit} |')
            if detail is not None:
                e = detail["events"]
                notes.extend(["", f'Interaction {trace["grab_number"]}: locating {e["first_target_focus"]-e["search_start"]:.3f} s; '
                              f'non-task focus {detail["non_task_seconds"]:.3f} s; '
                              f'head rotation {detail["head_rotation_degrees"]:.3f}°; '
                              f'reaching {e["grab_start"]-e["reach_start"]:.3f} s; '
                              f'path {detail["path_length_m"]:.4f} m; endpoint distance '
                              f'{detail["endpoint_distance_m"]:.4f} m; ratio {detail["reach_path_ratio"]:.4f}.'])
            notes.append("")
            print(f"Worked example: {relative.as_posix()} ({status})", flush=True)
    (output / "figure_captions.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    (output / "worked_example_manifest.json").write_text(json.dumps({
        "trial_features_sha256": source_hash, "split_sha256": split_hash,
        "grab_audit_sha256": digest(grab_path), "list_audit_sha256": digest(visit_path), "qc_sha256": digest(qc_path),
        "extraction_settings": manifest["extraction_settings"], "reach_method": reach_method, "extraction_code_sha256": manifest["code_sha256"],
        "plot_code_sha256": digest(__file__), "selection": "One per session; nearest session median search among eligible grabs",
        "preview_participant": participant, "preview_condition": condition, "preview_level": level, "display_seconds": display_seconds,
        "intended_use": "descriptive illustration only; reserved sessions not for method selection", "figure_files": [name for name, _ in FIGURES], "summary_file": "session_measurements.pdf", "examples": summaries}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f'Generated {len(summaries)} session folders; '
          f'{sum(r["session_figures_available"] for r in summaries)} with session figures; '
          f'{sum(r["status"] == "Available" for r in summaries)} with detailed interactions.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurements", "sensitivity-dir", "holdout-split", "raw-root", "correct-lists", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--participant", help="Render one development participant for design review (e.g. P01).")
    parser.add_argument("--condition", choices=descriptive.CONDITIONS)
    parser.add_argument("--level", type=int, choices=range(4))
    parser.add_argument("--display-seconds", type=float)
    a = parser.parse_args()
    run(a.measurements, a.sensitivity_dir, a.holdout_split, a.raw_root, a.correct_lists, a.output_dir,
        participant=a.participant, condition=a.condition, level=a.level, display_seconds=a.display_seconds)


if __name__ == "__main__":
    main()

