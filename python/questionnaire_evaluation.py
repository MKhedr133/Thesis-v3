#!/usr/bin/env python3
"""Descriptive interface evaluation; never fit or modify prediction models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook

METHODS = ('SHAP', 'Decision tree & Mamdani', 'Fuzzy C-means & Sugeno')
PREFERENCES = (*METHODS, 'None of the interfaces were helpful', 'Not sure')
CRITERIA = ('Understanding', 'Amount of information', 'Helpfulness')
SCALES = (
    ('Not at all familiar', 'Slightly familiar', 'Moderately familiar', 'Very familiar', 'Extremely familiar'),
    ('Very difficult', 'Somewhat difficult', 'Neither difficult nor easy', 'Somewhat easy', 'Very easy'),
    ('Far too little', 'Slightly too little', 'About right', 'Slightly too much', 'Far too much'),
    ('Not at all helpful', 'Slightly helpful', 'Moderately helpful', 'Very helpful', 'Extremely helpful'),
)
PREFIXES = ('Before today, how familiar', 'How easy was it', 'Did this interface provide', 'How helpful was the explanation')
INK, TEAL, PAPER = '#153638', '#00796F', '#F5F3EE'
RATING_COLOURS = ('#A64C40', '#E3AA99', '#C9CECA', '#83BDB2', '#00796F')
AMOUNT_COLOURS = ('#346A9C', '#A4C7E4', '#C9CECA', '#F0BD87', '#AE591D')


def score(value, labels):
    match = re.fullmatch(r'([1-5]):\s*(.+)', str(value).strip())
    if not match or match[2] != labels[int(match[1]) - 1]:
        raise ValueError('Missing or unexpected rating; check export and scale labels.')
    return int(match[1])


def read_export(path, order):
    if len(order) != 3 or set(order) != set(METHODS):
        raise ValueError('Specify each interface exactly once in questionnaire order.')
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book.active
        sheet.reset_dimensions()  # Some Forms exports report a 1-cell dimension.
        rows = list(sheet.values)
    finally:
        book.close()
    if not rows or len(rows[0]) != 18:
        raise ValueError('Unexpected questionnaire layout.')
    headers = [str(x).strip() for x in rows[0]]
    expected = [PREFIXES[0], *PREFIXES[1:] * 3, 'Which of the three', 'What was the main reason', 'What would you change']
    if headers[:5] != ['ID', 'Start time', 'Completion time', 'Email', 'Name'] or any(
        not h.startswith(p) for h, p in zip(headers[5:], expected)
    ):
        raise ValueError('Unexpected question order; check the original form.')
    data = [r for r in rows[1:] if any(v is not None for v in r)]
    ids = [r[0] for r in data]
    if not ids or None in ids or len(ids) != len(set(ids)):
        raise ValueError('Missing or duplicate response ID, or empty export.')
    familiarity = []
    ratings = {m: [[] for _ in CRITERIA] for m in METHODS}
    preference = Counter()
    comments = []
    for i, row in enumerate(data, 1):
        familiarity.append(score(row[5], SCALES[0]))
        for j, method in enumerate(order):
            for k in range(3):
                ratings[method][k].append(score(row[6 + 3*j + k], SCALES[k+1]))
        selected = {v.strip() for v in str(row[15] or '').split(';') if v.strip()}
        if not selected or not selected.issubset(PREFERENCES):
            raise ValueError('Missing or unexpected preference option.')
        preference.update(selected)
        comments.append((f'R{i:02}', row[16] or '', row[17] or ''))
    return familiarity, ratings, preference, comments


def summary(values):
    counts = [values.count(i) for i in range(1, 6)]
    return [len(values), mean(values), median(values), stdev(values) if len(values) > 1 else '', *counts]


def save(fig, folder, name):
    for ext in ('png', 'svg'):
        fig.savefig(folder / f'{name}.{ext}', dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def count_plot(labels, counts, n, title, subtitle, folder, name):
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=PAPER)
    fig.subplots_adjust(left=.37, right=.88, top=.75, bottom=.16)
    ax.set_facecolor(PAPER)
    ax.barh(labels, counts, color=TEAL, height=.54)
    ax.invert_yaxis()
    for i, count in enumerate(counts):
        ax.text(count + n*.025, i, f'{count} ({100*count/n:.1f}%)', va='center', color=INK, fontsize=13)
    ax.set(xlim=(0, n*1.17), xlabel='Respondents (count)')
    ax.set_xticks(range(0, n+1, max(1, n//5)))
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.text(.05, .91, title, fontsize=25, weight='bold', color=INK)
    fig.text(.05, .83, subtitle, fontsize=13, color=INK)
    save(fig, folder, name)


def rating_plot(ratings, k, n, folder):
    labels = SCALES[k+1]
    colours = AMOUNT_COLOURS if k == 1 else RATING_COLOURS
    fig, ax = plt.subplots(figsize=(12, 5.4), facecolor=PAPER)
    fig.subplots_adjust(left=.29, right=.87, top=.72, bottom=.28)
    ax.set_facecolor(PAPER)
    for i, method in enumerate(METHODS):
        values = ratings[method][k]
        counts = summary(values)[4:]
        left = -sum(counts[:2]) - counts[2]/2
        for j, count in enumerate(counts):
            ax.barh(i, count, left=left, color=colours[j], height=.51, edgecolor=PAPER, linewidth=1)
            if count:
                ax.text(left+count/2, i, str(count), ha='center', va='center', fontsize=13,
                        color='white' if j in (0, 4) else INK, weight='bold')
            left += count
        ax.text(1.04, i, f'{mean(values):.2f}', transform=ax.get_yaxis_transform(), va='center', fontsize=14, weight='bold', color=INK)
    ax.set_yticks(range(3), METHODS)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, linewidth=.9, zorder=0)
    ax.set_xlim(-n, n)
    ticks = sorted({-n, -(n//2), 0, n//2, n})
    ax.set_xticks(ticks, [str(abs(t)) for t in ticks])
    ax.set_xlabel('Respondents (count; midpoint category centred)')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.text(1.04, 1.06, 'Mean /5', transform=ax.transAxes, fontsize=12, color=INK)
    fig.text(.05, .91, CRITERIA[k], fontsize=25, weight='bold', color=INK)
    subtitle = 'Desired response: about right (3)' if k == 1 else 'Higher ratings indicate a more favourable response'
    fig.text(.05, .83, f'n = {n} per interface | {subtitle}', fontsize=13, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    fig.legend(handles, [f'{j+1}: {s}' for j, s in enumerate(labels)], loc='lower center', ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(.5, .035))
    save(fig, folder, f'0{k+2}_{("understanding", "information", "helpfulness")[k]}')


def run(path, order, folder):
    familiarity, ratings, preference, comments = read_export(path, order)
    n = len(familiarity)
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'text.color': INK,
                         'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'svg.fonttype': 'none'})
    count_plot(SCALES[0], summary(familiarity)[4:], n, 'Familiarity with explainable AI',
               f'n = {n} | Mean rating: {mean(familiarity):.2f}/5', folder, '01_familiarity')
    for k in range(3):
        rating_plot(ratings, k, n, folder)
    count_plot(PREFERENCES, [preference[p] for p in PREFERENCES], n, 'Most helpful interface',
               f'n = {n} | More than one selection permitted', folder, '05_preference')
    with (folder/'rating_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['criterion', 'interface', 'n', 'mean', 'median', 'sample_sd', 'rating_1', 'rating_2', 'rating_3', 'rating_4', 'rating_5'])
        writer.writerow(['Familiarity', 'All respondents', *summary(familiarity)])
        for k, criterion in enumerate(CRITERIA):
            for method in METHODS:
                writer.writerow([criterion, method, *summary(ratings[method][k])])
    with (folder/'preference_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['option', 'respondents', 'denominator', 'percentage'])
        writer.writerows((p, preference[p], n, 100*preference[p]/n) for p in PREFERENCES)
    (folder/'open_questions_private.json').write_text(json.dumps(
        [dict(zip(('local_response_code', 'reason', 'suggested_change'), row)) for row in comments],
        ensure_ascii=False, indent=2), encoding='utf-8')
    (folder/'provenance.json').write_text(json.dumps({'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'interface_order': list(order), 'respondents': n, 'rating_coding': '1–5, descriptive only'}, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    parser.add_argument('--interface-order', nargs=3, required=True, choices=METHODS)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/questionnaire_evaluation'))
    args = parser.parse_args()
    run(args.workbook, args.interface_order, args.output_dir)


if __name__ == '__main__':
    main()
