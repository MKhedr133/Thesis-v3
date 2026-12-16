# FE-04 descriptive search and reach figures

The `--all-grabs` option in `python/09_extract_final_features.py` includes every valid product grab in the descriptive search and reach analysis. This includes repeats and products not on the shopping list. The search target is the product actually grabbed. The search window begins at the previous valid grab's start or at the end of a later completed list visit. For the first grab, the start of usable trial activity replaces the previous grab. Grabs with the same start time use the preceding distinct grab start. A usable reach requires logged focus on the grabbed product within that window and detectable hand movement. The original motion and path thresholds remain the defaults; the explicit configuration can change them. Missing focus leaves both measures missing.

The original extractor remains the default when the option is omitted. The FE-03 threshold sweep used first grabs of listed products and is unchanged. Its results describe that earlier definition, not sensitivity under the new one. FE-04 is for descriptive reporting and does not change frozen model inputs, the participant split or model evaluation.

## Regenerate the figures

Use the same official trial table, raw tracker directory, product catalogue and mental demand workbook used for the original full-cohort run. In PowerShell, set `$rawRoot`, `$catalogue` and `$mentalDemand` to those local paths, then run from the repository root.

```powershell
$trialTable = ".\inputs\performance_1.csv"
$featureDir = ".\outputs\fe04_all_grabs_01"
$figureDir = ".\outputs\fe04_descriptive_figures_01"

python .\python\09_extract_final_features.py `
  --performance $trialTable `
  --raw-root $rawRoot `
  --correct-lists $catalogue `
  --mental-demand $mentalDemand `
  --all-grabs `
  --output-dir $featureDir
if ($LASTEXITCODE -ne 0) { throw "The extraction did not finish." }

python .\python\11_plot_descriptive_features.py `
  (Join-Path $featureDir "trial_features.csv") $figureDir
if ($LASTEXITCODE -ne 0) { throw "The figure export did not finish." }
```

If the workbook is named `mental_demand.xlsx` and sits beside the product catalogue, the `--mental-demand` line can be omitted. Both output directories must be new. Keep `feature_extraction_manifest.json` beside `trial_features.csv` to let the plotter verify the extraction scope and CSV hash.

The figure directory contains ten individual vector PDFs, a combined PDF, captions with descriptive summary tables and a plot manifest. The tables report available and missing session counts separately. If an entire condition and difficulty group has no usable values, the plot marks `n = 0` and shows no median. Keep participant inputs and outputs local.

For a worked timeline, add `--worked-example PARTICIPANT SESSION TRACKER GRAB_NUMBER` to the extraction command and run `python python/plot_fe02_worked_example.py <worked_trace.json> <output.pdf>`. Use the 1-based row number in the valid-grab audit table for that trial, and choose a grab with a usable search and reach path.

## Extraction-setting comparisons (FE-05)

The development-only runner is now `python/10_compare_extraction_settings.py`. It uses the FE-04 all-grab search and reach scope and writes one session-level CSV for the 28 configurations, participant-level paired boxplots, caption tables and manifests. The historical FE-03 branch and outputs are unchanged. Replot a saved sweep without reading tracker data:

```powershell
python python/10_compare_extraction_settings.py --figures-from <sweep-directory> --holdout-split <original-MOD09-split.csv> --output-dir <new-figure-directory>
````

The replot checks split identity against the saved manifest, complete scenario cells, and the saved trial hash where available. Historical FE-02 figures are labelled separately. New threshold selection requires the FE-04 sweep, evidence of detector behaviour and an approved decision; no setting is automatically selected. No reserved tracker data or generated research outputs belong in the repository.

## Rationale for the comparison grid

The reference is the historical FE-02 configuration, carried forward into the FE-04 comparison. Its purpose is to measure the consequences of changing extraction settings relative to an existing procedure. It is not a validated or optimal configuration. The alternatives bracket the reference or introduce progressively stricter rules when the reference is zero. This is a retrospective rationale for the existing grid; it does not establish how the original values were chosen.

| Setting | Reference | Alternatives | Reason for the range and reference |
|---|---:|---|---|
| Minimum grab duration | 0.20 s | 0.10, 0.30 s | Bracket the historical duration by 0.10 s. The original MATLAB performance script, CountPerformanceAndErrors.m, uses 20 samples at an assumed 90 Hz (nominally 0.222 s). This is an experiment-specific precedent, not an equivalent elapsed-time rule. |
| Maximum grab merge gap | 0.10 s | 0.06, 0.20 s | Test whether shorter or longer interruptions in the same hand/product state should separate interactions. The reference is the existing rule; no verified study establishes a suitable numerical gap for these controller events. |
| Minimum shopping list focus duration | 0 s | 0.06, 0.10, 0.20 s | Zero reproduces the unfiltered episode rule. The 60 ms candidate is close to a published object-visit filter of more than 50 ms; 100 and 200 ms test progressively stricter filters. |
| Minimum target focus duration | 0 s | 0.06, 0.10, 0.20 s | Compare the first recorded target-focus episode with the same stricter rules, assessing later detected locating times and unavailable searches. The threshold does not measure recognition. |
| Absolute reach speed floor | 0.05 m/s | 0.03, 0.08 m/s | Test a lower and higher floor around the historical safeguard against small movements. A noise or tracking-resolution study would be needed to justify a physical minimum. |
| Relative reach speed threshold | 5% | 2.5%, 10% | Halve and double the reference fraction. Botzer and Karniel (2009) evaluated the 5% peak-velocity convention and showed that threshold crossing can bias onset estimates. |
| Minimum sustained movement | 0.10 s | 0.06, 0.20 s | Test shorter and longer qualifying blocks. The historical 100 ms rule provides a middle candidate for assessing the trade-off between rejecting transient movement and losing short reaches. The suitability of that balance still requires evidence. |
| Minimum straight-line displacement | 0.02 m | 0.01, 0.03 m | Vary the minimum denominator by 1 cm on either side of the historical value. Small endpoint separations can make the trajectory-length ratio unstable. The numerical cutoff is an implementation safeguard. |
| Previous grab boundary | Start | Release | Compare search intervals that allow overlap with product handling against a later boundary. Cucinella et al. (2026, p. 13, Figure 6) describe checking the next product while placing the previous one in the cart. |

The 28 configurations comprise the reference, 19 one-setting alternatives and eight joint changes (grab duration with merge gap, and absolute speed floor with peak-speed fraction). The joint comparisons address dependencies: a merged event can pass duration filtering, and the reach threshold takes the larger of the absolute floor and the relative speed threshold. This is not a full factorial design. If more than one setting changes, assess the proposed combined configuration on the same development participants before approving it.

Evidence: [Botzer and Karniel (2009), pp. 4–6](https://doi.org/10.3389/neuro.20.002.2009), evaluates movement onset using peak-velocity thresholds and manual annotations; it does not validate our speed floor or sustained-movement rule. [Andersson et al. (2017), pp. 616–618](https://doi.org/10.3758/s13428-016-0738-9), discusses eye-movement classifiers and their dependence on event definitions and stimuli. [Šašinková et al. (2023), p. 5](https://doi.org/10.1038/s41598-023-46103-1), uses an object-visit minimum of more than 50 ms and merges brief interruptions shorter than 32 ms in a different VR experiment; those rules are not equivalent to our focus filter or grab merging. [Ferrari et al. (2021), p. 5 and Figure 2](https://doi.org/10.3389/fnbot.2021.610673), supports the path-length ratio, not the 2 cm denominator threshold. [Cucinella et al. (2026), p. 13](https://doi.org/10.2196/84893), supports considering overlapping activities, not a universal search-start boundary.

Use development-only paired signed and absolute measurement changes, event counts, measurement availability and independent behavioural checks to evaluate settings. Where possible, inspect disagreements against time-aligned video or manual annotations, acknowledging the limits of video without gaze information. Stability does not establish event-detection accuracy. Do not select settings by association with assigned difficulty or prediction accuracy, and do not read reserved trackers for threshold selection. No threshold is approved by this note.

Plot display: the shaded reference column is labelled inside each panel. Rows with all displayed changes of magnitude at most 1e-9 show a zero tick without a scientific-notation offset. Other rows retain the shared data-driven vertical limits and all observations. The numerical values and summaries are not rounded or changed.

## Measurement distributions and development export (FE-06)

Use the final extractor with `--all-grabs --settings <approved-settings.json>` after the development-only comparison and approval of the settings. The JSON must contain the same nine fields as a scenario in the sensitivity manifest. Omitting `--settings` retains the historical settings; it does not select new thresholds. The extraction manifest records the configuration used.

Run the plotter on the matching full-cohort CSV and manifest:

```powershell
python python/11_plot_descriptive_features.py <trial_features.csv> <new-figure-directory> --holdout-split <original-MOD09-split.csv> --split-manifest <saved-sensitivity-manifest.json>
```

This exports ten individual three-condition boxplot PDFs, a ten-page combined PDF and captions with descriptive statistics. The plots contain all 32 participants. With both split arguments, `trial_features_train.csv` contains 312 sessions from the original 26 development participants. The split hash, participant identities, trial keys and extraction provenance are checked before export. Missing measurements are retained. The training export is not a replacement for frozen model inputs without an approved modelling analysis. The six reserved participants must not influence extraction-setting or model selection. Keep the data and generated files local.


## Finalisation after the approved FE-04 comparison

Use `--finalize-from <saved-fe04-sweep-directory>` with the original performance table, tracker root, product catalogue and MOD-09 split. The runner checks the saved scenario grid, input hashes, extraction code and complete development cells. It recomputes the reference and the approved combined configuration (list and product focus durations both 0.06 s) for the 312 development sessions. It reuses the other 28 saved scenarios and writes the combined candidate as scenario 29. Reference measurements and event counts must agree with the saved run; grab pace and list measures must agree with the list-only candidate. The technical gate requires all development trackers to load, consistent event counts and no additional unavailable session measurements. Failure stops finalisation for review rather than choosing a different threshold.

The finalised sensitivity directory contains `trial_sensitivity.csv` (9,048 rows), its manifest, nine threshold PDFs, a combined PDF, caption tables and, when the check passes, `selected_settings.json`. The latter records the approved nine settings for `09_extract_final_features.py --all-grabs --settings`. No new threshold is selected from reserved outcomes. Passing the gate supports technical consistency, not independent event-detection accuracy.

After extracting the 384 sessions, pass the finalised sensitivity manifest and the unchanged split to the descriptive plotter. It checks the extraction settings, input and extractor hashes, then compares the development behavioural measurements against the combined sensitivity scenario before exporting the 312-session training CSV. Retain the full-cohort trial CSV and event-level audits locally for reproduction and later worked examples. The new outputs do not replace the frozen model inputs.
