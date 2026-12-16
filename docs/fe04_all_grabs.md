# FE-04 descriptive search and reach figures

The `--all-grabs` option in `python/09_extract_final_features.py` includes every valid product grab in the descriptive search and reach analysis. This includes repeats and products not on the shopping list. The search target is the product actually grabbed. The search window begins at the previous valid grab's start or at the end of a later completed list visit. For the first grab, the start of usable trial activity replaces the previous grab. Grabs with the same start time use the preceding distinct grab start. A usable reach requires logged focus on the grabbed product within that window and detectable hand movement. The original motion and path thresholds still apply. Missing focus leaves both measures missing.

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

The figure directory contains three individual vector PDFs, a combined PDF, captions, grouped summaries and a plot manifest. Group summaries report available and missing trial counts separately. If an entire condition and difficulty group has no usable values, the plot marks `n = 0` and shows no median. Keep participant inputs and outputs local.

For a worked timeline, add `--worked-example PARTICIPANT SESSION TRACKER GRAB_NUMBER` to the extraction command and run `python python/plot_fe02_worked_example.py <worked_trace.json> <output.pdf>`. Use the 1-based row number in the valid-grab audit table for that trial, and choose a grab with a usable search and reach path.

## Development-only comparisons

Use `python/10_compare_extraction_settings.py` for the all-grab comparison. The original FE-03 runner and tests remain at commit `1a1a1fbf6adde8ca5d421c91b83d250b8b2e1974` under `python/10_compare_fe02_thresholds.py` and `tests/test_fe03_threshold_sensitivity.py`. Keep that version for historical runs.

Place the original MOD-09 manifest beside the split CSV. Use the archived FE-03 manifest to verify the split and input hashes. Keep the saved FE-04 trial table beside its extraction manifest. Set the paths below to existing local files and choose a new output directory.

```powershell
python .\python\10_compare_extraction_settings.py `
  --performance $trialTable --raw-root $rawRoot --correct-lists $catalogue `
  --holdout-split $split --fe03-manifest $historicalManifest `
  --fe04-trials $allGrabTrials --output-dir $newSweep
if ($LASTEXITCODE -ne 0) { throw "Comparison failed." }
```

The runner checks all eight measurements against the saved development sessions, including missing values. If a tracker cannot be read or the baseline differs, investigate the source files before repeating the run. The optional `--reach-reference` input requires independent labels on the tracker clock.

To redraw all nine figures without opening trackers, use `--figures-from $newSweep --output-dir $newFigures`. For an archived FE-03 sweep, add `--holdout-split $split --fe04-trials $allGrabTrials`. This route verifies the three measurements that do not depend on search eligibility and limits the plots to grab duration, merge gap and list focus. The remaining comparisons require the all-grab sweep.
