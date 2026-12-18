param(
    [string]$RawRoot = 'D:\TU\MScRobotics\Thesis_files\data\raw\data_full',
    [string]$Performance = 'inputs\performance_1.csv',
    [string]$CorrectLists = 'inputs\CorrectLists.txt',
    [string]$HoldoutSplit = 'inputs\participant_holdout_split\participant_holdout_split.csv',
    [string]$BridgeComparison = 'outputs\fe08_reach_method_comparison',
    [string]$OutputRoot = 'outputs\fe09_approved_bridging'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    if (Test-Path -LiteralPath $OutputRoot) {
        throw 'Choose a new OutputRoot; existing results will not be overwritten.'
    }
    foreach ($path in @($RawRoot, $Performance, $CorrectLists, $HoldoutSplit, $BridgeComparison)) {
        if (-not (Test-Path -LiteralPath $path)) { throw "Missing input: $path" }
    }
    $thresholds = Join-Path $OutputRoot 'thresholds'
    $measurements = Join-Path $OutputRoot 'measurements'
    $difficulty = Join-Path $OutputRoot 'difficulty_plots'
    $worked = Join-Path $OutputRoot 'worked_example'
    $settings = Join-Path $thresholds 'selected_settings.json'
    $manifest = Join-Path $thresholds 'sensitivity_manifest.json'
    python -m unittest discover -s tests -p 'test_fe0*.py' -q
    if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed.' }
    # The 26-participant threshold rerun must reproduce the approved FE-08 bridge values.
    python python/10_compare_extraction_settings.py --performance $Performance --raw-root $RawRoot `
        --correct-lists $CorrectLists --holdout-split $HoldoutSplit --bridge-comparison $BridgeComparison `
        --output-dir $thresholds
    if ($LASTEXITCODE -ne 0) { throw 'Development-only threshold run failed; stop before reserved tracker access.' }
    $selection = Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json
    if ($selection.reach_method -ne 'bridge_zero_20ms' -or
        $selection.threshold_selected -ne $true -or
        $selection.final_configuration_check.passed -ne $true) {
        throw 'Approved extraction configuration did not pass the development check.'
    }
    # The 32-participant extraction is descriptive only. No settings are tuned here.
    python python/09_extract_final_features.py --performance $Performance --raw-root $RawRoot `
        --correct-lists $CorrectLists --all-grabs --settings $settings --reach-method bridge_zero_20ms `
        --output-dir $measurements
    if ($LASTEXITCODE -ne 0) { throw 'Full-cohort extraction failed.' }
    python python/11_plot_descriptive_features.py (Join-Path $measurements 'trial_features.csv') $difficulty `
        --holdout-split $HoldoutSplit --split-manifest $manifest
    if ($LASTEXITCODE -ne 0) { throw 'Development CSV and difficulty plotting failed.' }
    python python/12_plot_worked_examples.py --measurements $measurements --sensitivity-dir $thresholds `
        --holdout-split $HoldoutSplit --raw-root $RawRoot --correct-lists $CorrectLists --output-dir $worked `
        --participant P01 --condition Visual --level 2 --display-seconds 90
    if ($LASTEXITCODE -ne 0) { throw 'Worked example failed; inspect the saved outputs.' }
    Write-Host "FE-09 completed: $OutputRoot"
}
finally {
    Pop-Location
}
