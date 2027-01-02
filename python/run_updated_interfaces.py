"""Generate private explainability outputs from an existing frozen model run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def stage(source, target):
    """Match the exact input files in the frozen test manifest, without changing them."""
    runs = [
        p.parent
        for p in source.rglob("test_predictions.csv")
        if (p.parent / "run_manifest.json").exists()
        and "full_csv" in json.loads((p.parent / "run_manifest.json").read_text())
    ]
    if len(runs) != 1:
        raise ValueError(
            f"Found {len(runs)} frozen runs. Use --source with a directory containing one frozen test run and its inputs."
        )
    run = runs[0]
    meta = json.loads((run / "run_manifest.json").read_text())

    def match(name, digest):
        if Path(name).name != name:
            raise ValueError("Unexpected manifest path")
        for f in source.rglob(name):
            if f.is_file() and sha256(f.read_bytes()).hexdigest() == digest:
                return f
        raise FileNotFoundError(f"Missing matching {name} under {source}")

    raw = target / "input"
    raw.mkdir()
    for name, digest in {
        **meta["inputs"],
        "trial_features.csv": meta["full_csv"],
    }.items():
        shutil.copyfile(match(name, digest), raw / name)
    final = target / "new/final_model_test"
    final.mkdir(parents=True)
    for name in ["test_predictions.csv", "run_manifest.json"]:
        shutil.copyfile(run / name, final / name)
    for cond, folder in [
        ("Auditory", "sensory_lasso_reduction"),
        ("Cognitive", "cognitive_elastic_net_reduction"),
    ]:
        src = match(
            "run_manifest.json", meta["sources"][cond]["run_manifest.json"]
        ).parent
        dst = target / "new" / folder
        dst.mkdir()
        for name in [
            "equations.json",
            "predictions.csv",
            "run_manifest.json",
            "coefficients.csv",
        ]:
            shutil.copyfile(src / name, dst / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--participant", choices=["P06", "P07"], default="P06")
    parser.add_argument("--level", type=int, choices=range(4), default=1)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    def execute(file, *options):
        subprocess.run(
            [sys.executable, "-X", "utf8", ROOT / file, *options], check=True, cwd=ROOT
        )

    with TemporaryDirectory() as tmp:
        stage(args.source.resolve(), Path(tmp))
        execute("python/updated_explanations.py", tmp)
    execute("python/build_updated_viewer.py")
    execute("prototype/updated/check.py")
    if not args.no_pdf:
        execute(
            "prototype/auditory/export_interface.py",
            "--updated",
            "--browser",
            "chromium",
            "--participant",
            args.participant,
            "--level",
            str(args.level),
        )
    print(ROOT / "outputs/explainability/Auditory_interface.html")


if __name__ == "__main__":
    main()
