# Submit the 22-parameter energy pilot on Caltech

The [frozen design](../configs/energy_ratio_pilot_64/README.md) has 64 physical
parameter points and 16 matched tighter repeats. All use 500 EPS trees per
decade. The two new coordinates vary the spheroid self-binding and disk–spheroid
interaction coefficients relative to the fixed disk coefficient.

Use the same environment as the successful November 25 coefficient sweep.
The submission script reuses that run's frozen Galacticus executable and
working private FSPS installation, with checksum checks. There is no build job.
The Galacticus source checkout must still be at the pinned revision, because
runtime auxiliary scripts are read from it. If the check fails, inspect the
checkout before submitting; do not discard local changes.

On a login node, submit using a fresh exported launcher. The subshell keeps a
failed command from closing your interactive terminal:

```bash
(
  set -euo pipefail
  source /resnick/groups/carnegie_poc/arobert2/miniconda3/etc/profile.d/conda.sh
  conda activate galacticus-workspace

  REPO=/home/arobert2/GalacticusEmu/Galacticus-emulation
  STORAGE=/resnick/groups/carnegie_poc/arobert2/galacticusEmulationCampaigns
  git -C "$REPO" fetch origin codex/energy-pilot-precision
  REV=$(git -C "$REPO" rev-parse origin/codex/energy-pilot-precision)
  STAMP=$(date +%Y%m%d_%H%M%S)
  LAUNCHER="$STORAGE/launchers/energy_ratio_pilot_$STAMP"
  mkdir -p "$LAUNCHER"
  git -C "$REPO" archive "$REV" scripts inputs configs/energy_ratio_pilot_64 |
    tar -x -C "$LAUNCHER"
  printf '%s\n' "$REV" > "$LAUNCHER/launcher_revision.txt"

  export ENERGY_RATIO_OUTPUT="$STORAGE/equilibriumSizesEnergy/ratio_pilot_64_$STAMP"
  export ENERGY_RATIO_CONCURRENCY=8
  bash "$LAUNCHER/scripts/submit_energy_ratio_pilot_caltech.sh"
)
```

This exports files from Git without altering the working checkout or campaign
symlinks. The preparation job validates all 80 inputs; only then can the array
run. The array requests 8 CPUs, 64 GB and 72 hours per task, with at most eight
tasks running concurrently. Tasks 0–63 are practical runs; 64–79 are the tighter
subset in the order recorded in the definition. The analysis job runs after
the array finishes, including if some tasks fail, so its reduced output can
also be used to diagnose failures.

Defaults reuse:

```text
/resnick/groups/carnegie_poc/arobert2/galacticusEmulationCampaigns/equilibriumSizesEnergy/coefficient_sweep_fsps_20261125_113252
```

Override `ENERGY_RATIO_PREVIOUS` only if the successful sweep was moved,
preserving its manifest, frozen executable, tools and mask paths. Each new run
gets an isolated dynamic cache with a copy of the staged survey mask.

Submission prints the three job IDs and the `_submission` directory. Check:

```bash
sacct -X -j PREPARATION_ID,ARRAY_ID,ANALYSIS_ID \
  --format=JobID%24,JobName%24,State,ExitCode,Elapsed --parsable2
```

Once analysis finishes, copy the entire printed `ratio_pilot_64_*_reduced`
directory back to the Mac. The full catalogs remain on Caltech. The reduction
includes all 80 statuses, calibration analyses, compact-tail summaries and the
matched precision comparisons. A nonzero analysis exit warrants inspecting
`analysis/summary.json`; partial successful results are still copied.

To change concurrency after submission:

```bash
scontrol update JobId=ARRAY_ID ArrayTaskThrottle=8
```

Do not rerun preparation over existing output. Retries should retain the
stored evaluation seeds and parameter vectors. The runner refuses to overwrite
an existing catalog or successful result.
