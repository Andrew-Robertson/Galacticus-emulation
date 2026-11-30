#!/bin/bash
# Written by OpenAI Codex at Andrew Robertson's request.
set -euo pipefail
SETUP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STORAGE=/resnick/groups/carnegie_poc/arobert2/galacticusEmulationCampaigns/equilibriumSizesEnergy
PREVIOUS=${ENERGY_RATIO_PREVIOUS:-$STORAGE/coefficient_sweep_fsps_20261125_113252}
: "${ENERGY_RATIO_OUTPUT:?Set a fresh campaign output directory}"
OUT=$ENERGY_RATIO_OUTPUT
CONCURRENCY=${ENERGY_RATIO_CONCURRENCY:-8}
[[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]]
[[ "$OUT" = /* ]]
test ! -e "$OUT"
test ! -L "$OUT"
PYTHON=$(command -v python)
"$PYTHON" -c 'import numpy, scipy, h5py, matplotlib, lxml.etree'
CONTROL="${OUT}_submission"
mkdir -p "$(dirname "$CONTROL")"
mkdir "$CONTROL"
# Inspect the known-working runtime before submitting any jobs. No rebuild.
"$PYTHON" "$SETUP/scripts/energy_ratio_pilot.py" reuse-environment \
    --previous "$PREVIOUS" --output "$CONTROL/environment.sh"
source "$CONTROL/environment.sh"
cp "$PREVIOUS/manifest.json" "$CONTROL/previous_manifest.json"
cat > "$CONTROL/prepare.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
exec "$1" "$2/scripts/energy_ratio_pilot.py" prepare --root "$3" \
    --source "$GALACTICUS_EXEC_PATH" --executable "$ENERGY_RATIO_EXECUTABLE"
EOF
cat > "$CONTROL/run.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
exec "$1" "$2/pilot.py" run "$2" --task "$SLURM_ARRAY_TASK_ID"
EOF
cat > "$CONTROL/analyze.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
exec "$1" "$2/analyze_energy_precision_pilot.py" "$2" --output "${2}_reduced"
EOF
COMMON=(--parsable --partition=expansion --qos=normal --nodes=1 --ntasks=1 --export=ALL --chdir="$SETUP" --kill-on-invalid-dep=yes)
PREP=$(sbatch "${COMMON[@]}" --job-name=energy22-prepare --cpus-per-task=8 --mem=64G --time=04:00:00 \
    --output="$CONTROL/prepare-%j.out" --error="$CONTROL/prepare-%j.err" \
    "$CONTROL/prepare.sh" "$PYTHON" "$SETUP" "$OUT")
PREP=${PREP%%;*}
printf '%s\n' "$PREP" > "$CONTROL/prepare_job_id.txt"
RUN=$(sbatch "${COMMON[@]}" --job-name=energy22-pilot --cpus-per-task=8 --mem=64G --time=72:00:00 \
    --array="0-79%$CONCURRENCY" --dependency="afterok:$PREP" \
    --output="$CONTROL/run-%A_%a.out" --error="$CONTROL/run-%A_%a.err" \
    "$CONTROL/run.sh" "$PYTHON" "$OUT")
RUN=${RUN%%;*}
printf '%s\n' "$RUN" > "$CONTROL/run_job_id.txt"
ANALYSIS=$(sbatch "${COMMON[@]}" --job-name=energy22-analysis --cpus-per-task=1 --mem=32G --time=12:00:00 \
    --dependency="afterok:$PREP,afterany:$RUN" --output="$CONTROL/analysis-%j.out" --error="$CONTROL/analysis-%j.err" \
    "$CONTROL/analyze.sh" "$PYTHON" "$OUT")
printf '%s\n' "${ANALYSIS%%;*}" > "$CONTROL/analysis_job_id.txt"
printf 'Preparation: %s\nArray (64+16): %s\nAnalysis: %s\nLogs/job IDs: %s\nCopy back: %s_reduced\n' \
    "$PREP" "$RUN" "${ANALYSIS%%;*}" "$CONTROL" "$OUT"
