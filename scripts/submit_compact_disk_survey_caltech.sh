#!/bin/bash
# Written by OpenAI Codex at Andrew Robertson's request.
# Run from an environment containing Python, numpy, h5py and matplotlib.
set -euo pipefail
SETUP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${1:?Pass a fresh absolute output directory}
[[ "$OUT" = /* ]]
test ! -e "$OUT"
PYTHON=$(command -v python)
"$PYTHON" -c 'import numpy, h5py, matplotlib'
ENERGY=${DISK_SURVEY_ENERGY:-/home/arobert2/GalacticusEmu/campaigns/equilibriumSizesEnergy/ratio_pilot_64_20261130_114322}
OLD=${DISK_SURVEY_OLD:-/home/arobert2/GalacticusEmu/campaigns/sobol_1024_20p_simpleSizes_moreHalos_bugfixRerun_20261109/preliminary_mixed_1020_20261118T211707Z/evaluations}
test -d "$ENERGY/practical/evaluations"
test -d "$ENERGY/tighter/evaluations"
test -d "$OLD"
mkdir -p "$OUT/code" "$OUT/logs"
cp "$SETUP/scripts/survey_compact_disks.py" "$SETUP/scripts/analyze_campaign_compact_tail.py" "$OUT/code/"
cat > "$OUT/run.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
PYTHON=$1
OUT=$2
ENERGY=$3
OLD=$4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$SLURM_ARRAY_TASK_ID" in
  0) INPUT="$ENERGY/practical/evaluations"; NAME=energy_practical; LABEL='Equilibrium E (practical)' ;;
  1) INPUT="$ENERGY/tighter/evaluations"; NAME=energy_tighter; LABEL='Equilibrium E (tighter)' ;;
  2) INPUT="$OLD"; NAME=historical_simple; LABEL='Simple sizes (historical mixed campaign)' ;;
esac
exec "$PYTHON" "$OUT/code/survey_compact_disks.py" extract \
    --evaluations "$INPUT" --output "$OUT/$NAME" --label "$LABEL" --include-failed
EOF
JOB=$(sbatch --parsable --partition=expansion --qos=normal --nodes=1 --ntasks=1 \
    --cpus-per-task=1 --mem=16G --time=24:00:00 --array=0-2 --job-name=disk-survey \
    --output="$OUT/logs/survey-%A_%a.out" --error="$OUT/logs/survey-%A_%a.err" \
    "$OUT/run.sh" "$PYTHON" "$OUT" "$ENERGY" "$OLD")
printf '%s\n' "${JOB%%;*}" > "$OUT/job_id.txt"
printf 'Survey array: %s\nCopy back: %s\n' "${JOB%%;*}" "$OUT"
