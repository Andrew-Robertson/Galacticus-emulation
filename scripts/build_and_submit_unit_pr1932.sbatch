#!/bin/bash
#SBATCH --job-name=UNIT-pr1932-build
#SBATCH --partition=expansion
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --mail-type=END,FAIL
set -euo pipefail
: "${UNIT_TEST_ROOT:?}" "${CAMPAIGN:?}" "${REPO:?}"
REVISION=bab776e7f5043858f3000e11725922b5a509d97d
export GALACTICUS_EXEC_PATH="$UNIT_TEST_ROOT/source"
export GALACTICUS_DATA_PATH="$CAMPAIGN/../code_update_pilot_64_20261028/datasets-3db63ead2877"
export PYTHONPATH="$GALACTICUS_EXEC_PATH/python${PYTHONPATH:+:$PYTHONPATH}"
cd "$GALACTICUS_EXEC_PATH"
test "$(git rev-parse HEAD)" = "$REVISION"
test -z "$(git status --porcelain --untracked-files=no)"
git submodule update --init --recursive
make -j "$SLURM_CPUS_PER_TASK" Galacticus.exe
sha256sum Galacticus.exe > "$UNIT_TEST_ROOT/executable.sha256"
git rev-parse HEAD > "$UNIT_TEST_ROOT/source_revision.txt"
git status --short --untracked-files=no > "$UNIT_TEST_ROOT/source_status.txt"
test ! -s "$UNIT_TEST_ROOT/source_status.txt"
MCMC="$CAMPAIGN/preliminary_mixed_1020_20261118T211707Z/gp_mcmc_preliminary/MCMCs_production_from_exploratory_MAP/standard_observables_plus_emission_line_lfs/all_standard_observables_plus_halpha_sobral_1dustdraw_pca99_sobralLogErr"
OUTPUT="$MCMC/bestFitModels_UNIT_pr1932_originalAccretion_d001_050_$(basename "$UNIT_TEST_ROOT")"
SHA=$(cut -d ' ' -f 1 "$UNIT_TEST_ROOT/executable.sha256")
python "$REPO/scripts/submit_updated_unit_map.py"     --campaign-root "$CAMPAIGN"     --trees-dir /resnick/groups/carnegie_poc/dmtheory/mergerTrees/UNIT     --output-dir "$OUTPUT" --batches 5 --original-accretion     --executable "$GALACTICUS_EXEC_PATH/Galacticus.exe"     --executable-sha256 "$SHA" --submit
printf '%s\n' "$OUTPUT" > "$UNIT_TEST_ROOT/unit_output_directory.txt"
