# Compact disks in the energy pilot and historical calibration campaign

This survey reads existing full catalogues without evolving any new models. It
compares the practical energy pilot, its tighter repeats, and the historical
mixed-executable simple-size campaign as three separate groups. Their priors,
physics, tree samples and executables differ: this is a prevalence comparison,
not an isolated measurement of the effect of the bar prescription.

Run `scripts/submit_compact_disk_survey_caltech.sh /absolute/fresh/output` from a
Python environment with numpy, h5py and matplotlib. It submits three independent
one-CPU, 16-GB jobs (24-hour limits) and freezes the extraction scripts in the
output directory. The historical group scans ~1020 catalogues; its job will
probably take longest. No full catalogue is copied or altered. Paths can be
overridden through DISK_SURVEY_ENERGY and DISK_SURVEY_OLD in the submission script.

## Measurements

Every saved snapshot is processed separately, including snapshots beyond z=2.
Radii are physical disk **scale radii**, converted using dataset units, not
projected or half-mass radii. Masses are converted to solar masses. We report:

* Fractions below 0.001, 0.01, 0.1, 1, 10, 100 and 1000 pc, raw counts and
  abundance weighted (`mergerTreeWeight * nodeSubsamplingWeight`). These are
  descriptive thresholds, not proposed size floors. The observed failing states
  had disk scale radii of approximately 0.00002–0.004 pc.
* Radius CDFs and weighted size quantiles in decade-wide disk mass bins
  (10^6–10^13 solar masses). Stored quantiles are 1, 16, 50, 84 and 99 percent.
  Relation quantiles require at least 20 galaxies; CDF counts and effective
  counts are saved even for smaller samples.
* Two base selections: baryonic disk mass >=10^6 solar masses (includes gas-rich
  disks like those in the failure logs), and stellar disk mass >=10^7 solar
  masses. Each is also reported with disk/total mass >=0.05, defined using the
  corresponding baryonic or stellar masses. No cut on total stellar mass or
  velocity is applied. D/T=0.05 means a substantial component, not disk dominance.
* The 20 smallest positive-radius baryonic disks per model and snapshot, with
  component masses, D/T, velocity if available, and node/tree identifiers.

Negative stellar masses, nonfinite masses, nonpositive total disk baryonic
mass, or negative spheroid baryonic mass are excluded and counted. Tiny negative
gas reservoirs are retained if the component totals remain physical, and are
counted separately. Zero/nonfinite/negative radii in otherwise eligible systems
are reported explicitly rather than counted as ordinary small disks. CDF
fractions condition on valid positive radii. Zero-abundance galaxies contribute
to raw counts but not weighted fractions. CDFs are strict `<` comparisons and
include values outside the stored plotting range in their normalization.

## Completion and sampling

A RUNNING marker or nonterminal runner status prevents reading a catalogue.
HDF5 file locking remains enabled. Completed populations require
`statusCompletion == 0`. With `--include-failed`, a terminal `failed` runner
status also permits reading partial outputs; these receive `partial_failed`
status, are labelled in the tables, and are **excluded from comparison bands**.
Failed catalogues without an explicit terminal status are skipped. Check
`status.csv` for missing files, unreadable snapshots and skipped jobs. A missing
runner status is allowed for historical completed catalogues, whose HDF5
completion flag is checked.

A survey submitted now will skip pilot models still running. Rerun into a fresh
output directory after the campaign finishes for a complete census. Partial
catalogues are censored subsets of trees and cannot provide an unbiased
population fraction. Even all successful snapshots cannot rule out short-lived
compact disks between output times, nor disks lost when evolution fails. The
failure-state diagnostics remain complementary evidence.

## Portable outputs and figures

Copy the survey output directory back. It contains `status.csv`, `summary.csv`,
`smallest_disks.csv`, per-model compressed distributions, snapshot inventories,
source catalogue paths and version metadata. No full catalogues are included.

Make comparison figures locally or on a compute node:

```bash
python /path/to/survey/code/survey_compact_disks.py plot \
  /path/to/survey/energy_practical /path/to/survey/historical_simple \
  --output /path/to/survey/figures
```

Defaults are z=0,1,2, taking each model's nearest output within 0.05 in redshift.
Missing redshifts are omitted, with contributing model counts in legends. The
stored inventory records actual redshifts. Add the `energy_tighter` directory
as a third input if desired; those are repeats, not extra independent parameter
points. For a precision comparison restrict practical models to the same
physical parameter points before interpreting differences between envelopes.

Figures show absolute radius CDFs (counts and abundance weighted), median
mass–size relations, and CDFs split by baryonic disk mass. All model summaries
receive equal weight when forming the median and central 68/95% bands. Faint
lines show up to 50 models in directory order. Missing mass bins are not zeros;
a band is shown only where at least half the contributing models have data.
Zeros remain in statistics even though they cannot appear on a log axis.

Written by OpenAI Codex following Andrew Robertson's requested comparison.
