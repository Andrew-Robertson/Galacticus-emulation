# Equilibrium-energy pilot: 22 parameters, 64 models + 16 tighter repeats

This design explores the joint prior for an EPS calibration campaign with
equilibrium sizes and energy-based bar-instability spheroid sizes. It adds two
relative binding-energy coefficients to the 20 physical parameters used by the
previous energy pilot (whose disk-retention prior already replaces the old
spheroid-retention prior).

## Paper notation and priors

We write the positive binding-energy proxy as

$$
\mathcal B = G c_{\rm d}\left[
\frac{M_{\rm d}^2}{R_{\rm d}} +
f_{E,\rm sph}^{\rm bar}\frac{M_{\rm s}^2}{R_{\rm s}} +
f_{E,\rm int}^{\rm bar}\frac{M_{\rm d}M_{\rm s}}{R_{\rm d}+R_{\rm s}}
\right].
$$

The masses include stars and gas; the radii are baryonic half-mass radii.

| Paper parameter | Description | Sampled coordinate | Prior | Galacticus XML |
|---|---|---|---|---|
| $f_{E,\rm sph}^{\rm bar}=c_{\rm s}/c_{\rm d}$ | Relative spheroid self-binding coefficient in bar instabilities | `barSpheroidBindingEnergyRatio` | Log-uniform, 0.5–2 | `formFactorSpheroid = 0.5 × ratio` |
| $f_{E,\rm int}^{\rm bar}=f_{\rm int}/c_{\rm d}$ | Relative disk–spheroid interaction coefficient in bar instabilities | `barInteractionBindingEnergyRatio` | Log-uniform, 1–4 | `formFactorInteraction = 0.5 × ratio` |

These are dimensionless coefficients, not fractions. The disk coefficient
`formFactorDisk` is fixed at 0.5. The earlier coefficient experiment used the
names alpha and beta for these ratios. Its grid covered 0.5–2 and 2–4;
the pilot extends the interaction ratio down to 1.

The merger orbital-energy parameter retains its previous independent prior.
The disk angular-momentum retention parameter retains the reflected historical
prior. Spheroid angular-momentum retention is fixed at 1. The historical paper
and campaign definitions are unchanged.

## Frozen design

`samples.csv` contains 64 scrambled Sobol points in 22 dimensions, their prior
quantiles, physical coordinates and evaluation seeds. `family_definition.json`
records all priors, XML mappings, hashes, generator versions and the tighter
subset. This is a new design, not the first 64 points of the earlier 21-parameter
campaign. No final 1024-model campaign has been generated.

Generated from the previous family's first 20 parameter specifications using:

```bash
python scripts/energy_ratio_pilot.py freeze \
  --output configs/energy_ratio_pilot_64 \
  --sobol-seed 42 --seed-master 20261130
```

Preparation reads this committed table rather than regenerating it with the
HPC's NumPy/SciPy versions. Sixteen points are selected by greedy maximin
distance in prior-quantile coordinates, starting at point 0, before any runs.
Their physical parameters and seeds are identical at both accuracy levels.

## Random seeds and EPS trees

The master seed is 20261130. NumPy `SeedSequence.spawn(64)` supplies one PCG64
generator per evaluation. Each draws a positive 31-bit base seed; candidates
within 100,000 of a previously assigned seed are rejected. The table and
definition preserve the assignments and rejection counts. Retrying an
evaluation must preserve its seed.

The pinned Galacticus source copies the global GSL generator into each tree.
`mergerTreeSeeds=incremental` offsets its seed by the tree index; the Cole2000
builder copies that generator and uses index offsets for its branching draws.
The GSL offset operation retains the original base seed. Thus the evaluation
seed changes the EPS branching sequence. The spacing prevents overlap of the
index-offset seed ranges for the 1,738-tree sampling used in the preceding
experiment. Thread and MPI offsets are explicitly disabled.

Preparation checks this source path and records file hashes and the relevant
expressions in `provenance/seed_source_audit.json`. Both input and processed XML
are checked for the assigned seed, generator, tree builder and seeding method.
Independent seeds sample tree-realisation variation across the prior; they do
not establish an emulator noise model. No additional seed-replicate runs are
included here.

## Physics, accuracy and outputs

Both levels use 500 EPS trees per decade, the current Blitz parameters,
`angularMomentumSpecificGrowthFromAccretionRate=false`, and the hybrid
transition at baryonic B/T = 0.003–0.010.

| Setting | Practical (64 runs) | Tighter (16 matched runs) |
|---|---:|---:|
| Finite-difference relative step | $10^{-3.5}$ | $10^{-4}$ |
| Equilibrium `solutionTolerance` | $10^{-7}$ | $10^{-8}$ |
| Contraction `toleranceRelative` | $10^{-10}$ | $10^{-10}$ |
| ODE absolute/relative tolerances | $10^{-4}$ | $10^{-4}$ |
| `countIterationsMaximum` | 1000 | 1000 |

The same frozen executable is used for all 80 runs. It is copied from the
successful coefficient sweep at Galacticus revision
`f6648df263bf65b582f44c29683b72ab3ad27db6`. Preparation verifies the source revision,
binary checksum, private FSPS installation and survey mask, then dry-runs all
80 XML files before releasing the array. No Galacticus rebuild is required.

Full catalogs and existing calibration analyses are retained on the HPC.
The reduced copy contains calibration analyses, parameters and provenance,
compact-tail PDFs/CDFs, spheroid mass–size medians and widths at z = 0, 1, 2,
and population/matched-galaxy differences for the 16 precision pairs. We will
use these to assess prior coverage and numerical reliability before committing
to a larger training campaign. H-alpha is not part of this pilot's assessment.

See [Caltech submission instructions](../../docs/energy_ratio_pilot_caltech.md).

Code and this documentation were written by OpenAI Codex following scientific
and campaign-design decisions discussed with Andrew Robertson.
