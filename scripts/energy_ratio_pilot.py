#!/usr/bin/env python3
"""Frozen 22-parameter, 64+16 EPS pilot with independent evaluation seeds.

Written by OpenAI Codex at Andrew Robertson's request.
"""
import argparse
import copy
import json
from pathlib import Path
import re
import shlex

import numpy as np
import scipy
from scipy.stats import qmc

import prepare_energy_precision_pilot as p
import energy_coefficient_sweep as sweep

SPH = 'barSpheroidBindingEnergyRatio'
INT = 'barInteractionBindingEnergyRatio'
DESIGN = p.REPO/'configs/energy_ratio_pilot_64'
SEED_GAP = 100000


def evaluation_seeds(master, n):
    """Spawn one generator per evaluation, rejecting nearby base seeds.

    Galacticus offsets the base seed by the tree index; avoid overlapping
    ranges between evaluations, rather than merely requiring distinct seeds.
    """
    seeds, attempts = [], []
    for sequence in np.random.SeedSequence(master).spawn(n):
        rng = np.random.Generator(np.random.PCG64(sequence))
        for attempt in range(10000):
            candidate = int(rng.integers(SEED_GAP, 2**31-SEED_GAP))
            if all(abs(candidate-other) >= SEED_GAP for other in seeds):
                seeds.append(candidate)
                attempts.append(attempt+1)
                break
        else:
            raise RuntimeError('Could not assign separated seed ranges')
    return seeds, attempts


def freeze(destination, sobol_seed=42, seed_master=20261130):
    # Import only for generation: the HPC uses the committed numeric table.
    from generate_equilibrium_energy_campaign import inverse
    if destination.exists():
        raise FileExistsError(destination)
    previous, _ = p.design()
    specs = copy.deepcopy(previous['free_parameters'])
    specs = [s for s in specs if s['short_name'] != 'barSpheroidFormFactor']
    for name, symbol, label, tag, low, high in (
        (SPH, r'f_{E,\mathrm{sph}}^{\mathrm{bar}', 'Relative spheroid self-binding coefficient in bar instabilities', 'formFactorSpheroid', .5, 2.),
        (INT, r'f_{E,\mathrm{int}}^{\mathrm{bar}', 'Relative disk–spheroid interaction coefficient in bar instabilities', 'formFactorInteraction', 1., 4.),
    ):
        specs.append(dict(short_name=name, paper_symbol=symbol, description=label,
                          path=p.ENERGY+'/'+tag, xml_multiplier=.5,
                          prior=dict(class_='LogUniformPrior', parameters=dict(lower=low, upper=high))))
        specs[-1]['prior']['class'] = specs[-1]['prior'].pop('class_')
    assert len(specs) == 22
    u = qmc.Sobol(d=22, scramble=True, seed=sobol_seed).random_base2(6)
    values = np.column_stack([inverse(s['prior'], u[:, i]) for i, s in enumerate(specs)])
    seeds, attempts = evaluation_seeds(seed_master, 64)
    rows = []
    for i in range(64):
        row = dict(evaluation_id=f'energy22-eval-{i:04d}', design_index=i, random_seed=seeds[i])
        row.update({s['short_name']+'_quantile': format(u[i, j], '.17g') for j, s in enumerate(specs)})
        row.update({s['short_name']: format(values[i, j], '.17g') for j, s in enumerate(specs)})
        rows.append(row)
    # A fixed, space-filling subset; selected before looking at any outcomes.
    selected = [0]
    while len(selected) < 16:
        distance = ((u[:, None]-u[selected][None])**2).sum(axis=2).min(axis=1)
        distance[selected] = -1
        selected.append(int(np.argmax(distance)))
    destination.mkdir(parents=True)
    p.write_rows(destination/'samples.csv', rows)
    samples = destination/'samples.csv'
    samples.write_bytes(samples.read_bytes().replace(b'\r\n', b'\n'))
    p.dump(destination/'family_definition.json', dict(
        schema_version=1, experiment='bar_energy_ratio_pilot', ndim=22, n_eval=64,
        sobol_seed=sobol_seed, design_sha256=p.sha(destination/'samples.csv'),
        generation_versions=dict(numpy=np.__version__, scipy=scipy.__version__),
        inherited_definition_sha256=p.sha(p.FAMILY/'family_definition.json'),
        free_parameters=specs, tighter_indices=selected,
        tighter_selection='Greedy maximin Euclidean distance in 22-dimensional prior quantiles, starting at index 0',
        seed_policy=dict(master_seed=seed_master, method='SeedSequence.spawn(64), PCG64 per evaluation; separated integer base seeds',
                         minimum_separation=SEED_GAP, rejection_attempts=attempts,
                         tree_seeds='incremental', thread_offset=False, mpi_offset=False,
                         matched_repeats='Preserve evaluation seed at both accuracy levels'),
        fixed=dict(formFactorDisk=.5, fractionAngularMomentumRetainedSpheroid=1.,
                   transition=[.003, .010], angularMomentumSpecificGrowthFromAccretionRate=False,
                   pressureCharacteristic=35000., pressureExponent=.92, trees_per_decade=500,
                   countIterationsMaximum=1000, contraction_tolerance=1e-10, ode_tolerance=1e-4),
        settings=p.SETTINGS, galacticus_revision=sweep.REVISION,
        notes=['New joint Sobol design; not matched to the earlier 21-parameter pilot.',
               'Merger orbital-energy prior stays independent of the bar-energy ratios.',
               'The interaction-ratio prior extends the tested grid from [2,4] to [1,4].',
               'No production 1024-model design or extra seed replicates are generated.']))


def design(directory):
    definition = json.loads((directory/'family_definition.json').read_text())
    if p.sha(directory/'samples.csv') != definition['design_sha256']:
        raise ValueError('Frozen pilot design checksum mismatch')
    rows = p.read_rows(directory/'samples.csv')
    specs = definition['free_parameters']
    if len(rows) != 64 or len(specs) != 22 or [int(r['design_index']) for r in rows] != list(range(64)):
        raise ValueError('Expected the frozen 64-point, 22-parameter design')
    seeds = [int(r['random_seed']) for r in rows]
    if min(np.diff(sorted(seeds))) < SEED_GAP:
        raise ValueError('Overlapping evaluation seed ranges')
    ids = definition['tighter_indices']
    if len(ids) != 16 or len(set(ids)) != 16 or any(i not in range(64) for i in ids):
        raise ValueError('Invalid tighter subset')
    return definition, rows


def cases(definition, rows):
    tasks = []
    for level, indices in [('practical', range(64)), ('tighter', definition['tighter_indices'])]:
        for i in indices:
            row = dict(rows[i])
            tasks.append(dict(task_index=len(tasks), level=level, evaluation_id=row['evaluation_id'],
                              design_index=i, row=row,
                              random_seeds=[dict(generator='GSL', seed=str(row['random_seed']))]))
    return tasks


def xml_coordinates(row, definition):
    # The shared model builder checks XML coordinates, not the sampled ratios.
    # Its fixed interaction check is applied before setting the varied value.
    specs = [s for s in definition['free_parameters'] if s['short_name'] != INT]
    scaled = dict(row)
    for spec in specs:
        scaled[spec['short_name']] = float(row[spec['short_name']])*spec.get('xml_multiplier', 1.)
    return specs, scaled


def model(base, task, definition, folder):
    specs, scaled = xml_coordinates(task['row'], definition)
    root = p.model(base, scaled, specs, task['level'], folder, 1000)
    # Require a single global RNG so no hidden local seed can override EPS.
    generators = list(root.iter('randomNumberGenerator'))
    if len(generators) != 1 or generators[0] is not p.one(root, 'randomNumberGenerator'):
        raise ValueError('Expected one global randomNumberGenerator')
    generator = generators[0]
    generator.set('value', 'GSL')
    p.child(generator, 'seed', task['row']['random_seed'])
    p.child(generator, 'ompThreadOffset', 'false')
    p.child(generator, 'mpiRankOffset', 'false')
    p.child(root, 'mergerTreeSeeds', 'incremental')
    p.child(p.one(root, p.ENERGY), 'formFactorInteraction', .5*float(task['row'][INT]))
    verify(root, task, definition)
    return root


def verify(root, task, definition):
    specs, scaled = xml_coordinates(task['row'], definition)
    if not np.isclose(p.number(p.one(root, p.ENERGY+'/formFactorInteraction')),
                      .5*float(task['row'][INT]), rtol=2e-12, atol=0):
        raise ValueError('Incorrect interaction ratio in XML')
    checked = copy.deepcopy(root)
    p.one(checked, p.ENERGY+'/formFactorInteraction').set('value', '1.0')
    p.verify_parameters(checked, scaled, specs, task['level'], 1000)
    if p.seeds(root) != task['random_seeds'] or len(list(root.iter('randomNumberGenerator'))) != 1:
        raise ValueError('Incorrect evaluation random seed')
    for path, expected in [('randomNumberGenerator', 'GSL'), ('mergerTreeConstructor', 'build'),
                           ('mergerTreeBuilder', 'cole2000'), ('mergerTreeSeeds', 'incremental'),
                           ('randomNumberGenerator/ompThreadOffset', 'false'),
                           ('randomNumberGenerator/mpiRankOffset', 'false')]:
        if p.one(root, path).get('value').lower() != expected.lower():
            raise ValueError('Unexpected seed/tree configuration: '+path)


def audit_seed_source(source):
    """Guard the inspected EPS seed path and archive source evidence."""
    checks = {
        'source/merger_trees/construct/build/_class.F90': [
            'source="self%randomNumberGenerator_" destination="tree%randomNumberGenerator_"',
            'self%mergerTreeSeeds_%set'],
        'source/merger_trees/seeds/incremental.F90': [
            'seedSet(seed=tree%index,offset=.true.)'],
        'source/merger_trees/construct/builder/Cole2000/_class.F90': [
            'source="tree%randomNumberGenerator_" destination="self%workers(numberWorker)%randomNumberGenerator_"',
            'seedSet(seed=tree%index+numberWorker,offset=.true.)',
            'self%workers(numberWorker)%randomNumberGenerator_%uniformSample()'],
        'source/numerical/random_numbers/GSL.F90': [
            'if (offset) seed_=seed_+self%seed_', 'GSL_RNG_Set(self%randomNumberGenerator%rng,seed_)'],
    }
    evidence = {}
    for name, expressions in checks.items():
        path = source/name
        contents = re.sub(r'\s+', '', path.read_text())
        if any(re.sub(r'\s+', '', expression) not in contents for expression in expressions):
            raise ValueError('EPS seed implementation changed: '+name)
        evidence[name] = dict(sha256=p.sha(path), checked_expressions=expressions)
    return dict(files=evidence, conclusion='The global GSL seed is copied to each tree and used with index offsets by the Cole2000 builder. Changing the evaluation seed changes the EPS branching random stream.',
                separation_note='Base seeds differ by >=100000, well above the 1738 trees in the preceding same-sampling experiment. Neither thread nor MPI rank offsets are enabled.')


def reuse_environment(previous, output):
    """Reuse the successful sweep's frozen binary, tools and staged SDSS mask."""
    meta = json.loads((previous/'manifest.json').read_text())
    source = Path(meta['source'])
    if meta['source_revision'] != sweep.REVISION or p.git(source, 'rev-parse', 'HEAD') != sweep.REVISION:
        raise ValueError('Successful sweep and runtime source must use the pinned revision')
    if p.git(source, 'diff', 'HEAD', '--'):
        raise ValueError('Runtime source has tracked edits')
    exe = Path(meta['executable'])
    if p.sha(exe) != meta['executable_sha256']:
        raise ValueError('Successful sweep executable changed')
    environment = meta['environment']
    tools = Path(environment['GALACTICUS_TOOLS_PATH'])
    fsps = json.loads((previous/'provenance/fsps_build_provenance.json').read_text())
    if p.sha(tools/'fsps-4.0/src/autosps.exe') != fsps['executable_sha256']:
        raise ValueError('FSPS executable differs from the successful sweep')
    if not (tools/'fsps-4.0/src/patched.status').is_file():
        raise ValueError('FSPS installation is incomplete')
    mask = meta['survey_mask']
    if p.sha(mask['snapshot']) != mask['sha256']:
        raise ValueError('Staged survey mask changed')
    for key in ('GALACTICUS_DATA_PATH', 'SHMR_PATH', 'GALACTICUS_TOOLS_PATH'):
        if not Path(environment[key]).is_dir():
            raise ValueError('Missing '+key)
    environment = dict(environment, GALACTICUS_EXEC_PATH=str(source),
                       ENERGY_RATIO_EXECUTABLE=str(exe), ENERGY_COEFFICIENT_SURVEY_MASK=mask['snapshot'])
    output.write_text(''.join(f'export {key}={shlex.quote(value)}\n' for key, value in environment.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    gen = sub.add_parser('freeze')
    gen.add_argument('--output', type=Path, default=DESIGN)
    gen.add_argument('--sobol-seed', type=int, default=42)
    gen.add_argument('--seed-master', type=int, default=20261130)
    prep = sub.add_parser('prepare')
    prep.add_argument('--design', type=Path, default=DESIGN)
    prep.add_argument('--root', type=Path, required=True)
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--executable', type=Path, required=True)
    reuse = sub.add_parser('reuse-environment')
    reuse.add_argument('--previous', type=Path, required=True)
    reuse.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(args.output, args.sobol_seed, args.seed_master)
    elif args.action == 'prepare':
        import energy_ratio_pilot
        sweep.prepare(args, campaign=energy_ratio_pilot)
    else:
        reuse_environment(args.previous, args.output)


if __name__ == '__main__':
    main()
