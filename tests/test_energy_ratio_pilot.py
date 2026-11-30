"""Joint-design, seed isolation, XML mapping and HPC staging regression tests.

Written by OpenAI Codex at Andrew Robertson's request.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from test_energy_precision_pilot import fixture_base, staged
import prepare_energy_precision_pilot as p
import energy_coefficient_sweep as sweep
import energy_ratio_pilot as pilot


def test_frozen_design_priors_and_seeds(tmp_path):
    definition, rows = pilot.design(pilot.DESIGN)
    old, _ = p.design()
    assert definition['free_parameters'][:20] == old['free_parameters'][:20]
    assert [s['short_name'] for s in definition['free_parameters']][-2:] == [pilot.SPH, pilot.INT]
    for name, low, high in [(pilot.SPH, .5, 2.), (pilot.INT, 1., 4.)]:
        for row in rows:
            assert low < float(row[name]) < high
            assert float(row[name]) == pytest.approx(low*(high/low)**float(row[name+'_quantile']))
    seeds = [int(r['random_seed']) for r in rows]
    assert seeds == pilot.evaluation_seeds(20261130, 64)[0]
    assert min(np.diff(sorted(seeds))) >= 100000
    assert len(set(seeds)) == 64
    assert pilot.evaluation_seeds(20261131, 64)[0] != seeds
    pilot.freeze(tmp_path/'frozen')
    assert (tmp_path/'frozen/samples.csv').read_bytes() == (pilot.DESIGN/'samples.csv').read_bytes()
    with pytest.raises(FileExistsError):
        pilot.freeze(tmp_path/'frozen')


def base():
    root = fixture_base()
    ET.SubElement(root, 'mergerTreeBuilder', value='cole2000')
    return root


def test_all_pairs_only_change_accuracy_and_verify_processed_xml(tmp_path):
    definition, rows = pilot.design(pilot.DESIGN)
    tasks = pilot.cases(definition, rows)
    assert len(tasks) == 80
    practical = {}
    for task in tasks:
        root = pilot.model(base(), task, definition, tmp_path)
        assert p.number(p.one(root, p.ENERGY+'/formFactorSpheroid')) == .5*float(task['row'][pilot.SPH])
        assert p.number(p.one(root, p.ENERGY+'/formFactorInteraction')) == .5*float(task['row'][pilot.INT])
        assert p.number(p.one(root, 'mergerRemnantSize/energyOrbital')) == float(task['row']['energyOrbital'])
        if task['level'] == 'practical':
            practical[task['design_index']] = ET.tostring(root)
        else:
            p.one(root, p.ENERGY+'/stepFiniteDifferenceRelative').set('value', str(p.SETTINGS['practical']['fd']))
            p.one(root, 'galacticStructureSolver/solutionTolerance').set('value', '1e-07')
            assert ET.tostring(root) == practical[task['design_index']]
    task = tasks[0]
    for path, value, error in [
        ('randomNumberGenerator/seed', '1234', 'seed'),
        ('randomNumberGenerator/ompThreadOffset', 'true', 'configuration'),
        ('mergerTreeSeeds', 'random', 'configuration'),
        (p.ENERGY+'/formFactorInteraction', '99', 'interaction'),
        (p.ENERGY+'/formFactorSpheroid', '99', 'coordinate'),
    ]:
        root = pilot.model(base(), task, definition, tmp_path)
        p.one(root, path).set('value', value)
        with pytest.raises(ValueError, match=error):
            pilot.verify(root, task, definition)
    root = base()
    ET.SubElement(p.one(root, 'mergerTreeConstructor'), 'randomNumberGenerator', value='GSL')
    with pytest.raises(ValueError, match='global'):
        pilot.model(root, task, definition, tmp_path)


def test_prepare_eighty_dry_runs_and_execute_both_levels(staged, tmp_path, monkeypatch):
    repo = tmp_path/'launcher'
    (repo/'inputs/energy_coefficients').mkdir(parents=True)
    shutil.copytree(p.REPO/'scripts', repo/'scripts')
    original = ET.parse(staged.original/'base_parameters.xml').getroot()
    ET.SubElement(original, 'mergerTreeBuilder', value='cole2000')
    path = repo/'inputs/energy_coefficients/historical_base.xml'
    p.xml(original, path)
    monkeypatch.setattr(sweep, 'BASE_SHA', p.sha(path))
    monkeypatch.setattr(sweep, 'REVISION', p.git(staged.source, 'rev-parse', 'HEAD'))
    monkeypatch.setattr(sweep, 'MIGRATION_BASE', sweep.REVISION)
    monkeypatch.setattr(pilot, 'audit_seed_source', lambda source: dict(fixture=True))
    monkeypatch.setattr(p, 'REPO', repo)
    mask = Path(os.environ['GALACTICUS_DATA_PATH'])/'dynamic'/p.SURVEY_MASK
    mask.parent.mkdir(parents=True)
    mask.write_bytes(b'1 polygons\n'+b' '*1000000)
    args = SimpleNamespace(root=tmp_path/'pilot', design=pilot.DESIGN, source=staged.source, executable=staged.executable)
    sweep.prepare(args, campaign=pilot)
    root = args.root
    tasks = json.loads((root/'tasks.json').read_text())
    assert (root/'PREPARED').exists()
    assert all((root/'validation'/t['level']/t['evaluation_id']/'SUCCESS').exists() for t in tasks)
    assert len(p.read_rows(root/'practical/samples.csv')) == 64
    assert len(p.read_rows(root/'tighter/samples.csv')) == 16
    assert (root/'provenance/design/samples.csv').read_bytes() == (pilot.DESIGN/'samples.csv').read_bytes()
    for index in (0, 64):
        sweep.execute(root, index)
        folder = root/tasks[index]['level']/'evaluations'/tasks[index]['evaluation_id']
        assert json.loads((folder/'run_status.json').read_text())['status'] == 'ok'
    with pytest.raises(FileExistsError):
        sweep.execute(root, 0)
    (root/'energy_ratio_pilot.py').write_text('changed')
    with pytest.raises(ValueError, match='Frozen script'):
        sweep.execute(root, 1)


def test_submission_reuses_frozen_runtime_and_dependencies(tmp_path, staged):
    previous = tmp_path/'successful_sweep'
    (previous/'provenance').mkdir(parents=True)
    tools = tmp_path/'tools'
    (tools/'fsps-4.0/src').mkdir(parents=True)
    fsps = tools/'fsps-4.0/src/autosps.exe'
    fsps.write_text('test FSPS')
    (fsps.parent/'patched.status').touch()
    p.dump(previous/'provenance/fsps_build_provenance.json', dict(executable_sha256=p.sha(fsps)))
    mask = previous/'provenance/mask.pol'
    mask.write_text('mask fixture')
    # The preflight runs in a new Python interpreter: use the known pinned
    # commit in a fake git command, avoiding any real remote or scheduler.
    bindir = tmp_path/'bin'
    bindir.mkdir()
    git = bindir/'git'
    git.write_text('#!/bin/sh\ncase "$*" in\n*rev-parse*) echo '+sweep.REVISION+';;\nesac\n')
    git.chmod(0o755)
    record = tmp_path/'submissions.jsonl'
    sbatch = bindir/'sbatch'
    sbatch.write_text('#!/usr/bin/env python3\nimport os,sys,json\np=os.environ["SBATCH_RECORD"]\nwith open(p,"a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\nprint(100+len(open(p).readlines()))\n')
    sbatch.chmod(0o755)
    p.dump(previous/'manifest.json', dict(source=str(staged.source), source_revision=sweep.REVISION,
        executable=str(staged.executable), executable_sha256=p.sha(staged.executable),
        environment=dict(GALACTICUS_TOOLS_PATH=str(tools), GALACTICUS_DATA_PATH=str(tmp_path), SHMR_PATH=str(tmp_path)),
        survey_mask=dict(snapshot=str(mask), sha256=p.sha(mask))))
    env = dict(os.environ, PATH=str(bindir)+os.pathsep+os.environ['PATH'],
               SBATCH_RECORD=str(record), ENERGY_RATIO_PREVIOUS=str(previous), ENERGY_RATIO_OUTPUT=str(tmp_path/'output'))
    subprocess.run(['bash', str(p.REPO/'scripts/submit_energy_ratio_pilot_caltech.sh')], env=env, check=True)
    calls = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(calls) == 3
    assert '--array=0-79%8' in calls[1]
    assert '--dependency=afterok:101' in calls[1]
    assert '--dependency=afterok:101,afterany:102' in calls[2]
    assert '--time=72:00:00' in calls[1]
    assert str(staged.executable) in (tmp_path/'output_submission/environment.sh').read_text()
    # A damaged tool must fail before any further jobs are submitted.
    fsps.write_text('changed')
    env['ENERGY_RATIO_OUTPUT'] = str(tmp_path/'other')
    result = subprocess.run(['bash', str(p.REPO/'scripts/submit_energy_ratio_pilot_caltech.sh')], env=env, capture_output=True)
    assert result.returncode != 0
    assert 'FSPS executable differs' in result.stderr.decode()
    assert len(record.read_text().splitlines()) == 3
