"""Build the combined UNIT fixes in Slurm, then submit matched EPS and UNIT d1-10.

Only existing MAP artifacts are read. Code, input, MAP and datasets environment
are frozen under the fit's joint-MCMC directory; earlier runs are untouched.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from prepare_mixed_bugfix_campaign import read, write, sha
from submit_updated_unit_map import write_files

REPO = Path(__file__).resolve().parents[1]
REVISION = '45c8a5c201d46d5609598f9258d6a2863618ba31'
JOINT = ('MCMCs_production_from_exploratory_MAP/standard_observables_plus_emission_line_lfs/'
         'all_standard_observables_plus_halpha_sobral_1dustdraw_pca99_sobralLogErr')


def submit_validations(root):
    import yaml
    proof = read(root/'validation_plan.json')
    exe = root/'source/Galacticus.exe'
    revision = subprocess.check_output(['git','-C',str(exe.parent),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(exe.parent),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision != REVISION or dirty:
        raise ValueError('Build checkout differs from the pinned clean revision')
    write(root/'build_provenance.json', dict(revision=revision, executable=str(exe),
        executable_sha256=sha(exe), build_job=os.environ.get('SLURM_JOB_ID')))
    if sha(root/'maximum_a_posteriori_model_changes.xml') != proof['map_sha256']:
        raise ValueError('Frozen MAP changed')
    config = yaml.safe_load((root/'source_pipeline.yaml').read_text())
    config['variables'].update(ROOT=str(root/'campaign_snapshot'),
        PIPELINE_OUTPUT_ROOT=str(root), COMBINED_MCMC_ROOT=str(root),
        BEST_FIT_GALACTICUS_EXECUTABLE=str(exe), COMBINED_BEST_FIT_EXTRA_ARGS=[])
    # Use the existing pipeline phase and post-processing, with explicit dry-run.
    for stage in config['stages']:
        if stage['name']=='run_combined_best_fit_galacticus':
            argv=stage['commands'][0]['argv']
            if '--dry-run-first' not in argv:
                argv.append('--dry-run-first')
    config_path=root/'validation_pipeline.yaml'
    config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    for mode in ('EPS','UNIT_d001_010'):
        run=root/mode
        run.mkdir(exist_ok=False)
        command=[sys.executable,str(REPO/'scripts/submit_campaign_pipeline_slurm.py'),
            '--config',str(config_path),'--stage','run_combined_best_fit_galacticus',
            '--no-include-dependencies','--no-default-profiles',
            '--set',f'COMBINED_BEST_FIT_RUN_DIR={run}',
            '--python-command',sys.executable,'--partition','expansion','--qos','normal',
            '--job-prefix',f'masked-newcode-{mode}',
            '--script-dir',str(run/'submission'),'--logs-dir',str(run/'logs'),
            '--provenance-path',str(run/'SUBMISSION_PROVENANCE.md')]
        if mode.startswith('UNIT'):
            command += ['--profile','paper_unit_map','--set',f'UNIT_CONVERSION={root / "EPStoUNIT.xml"}',
                        '--set',f'UNIT_FILES={root / "UNIT_d001_010.xml"}']
        subprocess.run(command+['--submit'],check=True)
    print('Submitted EPS and UNIT d1-10:',root,flush=True)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--fit-root',type=Path)
    p.add_argument('--trees-dir',type=Path,default=Path('/resnick/groups/carnegie_poc/dmtheory/mergerTrees/UNIT'))
    p.add_argument('--submit',action='store_true')
    p.add_argument('--after-build',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.after_build:
        submit_validations(args.after_build.resolve()); return
    if args.fit_root is None:
        p.error('--fit-root is required')
    fit=args.fit_root.resolve(); view=fit/'training'; mcmc=view/'gp_mcmc'/JOINT
    map_file=mcmc/'maximum_a_posteriori_model_changes.xml'
    trees=[args.trees_dir.resolve()/f'Tree_UNIT_001_SF10000_d{i}.hdf5' for i in range(1,11)]
    template=view/'evaluations/sobol_1024_20p_simpleSizes_moreHalos-eval-0000/input.xml'
    for file in [map_file,template,view/'assembly.json',view/'READY.json',fit/'pipeline.yaml',*trees]:
        if not file.is_file(): raise FileNotFoundError(file)
    if read(view/'READY.json')['n_evaluations']!=1024:
        raise ValueError('Expected the full 1024-model fit')
    revision=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    committed=subprocess.check_output(['git','-C',str(REPO),'show',f'{revision}:scripts/submit_matched_map_validation.py'])
    if committed!=Path(__file__).read_bytes():
        raise ValueError('Use the committed submission script')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root=mcmc/f'validation_combined_fixes_{stamp}'; root.mkdir()
    (root/'logs').mkdir(); code=root/'code'; code.mkdir()
    archive=root/'pipeline_code.tar'
    subprocess.run(['git','-C',str(REPO),'archive','--output',str(archive),revision],check=True)
    subprocess.run(['tar','-xf',str(archive),'-C',str(code)],check=True)
    shutil.copy2(map_file,root/map_file.name)
    shutil.copy2(fit/'pipeline.yaml',root/'source_pipeline.yaml')
    shutil.copy2(code/'configs/unit/paper_EPStoUNIT.xml',root/'EPStoUNIT.xml')
    write_files(root/'UNIT_d001_010.xml',trees,original_accretion=True)
    snapshot=root/'campaign_snapshot'; (snapshot/'evaluations/model-eval-0000').mkdir(parents=True)
    shutil.copy2(template,snapshot/'evaluations/model-eval-0000/input.xml')
    shutil.copy2(view/'assembly.json',snapshot/'assembly.json')
    env=read(view/'assembly.json')['configuration']['environment']
    write(root/'validation_plan.json',dict(fit=str(fit),source_mcmc=str(mcmc),
        map_sha256=sha(map_file),template_sha256=sha(template),galacticus_revision=REVISION,
        pipeline_revision=revision,pipeline_archive_sha256=sha(archive),
        eps_reference=str(mcmc/'bestFitModel_GalacticusRun'),
        unit_policy='negative accretion true, new growth only false; allowNegativeCGMMass unchanged',
        trees=[dict(path=str(t),size=t.stat().st_size,mtime_ns=t.stat().st_mtime_ns) for t in trees],
        note='Tree identities are size/mtime, not content checksums. Both runs use the same frozen MAP.'))
    lines=['#!/bin/bash','set -euo pipefail']
    for key,value in env.items():
        if not key.replace('_','').isalnum() or key[0].isdigit(): raise ValueError(key)
        lines.append(f'export {key}={shlex.quote(str(value))}')
    source=root/'source'
    lines += [f'git clone --no-checkout https://github.com/galacticusorg/galacticus.git {shlex.quote(str(source))}',
        f'cd {shlex.quote(str(source))}',f'git fetch origin {REVISION}',f'git checkout --detach {REVISION}',
        'git submodule update --init --recursive',f'export GALACTICUS_EXEC_PATH={shlex.quote(str(source))}',
        'export PYTHONPATH="$GALACTICUS_EXEC_PATH/python${PYTHONPATH:+:$PYTHONPATH}"',
        'make -j "$SLURM_CPUS_PER_TASK" Galacticus.exe',
        shlex.join([sys.executable,str(code/'scripts/submit_matched_map_validation.py'),'--after-build',str(root)])]
    script=root/'build_and_submit.sbatch'; script.write_text('\n'.join(lines)+'\n')
    command=['sbatch','--job-name=masked-MAP-build','--partition=expansion','--qos=normal',
        '--nodes=1','--ntasks=1','--cpus-per-task=8','--mem=64G','--time=06:00:00',
        '--no-requeue','--mail-type=END,FAIL','--output='+str(root/'logs/build-%j.out'),
        '--error='+str(root/'logs/build-%j.err'),str(script)]
    print('Validation directory:',root,flush=True)
    if args.submit: subprocess.run(command,check=True)
    else: print(shlex.join(command))


if __name__=='__main__': main()
