"""Freeze all 1024 existing evaluations and submit the joint paper fit plus EPS MAP.

Run from the committed checkout. A campaign-local git archive freezes pipeline
code; a short Slurm job validates/assembles inputs and submits the dependency chain.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
OLD_VIEW = 'preliminary_mixed_1020_20261118T211707Z'
# Native SFR x_plot is log10(Msun/Gyr), hence -0.75 + 9 = 8.25.
CUTS = ['smf_z0=9:inf', 'sfr_function_robotham2011=8.25:inf', 'mzr_blanc2019=9:inf']


def configure(config, view, exe):
    config['variables'].update(ROOT=str(view), PIPELINE_OUTPUT_ROOT=str(view/'gp_mcmc'),
        BEST_FIT_GALACTICUS_EXECUTABLE=str(exe))
    for stage in config['stages']:
        if stage['name'] in ('run_mcmc_all_standard_plus_halpha_exploratory',
                             'run_mcmc_all_standard_plus_halpha'):
            for command in stage['commands']:
                for cut in CUTS:
                    command['argv'] += ['--standard-observable-x-range', cut]
        if stage['name'] == 'run_combined_best_fit_galacticus':
            stage['commands'][0]['argv'].append('--dry-run-first')
    return config


def assemble_and_submit(view):
    import yaml
    import prepare_mixed_bugfix_campaign as mixed
    plan = mixed.read(view/'submission.json')
    campaign = Path(plan['campaign'])
    old = campaign/OLD_VIEW
    # prepare expects a new directory; submission artifacts live in its parent.
    training = view/'training'
    mixed.prepare(campaign, training)
    manifest = mixed.read(training/'assembly.json')
    records = manifest['records']
    if (len(records) != 1024 or {r['index'] for r in records} != set(range(1024))
            or sum(r['kind']=='original' for r in records) != 991):
        raise ValueError('Expected exactly 991 original + 33 PR1785 evaluations; inspect status.csv')
    old_records = {r['evaluation_id']:r for r in mixed.read(old/'assembly.json')['records']}
    for record in records:
        name = record['evaluation_id']
        if name in old_records:
            prior = old_records[name]
            if (Path(prior['files']['galacticus.hdf5']).resolve() !=
                    Path(record['files']['galacticus.hdf5']).resolve()
                    or prior['input_sha256'] != record['input_sha256']):
                raise ValueError(f'Previous view uses a different source: {name}')
            dust = old/'evaluations'/name/'emission_line_dust'
            mixed.check_dust(dust, name)
            record['dust_source'] = str(dust.resolve())
    mixed.write(training/'assembly.json', manifest)
    mixed.build(training)
    exe = Path(plan['executable'])
    if mixed.sha(exe) != mixed.NEW_SHA:
        raise ValueError('MAP executable checksum changed')
    os.environ.update(manifest['configuration']['environment'])
    os.environ['GALACTICUS_EXEC_PATH'] = str(exe.parent)
    config = configure(yaml.safe_load((REPO/'configs/pipelines/standard_observables_plus_halpha.yaml').read_text()), training, exe)
    config_path = view/'pipeline.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [sys.executable, str(REPO/'scripts/submit_campaign_pipeline_slurm.py'),
        '--config', str(config_path), '--stage', 'plot_combined_best_fit_with_actual',
        '--profile', 'mcmc_transformed_parameters', '--profile', 'paper_sobral_log_errors',
        '--no-default-profiles', '--python-command', sys.executable,
        '--partition', 'expansion', '--qos', 'normal', '--mem', '32G',
        '--time', '144:00:00', '--job-prefix', 'paper1024-cuts',
        '--script-dir', str(view/'slurm_scripts'), '--logs-dir', str(view/'logs'),
        '--manifest-path', str(view/'pipeline_jobs.json'),
        '--provenance-path', str(view/'SUBMISSION_PROVENANCE.md'), '--submit']
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--campaign-root', type=Path)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--assemble', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.assemble:
        assemble_and_submit(args.assemble.resolve())
        return
    if not args.campaign_root:
        parser.error('--campaign-root is required')
    import prepare_mixed_bugfix_campaign as mixed
    campaign = args.campaign_root.resolve()
    exe = campaign/'diagnostics/eval0043_pr1785_20261113T234018Z/source/Galacticus.exe'
    if mixed.sha(exe) != mixed.NEW_SHA:
        raise ValueError('MAP executable differs from the tested PR1785 build')
    for path in (campaign/OLD_VIEW/'READY.json', campaign/'samples.csv'):
        if not path.is_file():
            raise FileNotFoundError(path)
    revision = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'], text=True).strip()
    # Archive tracked committed code, deliberately excluding unrelated local edits.
    if subprocess.check_output(['git','-C',str(REPO),'diff','HEAD','--',
        'scripts/submit_full_mixed_gp_mcmc.py','scripts/prepare_mixed_bugfix_campaign.py'], text=True):
        raise RuntimeError('Commit/update the preparation scripts before submitting')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    view = campaign/f'full_mixed_1024_hostcuts_{stamp}'
    view.mkdir()
    (view/'logs').mkdir()
    code = view/'code'
    code.mkdir()
    archive = view/'pipeline_code.tar'
    subprocess.run(['git','-C',str(REPO),'archive', '--output',str(archive),revision],check=True)
    subprocess.run(['tar','-xf',str(archive),'-C',str(code)],check=True)
    mixed.write(view/'submission.json',dict(campaign=str(campaign),code_revision=revision,
        code_archive_sha256=mixed.sha(archive),executable=str(exe),executable_sha256=mixed.NEW_SHA,
        cuts_native_x=CUTS,cut_units='SFR: log10(Msun/Gyr); mass: log10(Msun)',
        note='Existing simulations/seeds unchanged; paper GP noise treatment; joint fit and EPS MAP only.'))
    command = [sys.executable,str(code/'scripts/submit_full_mixed_gp_mcmc.py'),'--assemble',str(view)]
    script = view/'assemble_and_submit.sbatch'
    script.write_text('#!/bin/bash\nset -euo pipefail\nexport MPLBACKEND=Agg\n'
        'export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1\n'
        + shlex.join(command)+'\n')
    submit = ['sbatch','--job-name=paper1024-assemble','--partition=expansion','--qos=normal',
        '--nodes=1','--ntasks=1','--cpus-per-task=1','--mem=32G','--time=04:00:00',
        '--no-requeue','--output='+str(view/'logs/assembly-%j.out'),
        '--error='+str(view/'logs/assembly-%j.err'),str(script)]
    print('New fit directory:',view,flush=True)
    if args.submit:
        subprocess.run(submit,check=True)
    else:
        print(shlex.join(submit))


if __name__ == '__main__':
    main()
