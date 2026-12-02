import copy
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from submit_full_mixed_gp_mcmc import CUTS, configure
from run_interactive_observables_mcmc import _observable_mask, _parse_x_ranges


def test_host_cuts_use_native_units():
    ranges = _parse_x_ranges(CUTS)
    sfr = np.array([-0.9525, -0.8268, -0.7011, -0.5754])
    result = _observable_mask({'observable_key': 'sfr_function_robotham2011',
                              'x_plot': sfr + 9}, ranges['sfr_function_robotham2011'])
    assert result.tolist() == [False, False, True, True]
    for key in ('smf_z0', 'mzr_blanc2019'):
        assert _observable_mask({'observable_key': key, 'x_plot': [8.75, 9., 9.25]},
                                ranges[key]).tolist() == [False, True, True]


def test_pipeline_has_same_cuts_in_both_phases_and_chained_map():
    base = yaml.safe_load((ROOT/'configs/pipelines/standard_observables_plus_halpha.yaml').read_text())
    config = configure(copy.deepcopy(base), Path('/training'), Path('/source/Galacticus.exe'))
    stages = {s['name']: s for s in config['stages']}
    for name in ('run_mcmc_all_standard_plus_halpha_exploratory', 'run_mcmc_all_standard_plus_halpha'):
        argv = stages[name]['commands'][0]['argv']
        assert [argv[i+1] for i,a in enumerate(argv) if a=='--standard-observable-x-range'] == CUTS
    assert 'run_mcmc_all_standard_plus_halpha_exploratory' in stages['run_mcmc_all_standard_plus_halpha']['depends_on']
    assert '${COMBINED_PRODUCTION_INIT_ARGS}' in stages['run_mcmc_all_standard_plus_halpha']['commands'][0]['argv']
    assert 'run_mcmc_all_standard_plus_halpha' in stages['run_combined_best_fit_galacticus']['depends_on']
    assert '--dry-run-first' in stages['run_combined_best_fit_galacticus']['commands'][0]['argv']
    assert stages['train_standard_emulators'] == next(s for s in base['stages'] if s['name']=='train_standard_emulators')
