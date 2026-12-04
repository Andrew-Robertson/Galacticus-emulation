import sys
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import submit_matched_map_validation as submit
from run_campaign_pipeline import _resolve_variables, _profile_variables, _expand_argv


def test_matching_map_and_distinct_eps_unit_commands(tmp_path, monkeypatch):
    (tmp_path/'source').mkdir()
    (tmp_path/'source/Galacticus.exe').write_bytes(b'test executable')
    map_file=tmp_path/'maximum_a_posteriori_model_changes.xml'
    map_file.write_text('<changes/>')
    submit.write(tmp_path/'validation_plan.json',{'map_sha256':submit.sha(map_file)})
    (tmp_path/'source_pipeline.yaml').write_bytes((ROOT/'configs/pipelines/standard_observables_plus_halpha.yaml').read_bytes())
    monkeypatch.setattr(submit.subprocess,'check_output',lambda args,**kwargs: submit.REVISION+'\n' if 'rev-parse' in args else '')
    commands=[]
    monkeypatch.setattr(submit.subprocess,'run',lambda args,**kwargs:commands.append(args))
    submit.submit_validations(tmp_path)
    assert len(commands)==2
    cfg=yaml.safe_load((tmp_path/'validation_pipeline.yaml').read_text())
    stage=next(s for s in cfg['stages'] if s['name']=='run_combined_best_fit_galacticus')
    rendered=[]
    for cmd in commands:
        profiles=[cmd[i+1] for i,a in enumerate(cmd) if a=='--profile']
        overrides=dict(cmd[i+1].split('=',1) for i,a in enumerate(cmd) if a=='--set')
        variables=_resolve_variables(cfg['variables'],_profile_variables(cfg,profiles),overrides)
        argv=_expand_argv(stage['commands'][0]['argv'],variables)
        assert argv[argv.index('--mcmc-dir')+1]==str(tmp_path)
        assert argv[argv.index('--galacticus-executable')+1]==str(tmp_path/'source/Galacticus.exe')
        assert '--dry-run-first' in argv
        assert '--postprocess-emission-line-dust' in argv
        assert '--no-include-dependencies' in cmd
        rendered.append(argv)
    assert '--changes-file' not in rendered[0]
    assert rendered[1].count('--changes-file')==2
    assert rendered[0][rendered[0].index('--output-dir')+1]!=rendered[1][rendered[1].index('--output-dir')+1]
