import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

SCRIPTS=Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('disk_survey',SCRIPTS/'survey_compact_disks.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)


def data():
    return dict(diskMassStellar=np.array([2e7,2e7,2e7,0.,2e7]),
        diskMassGas=np.array([0.,0.,0.,3e6,0.]),
        spheroidMassStellar=np.array([2e7,1e10,2e7,1e8,2e7]),
        spheroidMassGas=np.zeros(5),diskRadius=np.array([.001,1.,100.,.01,0.]),
        weight=np.array([10.,1.,1.,1.,1.]))


def test_strict_threshold_weights_invalid_and_disk_fraction():
    arrays,rows,extreme,audit=s.measure(data(),min_count=1)
    assert rows[0]['eligible_count']==5 and rows[0]['invalid_radius_count']==1
    assert rows[0]['lt_0.001pc_count']==0
    assert rows[0]['lt_0.01pc_count']==1
    assert rows[0]['lt_0.01pc_count_fraction']==.25
    assert rows[0]['lt_0.01pc_weight_fraction']==pytest.approx(10/13)
    assert rows[1]['eligible_count']==3  # subdominant gas disk also excluded
    assert rows[2]['eligible_count']==4  # stellar selection omits gas-only disk
    assert rows[3]['eligible_count']==3
    assert extreme[0]['disk_radius_pc']==.001
    assert audit['catalog_rows']==5
    assert np.isnan(arrays['relation_quantiles'][0,-1]).all()


def test_total_weight_cdf_includes_out_of_range_and_zeros():
    np.testing.assert_allclose(s.cdf(np.array([-10.,0.,10.]),np.ones(3),[-6.,0.,6.]),[1/3,1/3,2/3])
    assert np.isnan(s.cdf(np.array([]),np.array([]),[0])).all()


def catalog(path,complete=True):
    d=data()
    with h5py.File(path,'w') as f:
        f.attrs['statusCompletion']=0 if complete else 1
        for name,a in [('Output1',1.),('Output2',.5)]:
            g=f.create_group('Outputs/'+name);g.attrs['outputExpansionFactor']=a
            g['mergerTreeStartIndex']=[0];g['mergerTreeCount']=[5]
            g['mergerTreeWeight']=[1.];g['mergerTreeIndex']=[77]
            g['nodeData/nodeSubsamplingWeight']=d['weight']
            for k in s.REQUIRED:
                value=d[k]/1e6 if k=='diskRadius' else d[k]
                dataset=g.create_dataset('nodeData/'+k,data=value)
                dataset.attrs['unitsInSI']=3.08567758135e22 if k=='diskRadius' else 1.98892e30


def test_snapshot_units_and_tree_ids(tmp_path):
    p=tmp_path/'g.hdf5';catalog(p)
    with h5py.File(p) as f:
        d=s.load_snapshot(f['Outputs/Output1'])
    np.testing.assert_allclose(d['diskRadius'],data()['diskRadius'])
    np.testing.assert_allclose(d['weight'],data()['weight'])
    assert (d['mergerTreeIndex']==77).all()


def test_extraction_separates_partial_and_skips_live(tmp_path):
    root=tmp_path/'evaluations';root.mkdir()
    for name,complete,status in [('eval-0',True,'ok'),('eval-1',False,'failed'),('eval-2',True,'running'),('eval-3',False,None)]:
        d=root/name;d.mkdir();catalog(d/'galacticus.hdf5',complete)
        if status:(d/'run_status.json').write_text(json.dumps({'status':status}))
        if status=='running':(d/'RUNNING').touch()
    out=tmp_path/'survey'
    s.extract(argparse.Namespace(evaluations=root,output=out,label='test',min_count=1,include_failed=True))
    with (out/'status.csv').open() as f: statuses={r['evaluation']:r for r in csv.DictReader(f)}
    assert statuses['eval-0']['status']=='complete'
    assert statuses['eval-1']['status']=='partial_failed'
    assert 'RUNNING marker' in statuses['eval-2']['detail']
    assert 'incomplete catalogue' in statuses['eval-3']['detail']
    with np.load(out/'models/eval-0/distributions.npz') as a:
        np.testing.assert_allclose(a['redshift'],[0,1])
        assert a['mass_cdf_weighted'].shape[:3]==(2,4,7)
    s.plot(argparse.Namespace(surveys=[out],output=tmp_path/'figures',redshifts=[0],redshift_tolerance=.05))
    assert len(list((tmp_path/'figures').glob('*.png')))==4
