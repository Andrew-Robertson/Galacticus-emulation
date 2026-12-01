#!/usr/bin/env python3
"""Read-only disk survey of full Galacticus catalogues; extract then compare.

Written by OpenAI Codex at Andrew Robertson's request.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import warnings

import h5py
import numpy as np
from analyze_campaign_compact_tail import expand_weights, unit_factor, quantile, neff

MASS_EDGES = np.arange(6., 13.01, 1.)
RADIUS_X = np.arange(-6., 6.01, .1)  # log10 scale radius / pc
THRESHOLDS = np.array([.001, .01, .1, 1., 10., 100., 1000.])
SELECTIONS = ['baryonic_disk_ge_1e6', 'baryonic_disk_ge_1e6_DT_ge_005',
              'stellar_disk_ge_1e7', 'stellar_disk_ge_1e7_DT_ge_005']
SELECTION_TITLES = [r'$M_{\mathrm{disk,bar}}\geq10^6 M_\odot$',
                    r'$M_{\mathrm{disk,bar}}\geq10^6 M_\odot$; baryonic D/T ≥ 0.05',
                    r'$M_{\mathrm{disk},\star}\geq10^7 M_\odot$',
                    r'$M_{\mathrm{disk},\star}\geq10^7 M_\odot$; stellar D/T ≥ 0.05']
REQUIRED = ['diskMassStellar', 'diskMassGas', 'spheroidMassStellar',
            'spheroidMassGas', 'diskRadius']


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def cdf(x, w, grid):
    if not len(x) or w.sum() <= 0:
        return np.full(len(grid), np.nan)
    order = np.argsort(x)
    return np.r_[0., np.cumsum(w[order])][np.searchsorted(x[order], grid, side='left')]/w.sum()


def load_snapshot(g):
    nodes = g['nodeData']; n = len(nodes['diskRadius'])
    data = {}
    for key in REQUIRED + ['diskVelocity', 'nodeIndex', 'mergerTreeIndex']:
        if key not in nodes:
            if key in REQUIRED:
                raise ValueError(f'Missing {key}')
            continue
        a = np.asarray(nodes[key]).reshape(-1)
        if len(a) != n:
            raise ValueError(f'Non-scalar field {key}')
        if key not in ('nodeIndex', 'mergerTreeIndex'):
            si = 3.08567758135e16 if key == 'diskRadius' else 1000. if key == 'diskVelocity' else 1.98892e30
            a = a * unit_factor(nodes[key], si)
        data[key] = a
    data['weight'] = expand_weights(g, n)
    if 'mergerTreeIndex' not in data and 'mergerTreeIndex' in g:
        ids = np.asarray(g['mergerTreeIndex'])
        starts, counts = np.asarray(g['mergerTreeStartIndex']), np.asarray(g['mergerTreeCount'])
        if len(ids) != len(starts):
            raise ValueError('Tree ID metadata length mismatch')
        data['mergerTreeIndex'] = np.empty(n, dtype=np.int64)
        for start, count, index in zip(starts, counts, ids):
            data['mergerTreeIndex'][int(start):int(start+count)] = index
    return data


def measure(d, min_count=20):
    ds, dg, ss, sg, r, w = [d[k] for k in REQUIRED + ['weight']]
    md, ms, mtstar = ds+dg, ss+sg, ds+ss
    mtbar = md+ms
    dtstar = np.divide(ds, mtstar, out=np.full(len(r), np.nan), where=mtstar>0)
    dtbar = np.divide(md, mtbar, out=np.full(len(r), np.nan), where=mtbar>0)
    # Tiny negative gas reservoirs are preserved; negative stellar masses or
    # non-positive component totals cannot define these selections.
    good_mass = (np.isfinite(ds+dg+ss+sg) & (ds>=0) & (ss>=0) & (md>0) & (ms>=0))
    masks = [good_mass & (md>=1e6), good_mass & (md>=1e6) & (dtbar>=.05),
             good_mass & (ds>=1e7), good_mass & (ds>=1e7) & (dtstar>=.05)]
    arrays = {k: [] for k in ['cdf_weighted', 'cdf_count', 'relation_quantiles',
                              'relation_count', 'relation_neff', 'mass_cdf_weighted',
                              'mass_cdf_count']}
    rows = []
    for i, mask in enumerate(masks):
        finite = mask & np.isfinite(r) & (r>0)
        # Raw counts include zero-abundance rows; weighted statistics do not.
        x, ww = np.log10(r[finite]), w[finite]
        row = dict(selection=SELECTIONS[i], eligible_count=int(mask.sum()),
                   valid_radius_count=int(finite.sum()), invalid_radius_count=int((mask & ~finite).sum()),
                   eligible_weight=float(w[mask].sum()), valid_radius_weight=float(ww.sum()),
                   effective_count=neff(ww), negative_disk_gas_count=int((mask & (dg<0)).sum()),
                   negative_spheroid_gas_count=int((mask & (sg<0)).sum()),
                   min_radius_pc=float(r[finite].min()) if finite.any() else float('nan'))
        for threshold in THRESHOLDS:
            key=f'lt_{threshold:g}pc'
            compact = finite & (r<threshold)
            row[key+'_count'] = int(compact.sum())
            row[key+'_count_fraction'] = compact.sum()/finite.sum() if finite.any() else float('nan')
            row[key+'_weight_fraction'] = w[compact].sum()/ww.sum() if ww.sum()>0 else float('nan')
        rows.append(row)
        arrays['cdf_weighted'].append(cdf(x, ww, RADIUS_X))
        arrays['cdf_count'].append(cdf(x, np.ones(len(x)), RADIUS_X))
        mass = md if i<2 else ds
        q, count, eff, mcw, mcn = [], [], [], [], []
        for lo, hi in zip(MASS_EDGES[:-1], MASS_EDGES[1:]):
            sel = finite & (mass>=10**lo) & (mass<10**hi)
            count.append(int(sel.sum())); eff.append(neff(w[sel]))
            q.append(quantile(np.log10(r[sel]), w[sel], [.01,.16,.5,.84,.99])
                     if sel.sum()>=min_count else np.full(5,np.nan))
            mcw.append(cdf(np.log10(r[sel]),w[sel],RADIUS_X))
            mcn.append(cdf(np.log10(r[sel]),np.ones(sel.sum()),RADIUS_X))
        for key, value in [('relation_quantiles',q),('relation_count',count),('relation_neff',eff),
                           ('mass_cdf_weighted',mcw),('mass_cdf_count',mcn)]:
            arrays[key].append(value)
    sel = np.flatnonzero(masks[0] & np.isfinite(r) & (r>0))
    extremes = []
    for j in sel[np.argsort(r[sel])[:20]]:
        extremes.append(dict(row_index=int(j), node_index=int(d['nodeIndex'][j]) if 'nodeIndex' in d else '',
            tree_index=int(d['mergerTreeIndex'][j]) if 'mergerTreeIndex' in d else '',
            disk_radius_pc=float(r[j]), disk_mass_stellar=float(ds[j]), disk_mass_gas=float(dg[j]),
            spheroid_mass_stellar=float(ss[j]), spheroid_mass_gas=float(sg[j]),
            stellar_disk_fraction=float(dtstar[j]), baryonic_disk_fraction=float(dtbar[j]),
            disk_velocity_km_s=float(d.get('diskVelocity',np.full(len(r),np.nan))[j]), weight=float(w[j])))
    audit = dict(catalog_rows=len(r), invalid_mass_rows=int((~good_mass).sum()))
    return {k:np.asarray(v) for k,v in arrays.items()}, rows, extremes, audit


def extract(args):
    root, out = args.evaluations, args.output
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and
                  ('eval-' in p.name or (p/'galacticus.hdf5').exists()))
    if not dirs:
        raise ValueError(f'No evaluation directories in {root}')
    out.mkdir(parents=True, exist_ok=False)
    (out/'models').mkdir()
    status, summaries, extremes = [], [], []
    helpers = Path(__file__).with_name('analyze_campaign_compact_tail.py')
    for source in (Path(__file__), helpers):
        shutil.copy2(source, out/source.name)
    dump(out/'manifest.json',dict(label=args.label, evaluations=str(root), include_failed=args.include_failed,
        selections=SELECTIONS, mass_edges=MASS_EDGES.tolist(), radius_log10_pc=RADIUS_X.tolist(),
        thresholds_pc=THRESHOLDS.tolist(), min_count=args.min_count,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        definition='Physical disk scale radius (not half-mass radius). Every saved snapshot separately.',
        weights='mergerTreeWeight * nodeSubsamplingWeight; raw counts also recorded.',
        normalization='Fractions condition on positive finite radii; invalid radii and mass states counted separately.',
        caveat='Saved snapshots cannot establish the incidence or lifetime of transient disks between outputs. Failed partial catalogues are censored and excluded from population bands.'))
    for number, folder in enumerate(dirs,1):
        row = dict(evaluation=folder.name, source=str(folder/'galacticus.hdf5'), status='error',
                   catalog_complete=False, runner_status='', snapshots=0, detail='')
        try:
            if (folder/'RUNNING').exists():
                raise RuntimeError('Skipped: RUNNING marker present')
            if (folder/'run_status.json').exists():
                row['runner_status']=json.loads((folder/'run_status.json').read_text()).get('status','')
                if row['runner_status'] not in ('ok','success','completed','failed'):
                    raise RuntimeError('Skipped: no terminal runner status')
            records, arrays, metadata = [], [], []
            with h5py.File(folder/'galacticus.hdf5','r') as f:
                row['catalog_complete'] = bool(f.attrs.get('statusCompletion',-999)==0)
                if not row['catalog_complete'] and not (args.include_failed and row['runner_status']=='failed'):
                    raise RuntimeError('Skipped: incomplete catalogue without explicit terminal failed status')
                version = {k:str(v) for k,v in f.get('Version',{}).attrs.items()} if 'Version' in f else {}
                if 'Outputs' not in f:
                    raise ValueError('No full catalogue Outputs')
                for name,g in f['Outputs'].items():
                    kind=g.attrs.get('outputType',b'snapshot')
                    if isinstance(kind,bytes): kind=kind.decode()
                    a=float(g.attrs.get('outputExpansionFactor',np.nan))
                    if kind!='snapshot' or not np.isfinite(a) or a<=0: continue
                    meta=dict(output=name,redshift=1/a-1,status='error',detail='')
                    try:
                        data=load_snapshot(g)
                        result,stats,worst,audit=measure(data,args.min_count)
                        prefix=dict(evaluation=folder.name,catalog_complete=row['catalog_complete'],output=name,redshift=meta['redshift'])
                        records.append((stats,worst,prefix));arrays.append(result)
                        meta.update(status='ok',**audit)
                    except (KeyError,ValueError,OSError) as error: meta['detail']=str(error)
                    metadata.append(meta)
            good=[m for m in metadata if m['status']=='ok']
            if not good: raise ValueError('No readable snapshots: '+str(metadata))
            dest=out/'models'/folder.name;dest.mkdir()
            np.savez_compressed(dest/'distributions.npz',redshift=[m['redshift'] for m in good],
                                **{k:np.stack([a[k] for a in arrays]) for k in arrays[0]})
            dump(dest/'metadata.json',dict(snapshots=metadata,version=version,source=row['source'],catalog_complete=row['catalog_complete']))
            for stats,worst,prefix in records:
                summaries.extend(dict(**prefix,**s) for s in stats)
                extremes.extend(dict(**prefix,**s) for s in worst)
            row.update(status='complete' if row['catalog_complete'] else 'partial_failed',snapshots=len(good),
                       detail=f'{len(metadata)-len(good)} unreadable snapshots')
        except (OSError,ValueError,KeyError,RuntimeError) as error: row['detail']=str(error)
        status.append(row)
        write_csv(out/'status.csv',status)
        print(f'[{number}/{len(dirs)}] {folder.name}: {row["status"]} {row["detail"]}',flush=True)
    write_csv(out/'summary.csv',summaries);write_csv(out/'smallest_disks.csv',extremes)
    if not summaries: raise RuntimeError('No snapshots extracted; see status.csv')
    print(f'Copy back {out}',flush=True)


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    args.output.mkdir(parents=True,exist_ok=False)
    campaigns=[]
    for folder in args.surveys:
        manifest=json.loads((folder/'manifest.json').read_text())
        models=[]
        with (folder/'status.csv').open() as f:
            for row in csv.DictReader(f):
                if row['status']!='complete': continue
                with np.load(folder/'models'/row['evaluation']/'distributions.npz') as a:
                    models.append({k:a[k] for k in a.files})
        campaigns.append((manifest['label'],models))
    if not any(models for _,models in campaigns): raise ValueError('No completed catalogues')
    colors=['#b12424','#1764a0','#8556a6']
    def band(ax,x,ys,color,label):
        if not ys:return
        y=np.asarray(ys)
        for line in y[:50]: ax.plot(x,line,color=color,alpha=.07,lw=.5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            q=np.nanpercentile(y,[2.5,16,50,84,97.5],axis=0)
        q[:,np.isfinite(y).mean(axis=0)<.5]=np.nan
        ax.fill_between(x,q[0],q[4],color=color,alpha=.08)
        ax.fill_between(x,q[1],q[3],color=color,alpha=.20)
        ax.plot(x,q[2],color=color,label=label)
    for z in args.redshifts:
        selected=[]
        for label,models in campaigns:
            chosen=[]
            for m in models:
                j=int(np.argmin(abs(m['redshift']-z)))
                if abs(m['redshift'][j]-z)<=args.redshift_tolerance:
                    chosen.append({k:v[j] for k,v in m.items()})
            selected.append((label,chosen))
        for weighted in [True,False]:
            key='cdf_weighted' if weighted else 'cdf_count'
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            for i,ax in enumerate(axes.flat):
                for c,(label,models) in zip(colors,selected):
                    band(ax,RADIUS_X,[m[key][i] for m in models],c,f'{label} ({len(models)})')
                ax.set(title=SELECTION_TITLES[i],xlabel='log10(disk scale radius / pc)',
                       ylabel='Fraction below radius',yscale='log',ylim=(1e-6,1.05),xlim=(-5,5))
                ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.suptitle(f'Disk sizes: z ≈ {z:g}; '+('abundance weighted' if weighted else 'raw galaxy counts'))
            fig.supxlabel('Completed catalogues only. Each model normalized separately; bands: central 68/95% across models.\nZeros retained in statistics, invisible on logarithmic axes; snapshots do not capture every transient state.',fontsize=9)
            for ext in ['png','pdf']:fig.savefig(args.output/f'disk_cdf_z{z:g}_{key}.{ext}',dpi=160)
            plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for i,ax in enumerate(axes.flat):
            for c,(label,models) in zip(colors,selected):
                band(ax,(MASS_EDGES[:-1]+MASS_EDGES[1:])/2,[m['relation_quantiles'][i,:,2] for m in models],c,f'{label} ({len(models)})')
            ax.set(title=SELECTION_TITLES[i],xlabel='log10(disk '+('baryonic' if i<2 else 'stellar')+' mass / Msun)',ylabel='Median log10(disk scale radius / pc)')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.suptitle(f'Disk mass–size relations: z ≈ {z:g}')
        for ext in ['png','pdf']:fig.savefig(args.output/f'disk_mass_size_z{z:g}.{ext}',dpi=160)
        plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
        for i,ax in enumerate(axes.flat):
            for c,(label,models) in zip(colors,selected):
                band(ax,RADIUS_X,[m['mass_cdf_weighted'][0,i] for m in models],c,f'{label} ({len(models)})')
            ax.set(title=f'{MASS_EDGES[i]:g} ≤ log10(Mdisk,baryon/Msun) < {MASS_EDGES[i+1]:g}',
                   xlabel='log10(disk scale radius / pc)',ylabel='Weighted fraction below radius',yscale='log',ylim=(1e-6,1.05),xlim=(-5,5))
            ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.suptitle(f'Compact disks in baryonic mass bins: z ≈ {z:g}')
        for ext in ['png','pdf']:fig.savefig(args.output/f'disk_mass_bin_cdf_z{z:g}.{ext}',dpi=160)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('extract');p.add_argument('--evaluations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--label',required=True)
    p.add_argument('--include-failed',action='store_true');p.add_argument('--min-count',type=int,default=20)
    p=sub.add_parser('plot');p.add_argument('surveys',type=Path,nargs='+')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--redshifts',type=float,nargs='+',default=[0,1,2])
    p.add_argument('--redshift-tolerance',type=float,default=.05)
    args=parser.parse_args()
    if args.command=='extract':extract(args)
    else:plot(args)

if __name__=='__main__':main()
