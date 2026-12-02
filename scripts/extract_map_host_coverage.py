"""Extract compact MAP catalogues for root-host coverage comparisons; no simulations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import h5py
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def tree_rows(group):
    nd = group['nodeData']
    n = len(nd['basicMass'])
    arrays = [np.asarray(group[k][...]) for k in
              ('mergerTreeIndex', 'mergerTreeStartIndex', 'mergerTreeCount', 'mergerTreeWeight')]
    if len({len(x) for x in arrays}) != 1:
        raise ValueError(f'{group.name}: inconsistent tree table lengths')
    ids, starts, counts, weights = arrays
    if len(set(map(int, ids))) != len(ids):
        raise ValueError(f'{group.name}: repeated tree IDs')
    ranges = sorted((int(s), int(s+c)) for s, c in zip(starts, counts) if c)
    cursor = 0
    for start, end in ranges:
        if start != cursor or end < start or end > n:
            raise ValueError(f'{group.name}: tree ranges overlap or leave gaps')
        cursor = end
    if cursor != n or np.any(counts < 0):
        raise ValueError(f'{group.name}: incomplete tree ranges')
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError(f'{group.name}: invalid tree weights')
    return ids, starts, counts, weights


def extract(source, dest):
    report = {'source': str(source.resolve()), 'source_size': source.stat().st_size,
              'source_mtime_ns': source.stat().st_mtime_ns, 'outputs': {}}
    with h5py.File(source, 'r') as f, h5py.File(dest, 'x') as out:
        if f.attrs.get('statusCompletion', None) != 0:
            raise ValueError(f'{source}: absent/nonzero statusCompletion')
        out.attrs.update(f.attrs)
        for name in ('analyses', 'Parameters', 'Version', 'Build'):
            if name in f:
                f.copy(name, out)
        outputs = f['Outputs']
        z0_candidates = [g for g in outputs.values()
                         if np.isclose(float(g.attrs.get('outputExpansionFactor', -1)),
                                       1.0, rtol=0, atol=1.e-7)]
        if len(z0_candidates) != 1:
            raise ValueError('Expected exactly one z=0 output with outputExpansionFactor=1')
        z0 = z0_candidates[0]
        ids, starts, counts, weights = tree_rows(z0)
        mass = z0['nodeData/basicMass'][...]
        isolated = z0['nodeData/nodeIsIsolated'][...]
        roots = {}
        for tid, start, count in zip(ids, starts, counts):
            if count == 0:
                continue
            indices = np.arange(int(start), int(start+count))
            central = indices[isolated[indices] == 1]
            if len(central) != 1:
                raise ValueError(f'Tree {tid}: expected one isolated z=0 central, found {len(central)}')
            value = float(mass[central[0]])
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'Tree {tid}: invalid root mass')
            roots[int(tid)] = value
        mapping = out.create_group('RootHostMapping')
        mapping.attrs['method'] = 'Unique nodeIsIsolated==1 basicMass at z=0, joined by mergerTreeIndex'
        mapping.attrs['z0_output'] = z0.name
        mapping.create_dataset('mergerTreeIndex', data=np.array(sorted(roots), dtype=np.int64))
        mapping.create_dataset('rootHostMass', data=[roots[k] for k in sorted(roots)])
        mass_attrs = dict(z0['nodeData/basicMass'].attrs)
        mapping['rootHostMass'].attrs.update(mass_attrs)
        report['root_mass_range'] = [min(roots.values()), max(roots.values())]
        report['n_root_hosts'] = len(roots)

        for name, group in outputs.items():
            ids, starts, counts, weights = tree_rows(group)
            missing = [int(t) for t, c in zip(ids, counts) if c and int(t) not in roots]
            if missing:
                raise ValueError(f'{name}: tree IDs absent from z=0 mapping: {missing[:10]}')
            target = out.require_group('Outputs').create_group(name)
            target.attrs.update(group.attrs)
            for key, value in group.items():
                if key != 'nodeData':
                    group.copy(key, target)
            root_mass = np.array([roots.get(int(t), np.nan) for t in ids])
            target.create_dataset('rootHostMass', data=root_mass).attrs.update(mass_attrs)
            nd = group['nodeData']
            dest_nd = target.create_group('nodeData')
            dest_nd.attrs.update(nd.attrs)
            n = len(nd['basicMass'])
            kept, omitted = [], []
            for key, value in nd.items():
                # Keep all scalar galaxy properties and small abundance arrays.
                # Exclude bulky SFHs, spectra and most photometric bands.
                selected = (isinstance(value, h5py.Dataset) and value.ndim >= 1
                            and value.shape[0] == n and
                            (value.ndim == 1 or ('abundance' in key.lower()
                             and value.ndim == 2 and value.shape[1] <= 32)))
                if 'luminosit' in key.lower():
                    selected = selected and any(x in key.lower() for x in
                        ('line', 'halpha', 'balmer', 'sdss', 'johnson', 'buser', 'bessell'))
                if any(x in key.lower() for x in ('starformationhistory', 'spectrum', 'sed:')):
                    selected = False
                if selected:
                    if value.dtype.subdtype is not None or h5py.check_dtype(vlen=value.dtype) is not None:
                        # HDF5 array datatypes have dimensions within each element:
                        # shape (N,) may read as (N, 1). Native HDF5 copy preserves
                        # that representation without h5py assignment broadcasting.
                        nd.copy(key, dest_nd)
                    else:
                        kwargs = dict(compression='gzip', compression_opts=4, shuffle=True) if value.size else {}
                        d = dest_nd.create_dataset(key, shape=value.shape, dtype=value.dtype, **kwargs)
                        for begin in range(0, n, 65536):
                            d[begin:begin+65536] = value[begin:begin+65536]
                        d.attrs.update(value.attrs)
                    kept.append(key)
                else:
                    omitted.append(key)
            report['outputs'][name] = {'n_nodes': n, 'kept': kept, 'omitted': omitted}
        report['weighting'] = ('Use mergerTreeWeight with the zero-based start/count table; '
                               'multiply nodeSubsamplingWeight when present. Do not renormalize after root cuts.')
    report['extracted_sha256'] = sha(dest)
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='Full baseline HDF5')
    parser.add_argument('--extended', type=Path, required=True, help='Full extended-host HDF5')
    parser.add_argument('--output', type=Path, required=True, help='New extraction directory')
    args = parser.parse_args()
    for p in (args.baseline, args.extended):
        if not p.is_file():
            raise FileNotFoundError(f'Full output missing: {p}; inspect recovery files before proceeding')
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for label, source in [('baseline', args.baseline), ('hosts2e10', args.extended)]:
        print(f'Extracting {label}: {source}', flush=True)
        folder = args.output / label
        folder.mkdir()
        reports[label] = extract(source, folder / 'host_coverage.hdf5')
        sidecars = []
        for p in source.parent.iterdir():
            if p.is_file() and p.suffix in ('.xml', '.json', '.md'):
                shutil.copy2(p, folder / p.name)
                sidecars.append({'name': p.name, 'sha256': sha(p)})
        dust = source.parent / 'emission_line_dust'
        if dust.is_dir():
            shutil.copytree(dust, folder / dust.name, ignore=shutil.ignore_patterns('*.hdf5', '*.h5'))
        reports[label]['sidecars'] = sidecars
    # Retain MAP/dust fit metadata for any local observable reconstructions.
    for p in args.baseline.parent.parent.glob('*'):
        if p.is_file() and (p.name.endswith('run_summary.json') or
                            p.name == 'maximum_a_posteriori_model_changes.xml'):
            shutil.copy2(p, args.output / p.name)
    (args.output / 'manifest.json').write_text(json.dumps(reports, indent=2) + '\n')
    shutil.copy2(__file__, args.output / 'extract_map_host_coverage.py')
    archive = args.output.with_suffix('.tar.gz')
    if archive.exists():
        raise FileExistsError(archive)
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(args.output, arcname=args.output.name)
    archive.with_name(archive.name + '.sha256').write_text(f'{sha(archive)}  {archive.name}\n')
    print(f'READY: {archive}', flush=True)


if __name__ == '__main__':
    main()
