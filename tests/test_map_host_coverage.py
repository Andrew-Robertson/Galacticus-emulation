import importlib.util
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np

spec = importlib.util.spec_from_file_location('coverage_extract',
    Path(__file__).resolve().parents[1] / 'scripts/extract_map_host_coverage.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExtractionTest(unittest.TestCase):
    def make_input(self, path):
        with h5py.File(path, 'w') as f:
            f.attrs['statusCompletion'] = 0
            f.create_group('analyses').create_dataset('test', data=[2.])
            for name, a, ids, mass, isolated in [
                ('Output19', 1., [20, 10], [2e11, 1e9, 3e10], [1, 0, 1]),
                ('Output2', .5, [10, 20], [1e10, 2e10, 3e9], [1, 1, 0]),
            ]:
                g = f.create_group('Outputs/' + name)
                g.attrs['outputExpansionFactor'] = a
                counts = [2, 1] if a == 1 else [1, 2]
                for key, values in [
                    ('mergerTreeIndex', ids), ('mergerTreeCount', counts),
                    ('mergerTreeStartIndex', [0, counts[0]]), ('mergerTreeWeight', [0.1, 0.2]),
                ]:
                    g.create_dataset(key, data=values)
                nd = g.create_group('nodeData')
                nd.create_dataset('basicMass', data=mass)
                nd.create_dataset('nodeIsIsolated', data=isolated)
                nd.create_dataset('diskMassStellar', data=[1., 2., 3.])
                nd.create_dataset('diskStarFormationHistory', data=np.ones((3, 50)))

    def test_mapping_is_joined_by_tree_id_not_row_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'in.hdf5', Path(tmp)/'out.hdf5'
            self.make_input(src)
            module.extract(src, dst)
            with h5py.File(dst) as f:
                np.testing.assert_array_equal(f['Outputs/Output2/rootHostMass'][:], [3e10, 2e11])
                np.testing.assert_array_equal(f['Outputs/Output2/mergerTreeWeight'][:], [.1, .2])
                self.assertNotIn('diskStarFormationHistory', f['Outputs/Output2/nodeData'])
                self.assertIn('diskMassStellar', f['Outputs/Output2/nodeData'])

    def test_ambiguous_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'in.hdf5', Path(tmp)/'out.hdf5'
            self.make_input(src)
            with h5py.File(src, 'a') as f:
                f['Outputs/Output19/nodeData/nodeIsIsolated'][1] = 1
            with self.assertRaisesRegex(ValueError, 'expected one isolated'):
                module.extract(src, dst)


if __name__ == '__main__':
    unittest.main()
