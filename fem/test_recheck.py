import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import os
import zipfile
import recheck as r


class Recheck(unittest.TestCase):
    def test_full_grid_and_restart(self):
        def fixture(mesh,f,sample,wall,source,reg):
            # Purely imaginary plate drift, real class contrast.
            field=complex(r.m.MATERIAL[sample]/1e6,wall/1e6)
            return {g:field for g in r.m.GAPS},dict(residual=0.,seconds=0.)
        old=os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, patch.object(r.m,'solve',side_effect=fixture) as solve, patch.object(r.m,'mesh_for'):
            try:
                os.chdir(tmp)
                r.main()
                r.main()
                self.assertEqual(solve.call_count,40)
                with zipfile.ZipFile('results/fem-recheck/recheck.zip') as z:
                    data=list(r.csv.DictReader(z.read('margins.csv').decode().splitlines()))
                    self.assertEqual(len(data),30)
                    for line in data:
                        self.assertAlmostEqual(float(line['projected_margin']),16.5)
                        self.assertAlmostEqual(float(line['mesh_change']),0.)
            finally:
                os.chdir(old)


if __name__=='__main__':
    unittest.main()
