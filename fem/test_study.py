"""Check reporting for the full design without running its large solves."""
import contextlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import study
import model as m


class Reporting(unittest.TestCase):
    def test_resumed_grid(self):
        def mock(mesh,f,sample,wall,source,reg):
            data={g:complex(m.MATERIAL[sample]*1e-8+wall*1e-8,g) for g in m.GAPS}
            if source=='uniform':
                data={g:m.exact(f,m.MATERIAL[sample],g+.012) for g in m.GAPS}
            return data,dict(dofs=100,elements=50,residual=0.,seconds=0.)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(m,'solve',side_effect=mock) as solve, patch.object(
                    sys,'argv',['study.py','full','--out',temp]),patch.object(
                    m,'mesh_for',return_value=m.mesh_for(0,False)):
                study.main()
                self.assertEqual(solve.call_count,66)
                study.main()
                self.assertEqual(solve.call_count,66)
            with zipfile.ZipFile(Path(temp)/'fem-results.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.read('fields.csv').splitlines()),331)
                self.assertEqual(z.read('REPORT.md').count(b'within screening tolerances'),2)


if __name__=='__main__':
    unittest.main()
