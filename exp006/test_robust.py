import unittest
from robust import *


class RobustTests(unittest.TestCase):
    def test_quadratic(self):
        pts=receivers(12)
        p=quadratic(pts)
        x,y=pts[:,:2].T
        np.testing.assert_allclose(p@p,p,atol=1e-12)
        np.testing.assert_allclose(p@(x*y+4*x*x-3*y+1),0,atol=1e-9)
        self.assertGreater(np.linalg.norm(p@(x**3)),1)

    def test_axial_pair(self):
        pts=receivers(12)
        a=[0,0,50,5,25.]
        b=[0,0,80,5,25.]
        ratio=1/(1-response(5,25,TONES)/30**3)
        np.testing.assert_allclose(coupled(pts,[a,b]),predict(pts,[a,b])*ratio,rtol=1e-12)
        np.testing.assert_allclose(coupled(pts,[a,b]),coupled(pts,[b,a]),rtol=1e-12)

    def test_gate(self):
        self.assertAlmostEqual(empty_threshold(np.eye(12)),chi2.ppf(.99,48))
        self.assertAlmostEqual(empty_threshold(quadratic(receivers(12))),chi2.ppf(.99,24))

    def test_single(self):
        pts=receivers(12)
        for i in [0,1]:
            np.testing.assert_allclose(coupled(pts,scene(i)),predict(pts,scene(i)))

    def test_replay(self):
        rows=case(89,True)
        self.assertEqual(len(rows),10)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertLessEqual(b['score'],a['score'])
            self.assertGreaterEqual(b['complete'],a['complete'])
        self.assertEqual(rows[1]['joint'],1)
        self.assertLess(rows[1]['max_error_mm'],.5)


if __name__=='__main__':
    unittest.main()
