import unittest
from background import np,projector,estimate,run_seed,summarize
from models import receivers,sphere,TONES


class Correction(unittest.TestCase):
    def test_projection(self):
        for n in (8,12):
            pts=receivers(n)
            for method in ('x','plane'):
                P=projector(pts,method)
                np.testing.assert_allclose(P@P,P,atol=1e-12)
                np.testing.assert_allclose(P,P.T,atol=1e-12)
                x,y=pts[:,:2].T
                v=x if method=='x' else 1+x+3j*y
                np.testing.assert_allclose(P@v,0,atol=1e-12)
                self.assertGreater(np.linalg.norm(P@(x*x-y*y)),1)

    def test_fit(self):
        pts=receivers(12)
        expected=np.array([7.,-4.,65.,4.2])
        b=sphere(expected[:3],expected[3],25.,pts,TONES)/np.sqrt(2)
        b+=1e-5*(1+pts[:,0,None]+.3j*pts[:,1,None])
        metal,q,failed=estimate(b,pts,projector(pts,'plane'),[[0.,0.,65.,5.]])
        self.assertEqual(metal,25.)
        self.assertFalse(failed)
        np.testing.assert_allclose(q,expected,atol=1e-5)

    def test_full_seed(self):
        rows=run_seed(0,False)
        self.assertEqual(len(rows),64)
        by_key={(r['points'],r['sigma'],r['method'],r['background']):r for r in rows}
        for n in (8,12):
            for sigma in (1e-7,1e-6):
                for method in ('x','plane','blank'):
                    a,b=[by_key[n,sigma,method,k] for k in ('clean','old')]
                    self.assertAlmostEqual(a['position_mm'],b['position_mm'],4)
        self.assertEqual(len(list(summarize(rows))),64)


if __name__=='__main__':
    unittest.main()
