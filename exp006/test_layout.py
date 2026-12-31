import unittest
from layout_fit import np, layout, derivative, scenes, R, sphere, fit, CONFIG
from layout import bound
from models import jacobian


class Checks(unittest.TestCase):
    def test_equal_budget(self):
        for name in ['cap','opposed','surround']:
            pts=layout(name,140)
            self.assertEqual(pts.shape,(12,3))
            np.testing.assert_allclose(np.linalg.norm(pts,axis=1),140)

    def test_jacobian(self):
        pts=layout('opposed',70)
        for x in next(scenes(15,1)):
            for m in [25,58]:
                j=jacobian(lambda p:sphere(p,R,m,pts)/np.sqrt(2),x,np.ones(3),1e-3)
                np.testing.assert_allclose(derivative(x,pts,m),j,atol=1e-13,rtol=1e-6)

    def test_bound(self):
        pts=layout('cap',70)
        p=next(scenes(1500,1))
        a=bound(pts,p,(25,58))
        self.assertAlmostEqual(10*a,bound(pts,p,(25,58),1e-6))
        self.assertAlmostEqual(a,bound(pts,p[::-1],(58,25)))

    def test_clean(self):
        pts=layout('opposed',70)
        x=next(scenes(1600,1))
        for metals in CONFIG:
            y=sum((sphere(p,R,m,pts) for p,m in zip(x,metals)),np.zeros((12,2),complex))/np.sqrt(2)
            pred,p,_=fit(y,pts,1e-7,[x.ravel()+.2])
            self.assertEqual(metals,pred)
            if metals:np.testing.assert_allclose(p,x[:len(metals)],atol=1e-4)


if __name__=='__main__':
    unittest.main()
