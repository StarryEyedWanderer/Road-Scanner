import unittest
from size_fit import np, layout, sphere, jac_object, CONFIG, fit, scenes, R
from models import jacobian
from ambiguity import mimic


class Tests(unittest.TestCase):
    def test_gradient(self):
        for d in [70,280]:
            pts=layout('opposed',d)
            for m in [25,58]:
                for r in [2.1,R,8.9]:
                    x=np.array([10.,-7,1,r])
                    ref=jacobian(lambda q:sphere(q[:3],q[3],m,pts)/np.sqrt(2),x,np.ones(4),1e-4)
                    np.testing.assert_allclose(jac_object(x,m,pts),ref,atol=1e-13,rtol=1e-5)

    def test_clean(self):
        pts=layout('opposed',70)
        q=np.column_stack([next(scenes(26005,1)),[3.7,6.1]])
        for metals in CONFIG:
            y=sum((sphere(p[:3],p[3],m,pts) for p,m in zip(q,metals)),np.zeros((12,2),complex))/np.sqrt(2)
            pred,p,_=fit(y,pts,1e-7,[q.ravel()+.1])
            self.assertEqual(metals,pred)
            if metals:np.testing.assert_allclose(p,q[:len(metals)],atol=1e-4)

    def test_alternative(self):
        pts=layout('opposed',280)
        x=next(scenes(26003,1))
        fixed=mimic(pts,x,(25,25),False)
        free=mimic(pts,x,(25,25),True)
        self.assertLess(free[0],fixed[0])
        self.assertGreater(free[2],R)


if __name__=='__main__':
    unittest.main()
