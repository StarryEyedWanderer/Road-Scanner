import unittest
from twins import BANDS, np, sphere, layout, gradient, solve, volumes
from models import jacobian
from capcheck import larger


class Checks(unittest.TestCase):
    def test_gradient(self):
        pts=layout('opposed',280)
        for tones in BANDS:
            for m in [25,58]:
                x=np.array([10.,-7,1,10.1])
                ref=jacobian(lambda q:sphere(q[:3],q[3],m,pts,tones)/np.sqrt(2),x,np.ones(4),1e-4)
                np.testing.assert_allclose(gradient(x,m,pts,tones),ref,atol=1e-13,rtol=1e-5)

    def test_equal_volume(self):
        for r in (6,8):
            self.assertAlmostEqual(volumes([25,58],[r,r]).sum(),
                                   volumes([25],[r*2**(1/3)]).sum())

    def test_large_single(self):
        pts=layout('opposed',280)
        for tones in BANDS:
            x=np.array([2.,-3,4,10.1])
            y=sphere(x[:3],x[3],58,pts,tones)/np.sqrt(2)
            pred,p,_=solve(y,pts,1e-7,[np.r_[x+.5,15,12,0,4]],tones)
            self.assertEqual(pred,(58,))
            np.testing.assert_allclose(p[0],x,atol=1e-4)
            if tones==(500,5000):
                np.testing.assert_allclose(larger(y,pts,1e-7,58)[1],x,atol=1e-4)


if __name__=='__main__':
    unittest.main()
