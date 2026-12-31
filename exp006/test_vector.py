import unittest
from readout import MODES, np, solve, field, grad, layout
from vector import TONES
from models import jacobian, sphere


class Checks(unittest.TestCase):
    def setUp(self):
        self.pts=layout('opposed',280)
        self.x=np.array([10.,-7,1,10.1])

    def test_gradient(self):
        for mode in MODES:
            for m in [25,58]:
                ref=jacobian(lambda q:field(q,m,self.pts,mode),self.x,np.ones(4),1e-4)
                np.testing.assert_allclose(grad(self.x,m,self.pts,mode),ref,atol=1e-13,rtol=1e-5)

    def test_channels(self):
        a,s,v=[field(self.x,25,self.pts,m) for m in MODES]
        np.testing.assert_allclose(a,v[:,2:,:])
        np.testing.assert_allclose(a[:,0,:],sphere(self.x[:3],self.x[3],25,self.pts,TONES)/np.sqrt(2))
        np.testing.assert_allclose(s*np.sqrt(3),v)

    def test_clean(self):
        for mode in MODES:
            y=field(self.x,58,self.pts,mode)
            p,x,_,b=solve(y,self.pts,1e-7,[np.r_[self.x+.5,15,12,0,4]],mode)
            self.assertEqual(p,(58,))
            self.assertEqual(b,p)
            np.testing.assert_allclose(x[0],self.x,atol=1e-4)


if __name__=='__main__':
    unittest.main()
