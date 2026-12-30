import unittest
from scipy.integrate import quad
from scipy.special import eval_legendre
from limits import contrast, loop, spatial, hollow, sensor, np, MU0, SIG
from shell import field, W, B


class Limits(unittest.TestCase):
    def test_point_limit(self):
        for f in (500,5000):
            for d in (.05,.25,1.):
                old=field(f,'C110',W,d-B,True)-field(f,'6061',W,d-B,True)
                self.assertLess(abs(contrast(d,0.,0.,f)/old-1),1e-8)

    def test_disk_average_by_quadrature(self):
        # Axial component of irregular solid harmonics averaged over a disk.
        for l in (1,2,3,5,10):
            for r in (.1,.8,2.):
                def integrand(x):
                    c=1/np.hypot(1,x)
                    return 2*x*c**(l+2)*eval_legendre(l+1,c)/r**2
                self.assertAlmostEqual(loop(1,r,l),quad(integrand,0,r)[0],11)

    def test_solid_limit(self):
        a=.01
        for f in (500,5000):
            s=SIG['6061']
            z=a*np.sqrt(2j*np.pi*f*MU0*s)
            self.assertAlmostEqual(hollow(a,0,f,s),.001*(3/z/np.tanh(z)-3/z**2-1),11)
            self.assertLess(abs(hollow(a,.999999*a,f,s)),1e-6)

    def test_shape(self):
        for cross in (True,False):
            self.assertLess(spatial(.25,0,cross=cross)['fitted_depth'],1e-12)
            a=spatial(.25,.05,cross=cross)
            self.assertLess(a['fitted_depth'],a['known_depth'])

    def test_noise_integral(self):
        r=next(sensor())
        t=r['ms']/1000
        x=np.linspace(0,t,50001)
        phase=2*np.pi*r['hz']*x
        design=np.stack([np.sin(phase),np.cos(phase)])
        design[:,[0,-1]]/=np.sqrt(2)
        gram=(design@design.T)*t/(len(x)-1)
        est=r['white_ft_sqrt_hz']/np.sqrt(2*np.linalg.eigvalsh(gram)[0])
        self.assertAlmostEqual(est,r['worst_quadrature_rms_ft'],5)


if __name__=='__main__':
    unittest.main()
