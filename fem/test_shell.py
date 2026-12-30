import unittest
from scipy.integrate import solve_ivp
from shell import *


class ClosedShell(unittest.TestCase):
    def test_uniform_dipole_mode(self):
        for f in TONES:
            for s in ('C110','6061'):
                u=A*np.sqrt(2j*np.pi*f*MU0*SIG[s])
                expected=(A/B)**3*(3/u/np.tanh(u)-3/u**2-1)
                self.assertAlmostEqual(reflection(f,s,0.,1)[0],expected,12)

    def test_radial_ode(self):
        # Independently integrate y=r*R'/R through all three regions.
        for l in (1,2,5):
            for f in TONES:
                for s in SIG:
                    y=complex(l)
                    for a,b,sigma in [(1e-8,A,SIG[s]),(A,INNER,0.),(INNER,B,W)]:
                        def deriv(r,v):
                            return (l*(l+1)-v-v*v+2j*np.pi*f*MU0*sigma*r*r)/r
                        sol=solve_ivp(deriv,(a,b),[y],first_step=a/10,rtol=1e-10,atol=1e-12,method='DOP853')
                        self.assertTrue(sol.success)
                        y=sol.y[0,-1]
                    self.assertAlmostEqual((l-y)/(l+1+y),reflection(f,s,W,l)[-1],9)

    def test_truncation(self):
        for a,b in zip(run(48),run(64)):
            for key in ('contrast','projected_margin','bare'):
                self.assertLess(abs(a[key]/b[key]-1),1e-5)

    def test_empty(self):
        self.assertEqual(field(500,'empty',0,.05),0.)


if __name__=='__main__':
    unittest.main()
