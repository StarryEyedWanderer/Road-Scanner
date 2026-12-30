import unittest
import numpy as np
import physics as ph
import bench


class TestModels(unittest.TestCase):
    def test_flux(self):
        a,p=ph.counts(.75)
        self.assertAlmostEqual(a,.10485639,7)
        self.assertAlmostEqual(p,.09954617,7)
        self.assertLess(ph.counts(2.)[1],.25)

    def test_skin(self):
        self.assertAlmostEqual(ph.skin(500)/ph.skin(5000),np.sqrt(10))

    def test_empty_layer(self):
        p=np.array([.03,.3,1.])
        np.testing.assert_allclose(ph.transmission(500,p,0),1)
        np.testing.assert_allclose(ph.transmission(500,p,.002,0),np.exp(-2*np.pi*.002/p))

    def test_slab_boundary_conditions(self):
        # Independent linear solve for reflection, two interior waves, transmission.
        k=2*np.pi/.3
        mu=10
        q=np.sqrt(k*k+2j*np.pi*500*ph.MU0*mu*6e6)
        b=np.exp(-q*.002)
        a=q/(mu*k)
        system=[[1,-1,-b,0],[1,a,-a*b,0],[0,b,1,-1],[0,-a*b,a,1]]
        val=np.linalg.solve(system,[-1,1,0,0])[-1]
        self.assertAlmostEqual(val,ph.transmission(500,.3,.002,6e6,mu))

    def test_static_two_tone(self):
        _,amplitude,leak=ph.lockin(.75,np.inf)
        self.assertAlmostEqual(amplitude,1.)
        self.assertLess(leak,1e-12)

    def test_channels(self):
        sample=bench.generate(1,200,.05,0,.03)
        for arm in bench.CHANNELS:
            x,z,r,y=bench.observe(sample,arm)
            self.assertEqual(x.shape,z.shape)
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(y.sum(),100)
        low=bench.observe(sample,'low')[0]
        both=bench.observe(sample,'dual_extra')[0]
        np.testing.assert_allclose(low,both[:,:low.shape[1]])

    def test_null(self):
        a=bench.generate(1,200,.05,0,.03)
        b=bench.generate(1,200,.05,0,.03,null=True)
        for x,y in zip(a[1:],b[1:]):
            np.testing.assert_equal(x,y)
        np.testing.assert_equal(a[0][a[-1]==0],b[0][a[-1]==0])
        self.assertGreater(np.linalg.norm(a[0]-b[0]),0)

    def test_oracle_translation(self):
        from location import locate
        rows=list(locate(9,250,.05,0.))
        for r in rows:
            if r['method']=='oracle_grid':
                self.assertLess(r['p95_mm'],.501)
