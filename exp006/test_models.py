import unittest
from models import *
from benchmark import fit, experiment


class Checks(unittest.TestCase):
    def test_coating(self):
        from shellcheck import coated, coating_scan
        p=[5.,35.,10.,0.,25.]
        np.testing.assert_allclose(coated(p,MANY),response(5.,35.,MANY),rtol=1e-10)
        p=[5.,25.,5.,2.,25.]
        np.testing.assert_allclose(coated(p,MANY),response(7.,25.,MANY),rtol=1e-10)
        for r in coating_scan():
            self.assertLessEqual(r["rank"],2*r["tones"])

    def test_sphere(self):
        import cmath
        v=5*cmath.sqrt(2j*np.pi*500*4e-7*np.pi*25)
        exact=(5/62)**3*(3/(v*cmath.tanh(v))-3/v**2-1)
        self.assertAlmostEqual(sphere([0,0,62],5,25,receivers(1),[500])[0,0],exact,14)

    def test_scale_and_gain(self):
        k=np.sqrt(25/58)
        for n in (1,4,16):
            pts=receivers(n)
            a=sphere([0,0,62],5,25,pts,MANY)
            b=sphere([0,0,62*k],5*k,58,pts,MANY)
            c=sphere([0,0,62],5*k,58,pts,MANY)/k**3
            np.testing.assert_allclose(c,a,atol=1e-15)
            if n==1:np.testing.assert_allclose(a,b,atol=1e-15)
            else:self.assertGreater(np.linalg.norm(a-b),1e-6)

    def test_hidden_count(self):
        for layout in ['line','mixed']:
            pts=receivers(8,layout)
            k=2**(1/3)
            pair=sum(sphere([8,y,62],5,50,pts,MANY) for y in (16,-16))
            one=sphere([8,16,62],5*k,50/k**2,pts,MANY)
            diff=np.linalg.norm(pair-one)/np.linalg.norm(one)
            if layout=='line':self.assertLess(diff,1e-12)
            else:self.assertGreater(diff,.1)

    def test_derivative_steps(self):
        for n in [1,2,4,5,8]:
            def ranks(step):
                return {k:v['rank'] for k,v in scenarios(receivers(n),TONES,step)}
            a=ranks(1e-5)
            self.assertEqual(a,ranks(1e-4))
            self.assertEqual(a,ranks(1e-6))
            self.assertLess(a['E_gain'],6)

    def test_tensor(self):
        a=dict(scenarios(receivers(8),TONES))
        self.assertEqual([a['C_tensor_'+str(i)]['rank'] for i in (1,2,3)],[6,10,12])

    def test_noise_free_fit(self):
        p=np.array([7.,-4.,65.,4.2])
        pts=receivers(8)
        y=sphere(p[:3],p[3],25,pts,TONES)/np.sqrt(2)
        model=fit(y+.0002j,pts,TONES,25,[[0.,0.,65.,5.]],True)
        np.testing.assert_allclose(model.x,p,atol=1e-5)

    def test_time(self):
        w=motion(.75,80,50000,'wave')
        self.assertEqual(w['samples'],1048)
        self.assertEqual(w['rank'],5)

    def test_repeatability(self):
        self.assertEqual(experiment(0,True),experiment(0,True))


if __name__=='__main__':
    unittest.main()
