import unittest
from scale import decision, volumes, np, CONFIG


class Checks(unittest.TestCase):
    def test_volume(self):
        np.testing.assert_allclose(volumes([25,25,58],[1,2,3]),np.array([9,27])*4*np.pi/3)
        np.testing.assert_array_equal(volumes([],[]),[0,0])

    def test_penalty(self):
        scores=[100.,40.,80.,50.,70.,None]
        self.assertEqual([decision(scores,w) for w in (1,.5,0)],[1,1,3])

    def test_missing(self):
        self.assertEqual(decision([90.,None,None,70.,None,50.],1),5)

    def test_nested(self):
        rng=np.random.default_rng(19)
        for s in rng.uniform(0,100,(100,6)):
            n=[len(CONFIG[decision(s,w)]) for w in (1,.5,0)]
            self.assertEqual(n,sorted(n))


if __name__=='__main__':
    unittest.main()
