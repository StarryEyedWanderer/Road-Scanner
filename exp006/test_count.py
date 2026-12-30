import unittest
from count import scene,evaluate,predict,candidates,np,receivers,run,summarize


class Counting(unittest.TestCase):
    def test_design(self):
        for i in range(120):
            a=scene(i)
            self.assertEqual(len(a),i%3)
            if len(a)==2:self.assertGreaterEqual(np.linalg.norm(np.subtract(a[0][:3],a[1][:3])),30)

    def test_permutation(self):
        a=scene(2)
        self.assertEqual(evaluate(a,a[::-1]),(0.,True))
        self.assertEqual(evaluate(a,a[:1]),(None,False))
        self.assertEqual(evaluate([],[]),(None,True))

    def test_exact(self):
        pts=receivers(12)
        pair=[[-16,0,60,5,25.],[16,0,55,4,58.]]
        for n in range(3):
            obs=predict(pts,pair[:n])
            fits=list(candidates(obs,pts,np.eye(12),1e-7,[pair[0][:4]+pair[1][:4]]))
            self.assertEqual(len(fits),6)
            self.assertEqual(evaluate(pair[:n],min(fits,key=lambda f:f[0])[1]),(None if n==0 else 0.,True))

    def test_full_seed(self):
        rows=run(2,False)
        self.assertEqual(len(rows),6)
        for s in summarize(rows):
            self.assertEqual(sum(s['pred_'+str(i)] for i in range(3)),1)


if __name__=='__main__':
    unittest.main()
