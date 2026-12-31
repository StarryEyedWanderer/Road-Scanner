import unittest
from paircheck import np, basis, kernel, PTS, train_pair, check, axis
from blind import FOLDS


class Checks(unittest.TestCase):
    def setUp(self):
        self.c=np.array([[0,0,62],[12,-9,48],[-14,8,76],[9,15,88]],float)

    def test_gradient(self):
        x=self.c[1]
        h=1e-4
        d=[(kernel(x-e,PTS)-kernel(x+e,PTS))/(2*h) for e in np.eye(3)*h]
        target=np.column_stack([d[0][:,0],d[1][:,1],d[0][:,1],d[0][:,2],d[1][:,2]])
        np.testing.assert_allclose(basis(x)[:,3:],target,atol=1e-15)

    def test_holdout(self):
        for fold in FOLDS:
            v=np.stack([axis(x)*np.array([2j,4.]) for x in self.c])
            v[list(fold)]=np.nan
            _,q=train_pair({'sample':v},self.c,fold)
            for i in fold:
                np.testing.assert_allclose(basis(self.c[i])@q['sample'],
                                           axis(self.c[i])*np.array([2j,4.]),atol=1e-17)

    def test_recover(self):
        pos=self.c[[0,3]]
        amps=[np.array([[1j,2]]),np.array([[2j,3]])]
        y=sum(axis(p)*a for p,a in zip(pos,amps))
        e,score=check(y,1e-7,axis,amps,pos+.1)
        self.assertAlmostEqual(e,np.sqrt(.03),places=6)
        self.assertAlmostEqual(score,6*np.log(48),places=7)


if __name__=='__main__':
    unittest.main()
