import unittest
from triage import *
class TestLab(unittest.TestCase):
    def test_sigmoid_extremes(self):
        self.assertEqual(sigmoid(-1000),0)
        self.assertEqual(sigmoid(1000),1)
        self.assertEqual(sigmoid(0),.5)
    def test_gradient(self):
        X=[[.4,.7],[.1,.9],[.8,.1]]
        y=[1,0,1]
        w=[.3,-.5]; b=.2
        _,dw,db=objective_gradient(X,y,w,b)
        eps=1e-6
        for i,g in enumerate(dw):
            a,c=w.copy(),w.copy()
            a[i]+=eps;c[i]-=eps
            self.assertAlmostEqual(g,(objective_gradient(X,y,a,b)[0]-objective_gradient(X,y,c,b)[0])/(2*eps),places=6)
        self.assertAlmostEqual(db,(objective_gradient(X,y,w,b+eps)[0]-objective_gradient(X,y,w,b-eps)[0])/(2*eps),places=6)
    def test_no_leakage(self):
        vec=Tfidf().fit(["known token","known token"])
        self.assertEqual(vec.transform(["unknown"]),[[0,0]])
        groups=dataset()
        flat=[t for group in groups for t,_ in group]
        self.assertEqual(len(flat),len(set(flat)))
    def test_confusion(self):
        m=metrics([1,0,1,0],[.8,.8,.1,.1])
        self.assertEqual([m[k] for k in ("tp","tn","fp","fn")],[1,1,1,1])
        self.assertEqual(m["f1"],.5)
    def test_experiment(self):
        report,*_=experiment()
        self.assertLess(report["training_loss_end"],report["training_loss_start"])
        self.assertLess(report["test_default"]["log_loss"],report["test_baseline"]["log_loss"])
        self.assertEqual(sum(report["test_tuned"][k] for k in ("tp","tn","fp","fn")),60)
if __name__=="__main__":
    unittest.main()
