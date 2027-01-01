import unittest
import numpy as np
from belief_planner import plan, scale_utility


def both(n, v):
    return [0, 1]


class PlannerTest(unittest.TestCase):
    def test_complementary_observations(self):
        law = np.zeros((2,2,2))
        for n in range(2):
            for v in range(2):
                law[n ^ v,n,v] = .25
        args = law, np.eye(2), both, {'N':.05,'V':.15}
        self.assertEqual(plan(*args,horizon=1)['action'], 'STOP')
        self.assertAlmostEqual(plan(*args)['value'], .8)
        self.assertEqual(plan(*args,n=1)['action'], 'V')
        self.assertEqual(plan(*args,n=1,v=1)['stop_candidate'], 0)

    def test_correlated_duplicate(self):
        law = np.zeros((2,2,2))
        law[:,0,0],law[:,1,1] = [.4,.1],[.1,.4]
        args = law, np.eye(2), both, {'N':.05,'V':.15}
        self.assertEqual(plan(*args)['action'], 'N')
        posterior = plan(*args,n=0)
        self.assertEqual(posterior['action'], 'STOP')
        np.testing.assert_allclose(posterior['belief'], [.8,.2])
        self.assertAlmostEqual(plan(*args)['value'], .75)
        with self.assertRaises(ValueError):
            plan(*args,n=1,v=0)

    def test_new_location_and_cost(self):
        law = np.array([[[.4,.0]],[[.0,.6]]])
        def available(n,v):
            return [0,1] if v==1 else [0]
        self.assertEqual(plan(law,np.eye(2),available,{'V':.1})['action'],'V')
        self.assertEqual(plan(law,np.eye(2),available,{'V':.7})['action'],'STOP')
        self.assertEqual(plan(law,np.eye(2),available,{},v=1)['stop_candidate'],1)

    def test_scales(self):
        np.testing.assert_allclose(scale_utility([[1,25,200,750,2500,3000]]),
                                   [[1,.8,.6,.4,.2,0]])
