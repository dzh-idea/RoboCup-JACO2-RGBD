"""Independent small numerical fixtures; not neural inference results."""
import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("torch") and importlib.util.find_spec("scipy"):
    import torch
    from robocup_grasp import pointops as ops
else:
    ops = None


@unittest.skipIf(ops is None, "requires torch and scipy")
class PointOperations(unittest.TestCase):
    def test_neighbours_and_cylinder_axes(self):
        cloud = torch.tensor([[[0.,0.,0.], [.02,0.,0.], [0.,.02,0.], [.07,.04,0.]]])
        seed = cloud[:,:1]
        indices = ops.ball_query(seed, cloud, .03, 5)
        self.assertEqual(indices.tolist(), [[[0,1,2,0,0]]])
        i = torch.eye(3).reshape(1,1,9)
        idx = ops.cylinder_query(seed,cloud,i,.01,-.01,.03,3)
        self.assertEqual(idx.tolist(), [[[0,1,0]]])
        r = torch.tensor([0.,-1.,0.,1.,0.,0.,0.,0.,1.]).reshape(1,1,9)
        idx = ops.cylinder_query(seed,cloud,r,.01,-.01,.03,3)
        self.assertEqual(idx.tolist(), [[[0,2,0]]])
        self.assertEqual(ops.furthest_point_sampling(cloud,2).tolist(), [[0,3]])

    def test_interpolation_and_gather(self):
        x = torch.tensor([[[1.,0.,0.],[2.,0.,0.],[4.,0.,0.],[5.,0.,0.]]])
        d2, idx = ops.three_nn(torch.zeros((1,1,3)),x)
        self.assertEqual(d2.tolist(), [[[1.,4.,16.]]])
        y = ops.three_interpolate(x.transpose(1,2), idx, torch.tensor([[[.5,.25,.25]]]))
        np.testing.assert_allclose(y.numpy().ravel(), [2.,0.,0.])
        self.assertEqual(ops.knn(x.transpose(1,2),x[:,:1].transpose(1,2)).item(), 1)

