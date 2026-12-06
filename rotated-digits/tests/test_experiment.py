import copy
import unittest
import numpy as np
import torch
from peft.models import MLP, AdaptedMLP, ResidualAdapter, counts
from peft.data import transform
from peft.train import fit, state_hash


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_identity_and_counts(self):
        base = MLP()
        adapted = AdaptedMLP(base)
        x = torch.randn(20, 64)
        torch.testing.assert_close(base(x), adapted(x), rtol=0, atol=0)
        self.assertEqual(counts(base), {'total': 4810, 'trainable': 4810})
        self.assertEqual(counts(adapted), {'total': 5390, 'trainable': 580})

    def test_training_freezes_base_but_updates_adapter(self):
        model = AdaptedMLP(MLP())
        original = state_hash(model.base)
        adapter_before = state_hash(model.adapter)
        data = (torch.rand(40,64), torch.arange(40) % 10)
        fit(model, data, data, 4, 10, 0.01, 7)
        self.assertEqual(original, state_hash(model.base))
        self.assertNotEqual(adapter_before, state_hash(model.adapter))
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        self.assertIsNotNone(model.adapter.down.weight.grad)

    def test_gradient_reaches_down_projection_with_active_relu(self):
        adapter = ResidualAdapter()
        # At initialization up=0 intentionally blocks down's gradient. After up
        # moves, active hidden units must allow gradients into down as well.
        with torch.no_grad():
            adapter.down.weight.fill_(0.02)
            adapter.down.bias.fill_(0.1)
            adapter.up.weight.fill_(0.01)
        adapter(torch.ones(3,64)).square().mean().backward()
        self.assertGreater(adapter.down.weight.grad.abs().sum().item(), 0)

    def test_reproducible_training_order_and_model(self):
        base = MLP()
        second = copy.deepcopy(base)
        data = (torch.rand(35,64), torch.arange(35) % 10)
        first_run = fit(base,data,data,2,8,0.001,9)
        second_run = fit(second,data,data,2,8,0.001,9)
        self.assertEqual(first_run['batch_order_sha256'],second_run['batch_order_sha256'])
        self.assertEqual(state_hash(base),state_hash(second))

    def test_rotation_shape_range_and_identity(self):
        x = np.random.default_rng(7).random((12,64),dtype=np.float32)
        np.testing.assert_allclose(transform(x,0),x)
        rotated = transform(x,15)
        self.assertEqual(rotated.shape,x.shape)
        self.assertGreaterEqual(rotated.min(),0)
        self.assertLessEqual(rotated.max(),1)
        self.assertFalse(np.allclose(rotated,x))

    def test_invalid_bottleneck(self):
        for r in [0,64,65]:
            with self.assertRaises(ValueError):
                ResidualAdapter(64,r)


if __name__ == '__main__':
    unittest.main()
