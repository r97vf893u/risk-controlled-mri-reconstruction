"""Reconstruction network structure and residual."""
import pytest
import torch

from data_processing import rss, zero_filled
from reconstructor import Reconstructor, SensitivityNet, VarNetBlock, as_channels, as_complex


@pytest.fixture
def sample():
    torch.manual_seed(0)
    mask = (torch.rand(2, 32) > 0.5).float()
    mask[:, 14:18] = 1.0
    return torch.randn(2, 4, 32, 32, dtype=torch.complex64) * mask.view(2, 1, 1, -1), mask


def test_channel_round_trip(sample):
    assert torch.equal(as_complex(as_channels(sample[0])), sample[0])


def test_sensitivity_maps_have_unit_energy(sample):
    maps = SensitivityNet(2, 2)(sample[0], 0.08)
    assert torch.allclose(rss(maps), torch.ones(2, 32, 32), atol=1e-4)


def test_without_cascades_returns_input(sample):
    image, residual = Reconstructor(cascades=0, sens_chans=2, depth=2)(*sample)
    assert torch.allclose(image, zero_filled(sample[0]))
    assert residual.tolist() == [0.0, 0.0]


def test_residual_is_mean_gap_on_measured_lines(sample):
    class Shift(torch.nn.Module):
        def forward(self, kspace, measured, mask, maps):
            return kspace + 3.0

    model = Reconstructor(cascades=1, chans=2, sens_chans=2, depth=2)
    model.blocks = torch.nn.ModuleList([Shift()])
    assert model(*sample)[1].tolist() == pytest.approx([3.0, 3.0], rel=1e-4)


def test_cascade_restores_measured_lines(sample):
    class Zero(torch.nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    measured, view = sample[0], sample[1].view(2, 1, 1, -1)
    block, kspace = VarNetBlock(2, 2), torch.randn_like(measured)
    block.refine = Zero()
    expected = torch.where(view.bool(), measured, kspace)
    assert torch.allclose(block(kspace, measured, view, torch.ones_like(measured)), expected, atol=1e-5)


def test_cascade_subtracts_refinement(sample):
    kspace, maps = torch.randn_like(sample[0]), torch.zeros_like(sample[0])
    maps[:, 0] = 1.0
    block = VarNetBlock(2, 2)
    block.refine = torch.nn.Identity()
    updated = block(kspace, kspace, torch.ones(2, 1, 1, 32), maps)
    assert torch.allclose(updated[:, 0], torch.zeros_like(updated[:, 0]), atol=1e-5)
    assert torch.allclose(updated[:, 1:], kspace[:, 1:], atol=1e-5)


def test_every_parameter_receives_finite_gradient(sample):
    model = Reconstructor(cascades=2, chans=2, sens_chans=2, depth=2)
    model(*sample)[0].sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
