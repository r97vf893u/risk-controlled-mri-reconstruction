"""Training loss, weight updates, checkpoints, and the saved gate."""
import json
from types import SimpleNamespace

import pytest
import torch

import pipeline
import train
from data_processing import zero_filled
from metrics import ssim
from pipeline import data_record, matching_state


class Gain(torch.nn.Module):
    """Zero-filled image scaled by one weight."""

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, kspace, mask):
        return self.gain * zero_filled(kspace), None


@pytest.fixture
def batch():
    kspace = torch.randn(2, 4, 16, 16, dtype=torch.complex64, generator=torch.Generator().manual_seed(0))
    image = zero_filled(kspace)
    return {"masked_kspace": kspace, "mask": torch.ones(2, 16), "full": image, "target": image}


def test_reconstruction_loss_known_value(batch):
    target = batch["target"] / batch["target"].amax(dim=(-2, -1), keepdim=True)
    expected = 0.5 * target.mean() + 0.5 * (1 - ssim(0.5 * target, target).mean())
    loss = train.reconstruction_loss(Gain(), batch, torch.device("cpu"))
    assert loss.item() == pytest.approx(expected.item(), rel=1e-4)


def test_only_training_updates_weights(batch):
    model = Gain()
    train.epoch_loss(model, [batch], torch.device("cpu"))
    assert model.gain.item() == 0.5
    train.epoch_loss(model, [batch], torch.device("cpu"), torch.optim.SGD(model.parameters(), lr=0.1))
    assert model.gain.item() > 0.5


@pytest.mark.parametrize("losses, expected", [([1.0, 4.0], 2.0), ([1.0, float("nan")], None)])
def test_epoch_loss_weights_slices_and_rejects_nan(monkeypatch, losses, expected):
    monkeypatch.setattr(train, "reconstruction_loss", lambda model, batch, device: batch["loss"])
    batches = [{"mask": torch.ones(size, 8), "loss": torch.tensor(loss)} for size, loss in zip((4, 2), losses)]
    arguments = torch.nn.Identity(), batches, torch.device("cpu")
    if expected is None:
        with pytest.raises(FloatingPointError):
            train.epoch_loss(*arguments)
    else:
        assert train.epoch_loss(*arguments) == pytest.approx(expected)


def test_newest_checkpoint_sorts_last_without_partials(tmp_path):
    for epoch in (10, 2, 9):
        train.save_atomic({"epoch": epoch}, tmp_path / f"epoch_{epoch:03d}.pt")
    assert torch.load(train.epoch_checkpoints(tmp_path)[-1], weights_only=True) == {"epoch": 10}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("change", [{"subjects": ("a", "b", "c")}, {"acceleration": 8}], ids=["patients", "settings"])
def test_checkpoint_refused_after_data_change(tmp_path, change):
    dataset = SimpleNamespace(subjects=("a", "b"), acceleration=4, center_fraction=0.08)
    path = tmp_path / "best.pt"
    train.save_atomic({"data": data_record(dataset)}, path)
    assert matching_state(path, dataset, "cpu")["data"]["subjects"] == ["a", "b"]
    vars(dataset).update(change)
    with pytest.raises(ValueError):
        matching_state(path, dataset, "cpu")


def test_gate_refused_for_another_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "GATE_PATH", tmp_path / "gate.json")
    pipeline.GATE_PATH.write_text(json.dumps({"monitor_loss": 0.1}))
    assert pipeline.fitted_gate(0.1) == {"monitor_loss": 0.1}
    with pytest.raises(ValueError):
        pipeline.fitted_gate(0.2)
