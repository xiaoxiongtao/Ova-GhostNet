"""Model smoke tests (skipped when PyTorch is unavailable)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ovaghostnet.models.ghostnet import GhostNet
from ovaghostnet.models.ova_ghostnet import OvaGhostNet
from ovaghostnet.models.registry import build_model, count_parameters


def _forward(model, classes=2):
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, classes)


@pytest.mark.parametrize("num_classes", [2, 5])
def test_ghostnet_forward(num_classes):
    _forward(GhostNet(num_classes=num_classes), num_classes)


@pytest.mark.parametrize("weighting", ["dynamic", "static", "uniform"])
def test_ar_ghost_variants(weighting):
    model = OvaGhostNet(
        num_classes=2, use_ar=True, ar_weighting=weighting, use_cslf=False
    )
    _forward(model)
    assert len(list(model.ar_modules)) == 2


def test_full_model_forward_and_features():
    model = OvaGhostNet(num_classes=5, use_ar=True, use_cslf=True)
    model.eval()
    with torch.no_grad():
        logits, features = model(torch.randn(1, 3, 224, 224), return_features=True)
    assert logits.shape == (1, 5)
    assert set(features) == {1, 2, 3, 4, 5}
    assert features[3].shape[1] == 40
    assert features[5].shape[1] == 80
    assert model.cslf.dim == 24


def test_baseline_equivalence_without_modules():
    baseline = GhostNet(num_classes=5)
    disabled = OvaGhostNet(num_classes=5, use_ar=False, use_cslf=False)
    assert count_parameters(baseline) == count_parameters(disabled)


def test_module_parameters_increase():
    baseline = GhostNet(num_classes=2)
    full = OvaGhostNet(num_classes=2, use_ar=True, use_cslf=True)
    assert count_parameters(full) > count_parameters(baseline)
    # The full model should remain lightweight relative to a ResNet-18.
    resnet = build_model({"name": "resnet18", "pretrained": False}, num_classes=2)
    assert count_parameters(full) < count_parameters(resnet)


def test_ar_handles_uneven_channel_split():
    from ovaghostnet.models.ar_ghost import ARGhostBottleneck

    model = ARGhostBottleneck(16, 100, 32, stride=2, weighting="dynamic")
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(1, 16, 32, 32))
    assert output.shape == (1, 32, 16, 16)


def test_gradients_flow_to_both_modules():
    model = OvaGhostNet(num_classes=2, use_ar=True, use_cslf=True)
    model.train()
    logits = model(torch.randn(1, 3, 224, 224))
    logits.sum().backward()
    ar_module = next(module for _, module in model.ar_modules)
    assert ar_module.ghost_expand.primary_conv[0].weight.grad is not None
    assert model.cslf.proj_deep[0].weight.grad is not None
