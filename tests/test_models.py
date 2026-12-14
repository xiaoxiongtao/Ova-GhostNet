"""Model smoke tests (skipped when PyTorch is unavailable)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ovaghostnet.models.ghostnet import GhostNet  # noqa: E402
from ovaghostnet.models.ova_ghostnet import OvaGhostNet  # noqa: E402
from ovaghostnet.models.registry import build_model, count_parameters  # noqa: E402


def _forward(model, classes=2, input_size=224):
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, input_size, input_size))
    assert output.shape == (2, classes)


@pytest.mark.parametrize("num_classes", [2, 5])
def test_ghostnet_forward(num_classes):
    _forward(GhostNet(num_classes=num_classes), num_classes)


def test_cslf_model_forward_and_features():
    model = OvaGhostNet(num_classes=5, use_cslf=True)
    model.eval()
    with torch.no_grad():
        logits, features = model(torch.randn(1, 3, 224, 224), return_features=True)
    assert logits.shape == (1, 5)
    assert set(features) == {1, 2, 3, 4, 5}
    assert features[3].shape[1] == 40
    assert features[5].shape[1] == 80
    assert model.cslf.dim == 24


def test_baseline_equivalence_without_cslf():
    baseline = GhostNet(num_classes=5)
    disabled = OvaGhostNet(num_classes=5, use_cslf=False)
    assert count_parameters(baseline) == count_parameters(disabled)


def test_cslf_parameters_increase():
    baseline = GhostNet(num_classes=2)
    with_cslf = OvaGhostNet(num_classes=2, use_cslf=True)
    assert count_parameters(with_cslf) > count_parameters(baseline)
    # The full model should remain lightweight relative to a ResNet-18.
    resnet = build_model({"name": "resnet18", "pretrained": False}, num_classes=2)
    assert count_parameters(with_cslf) < count_parameters(resnet)


def test_gradients_flow_to_cslf():
    model = OvaGhostNet(num_classes=2, use_cslf=True)
    model.train()
    logits = model(torch.randn(1, 3, 224, 224))
    logits.sum().backward()
    assert model.cslf.proj_deep[0].weight.grad is not None


def test_reference_parameter_counts():
    """width_mult=1.0 must reproduce the published reference counts exactly."""
    assert count_parameters(GhostNet(num_classes=5)) == 57_957
    assert count_parameters(GhostNet(num_classes=2)) == 57_714
    assert count_parameters(OvaGhostNet(num_classes=5, use_cslf=True)) == 62_155
    assert count_parameters(OvaGhostNet(num_classes=2, use_cslf=True)) == 62_080


@pytest.mark.parametrize("width", [0.875, 0.75])
def test_width_mult_reduces_parameters(width):
    baseline = count_parameters(GhostNet(num_classes=5))
    lite = OvaGhostNet(num_classes=5, use_cslf=True, width_mult=width)
    assert count_parameters(lite) < baseline


def test_lite_edge_model_forward():
    """CSLF-only + width 0.75 + uniform/downsample fusion, 224x224 input."""
    model = OvaGhostNet(
        num_classes=5,
        use_cslf=True,
        cslf_dim=16,
        cslf_weighting="uniform",
        cslf_align="downsample",
        width_mult=0.75,
    )
    _forward(model, classes=5, input_size=224)
    assert model.stage3_channels < 40
    assert model.stage5_channels < 80
    assert count_parameters(model) == 40_781


@pytest.mark.parametrize("weighting", ["dynamic", "static", "uniform"])
def test_cslf_weighting_modes(weighting):
    model = OvaGhostNet(
        num_classes=2,
        use_cslf=True,
        cslf_weighting=weighting,
    )
    _forward(model)


def test_cslf_uniform_has_fewer_parameters():
    dynamic = OvaGhostNet(num_classes=2, use_cslf=True, cslf_weighting="dynamic")
    uniform = OvaGhostNet(num_classes=2, use_cslf=True, cslf_weighting="uniform")
    assert count_parameters(uniform) < count_parameters(dynamic)
