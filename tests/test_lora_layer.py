import torch
import pytest

from src.lora import LoRALayer


def test_lora_layer_forward_shape_matches_input_for_residual_adapter():
    layer = LoRALayer(in_features=8, out_features=8, rank=2, alpha=4)
    x = torch.randn(3, 5, 8)

    y = layer(x)

    assert y.shape == x.shape


def test_lora_layer_forward_computes_residual_lora_update():
    layer = LoRALayer(in_features=2, out_features=2, rank=1, alpha=2)
    with torch.no_grad():
        layer.A.copy_(torch.tensor([[1.0, 2.0]]))
        layer.B.copy_(torch.tensor([[3.0], [4.0]]))

    x = torch.tensor([[5.0, 7.0]])
    y = layer(x)

    hidden = x @ layer.A.t()
    delta = hidden @ layer.B.t()
    expected = x + layer.scaling * delta
    assert torch.allclose(y, expected)


def test_lora_layer_get_components_returns_rank_one_atoms():
    layer = LoRALayer(in_features=4, out_features=6, rank=3, alpha=6)

    components = layer.get_components()

    assert len(components) == 3
    for index, component in enumerate(components):
        assert set(component) == {"B", "A"}
        assert component["B"].shape == (6,)
        assert component["A"].shape == (4,)
        assert torch.equal(component["B"], layer.B[:, index])
        assert torch.equal(component["A"], layer.A[index, :])


def test_lora_layer_freeze_and_unfreeze():
    layer = LoRALayer(in_features=4, out_features=4, rank=2, alpha=4)

    layer.freeze()
    assert not layer.A.requires_grad
    assert not layer.B.requires_grad

    layer.unfreeze()
    assert layer.A.requires_grad
    assert layer.B.requires_grad


def test_lora_layer_rejects_non_residual_shape_in_forward():
    layer = LoRALayer(in_features=4, out_features=6, rank=2, alpha=4)
    x = torch.randn(2, 4)

    with pytest.raises(ValueError, match="Residual LoRA"):
        layer(x)

