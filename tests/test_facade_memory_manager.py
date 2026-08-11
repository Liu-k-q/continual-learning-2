import torch
from torch.utils.data import DataLoader, TensorDataset

from src.facade import FACADEMemoryManager
from src.lora import LoRALayer


def _loader():
    x = torch.ones(8, 3)
    y = torch.zeros(8)
    return DataLoader(TensorDataset(x, y), batch_size=4)


def _layer(component_b_vectors):
    layer = LoRALayer(in_features=3, out_features=3, rank=2, alpha=2)
    with torch.no_grad():
        layer.A.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        layer.B.copy_(torch.stack(component_b_vectors, dim=1))
    return layer


def test_memory_manager_bootstraps_shared_pool_then_appends_private_components():
    manager = FACADEMemoryManager(threshold=0.99, probe_batches=1)

    first_layer = _layer(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
        ]
    )
    first = manager.decompose_and_update(
        task_id=0,
        temporary_lora=first_layer,
        dataloader=_loader(),
    )

    assert len(first.shared_components) == 2
    assert len(first.private_components) == 0
    assert len(manager.shared_pool) == 2
    assert len(manager.private_pool) == 0

    second_layer = _layer(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
        ]
    )
    second = manager.decompose_and_update(
        task_id=1,
        temporary_lora=second_layer,
        dataloader=_loader(),
    )

    assert len(second.shared_components) == 1
    assert len(second.private_components) == 1
    assert len(manager.shared_pool) == 2
    assert len(manager.private_pool) == 1
    assert len(manager.private_pool.get_task_components(0)) == 0
    assert len(manager.private_pool.get_task_components(1)) == 1
    assert len(manager.shared_pool.alignment_records) == 1


def test_matched_component_does_not_increase_shared_pool_size():
    manager = FACADEMemoryManager(threshold=0.99, probe_batches=1)

    first_layer = _layer(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
        ]
    )
    manager.decompose_and_update(task_id=0, temporary_lora=first_layer, dataloader=_loader())
    shared_size_before = len(manager.shared_pool)

    second_layer = _layer(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
        ]
    )
    second = manager.decompose_and_update(
        task_id=1,
        temporary_lora=second_layer,
        dataloader=_loader(),
    )

    assert len(second.shared_components) == 2
    assert len(second.private_components) == 0
    assert len(manager.shared_pool) == shared_size_before
    assert len(manager.shared_pool.alignment_records) == 2


def test_task_inference_uses_existing_shared_atom_not_matched_temporary_atom():
    manager = FACADEMemoryManager(threshold=0.95, probe_batches=1)

    task1_layer = _layer(
        [
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
        ]
    )
    manager.decompose_and_update(task_id=0, temporary_lora=task1_layer, dataloader=_loader())
    c1 = manager.shared_pool.get_by_layer("lora")[0].component

    task2_layer = _layer(
        [
            torch.tensor([0.95, 0.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
        ]
    )
    task2 = manager.decompose_and_update(
        task_id=1,
        temporary_lora=task2_layer,
        dataloader=_loader(),
    )

    task2_inference_components = task2.shared_components + task2.private_components

    assert len(manager.shared_pool) == 2
    assert len(task2.shared_components) == 1
    assert len(task2.private_components) == 1
    assert torch.equal(task2.shared_components[0].B, c1.B)
    assert not torch.equal(task2.shared_components[0].B, task2_layer.B[:, 0].detach().cpu())
    assert torch.equal(task2.private_components[0].B, task2_layer.B[:, 1])
    assert len(task2_inference_components) == 2
