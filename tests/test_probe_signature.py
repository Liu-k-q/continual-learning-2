import torch

from src.facade import FACADEComponent, FunctionalSignatureExtractor, ProbeBuffer


def test_probe_based_signature_is_stable_across_task_distributions():
    extractor = FunctionalSignatureExtractor()
    c1 = FACADEComponent(
        layer_name="layer",
        rank_index=0,
        A=torch.tensor([1.0, 0.0]),
        B=torch.tensor([1.0, 0.0]),
        scaling=1.0,
        task_id=0,
    )
    c2 = FACADEComponent(
        layer_name="layer",
        rank_index=0,
        A=torch.tensor([1.0, 0.0]),
        B=torch.tensor([1.0, 0.0]),
        scaling=1.0,
        task_id=1,
    )

    task1_data = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    task2_data = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    task_specific_1 = extractor.compute(c1, task1_data)
    task_specific_2 = extractor.compute(c2, task2_data)

    probe_buffer = ProbeBuffer(max_size=4)
    probe_buffer.add(torch.cat([task1_data, task2_data], dim=0))
    probe_data = probe_buffer.sample()
    probe_based_1 = extractor.compute(c1, probe_data)
    probe_based_2 = extractor.compute(c2, probe_data)

    task_specific_similarity = torch.dot(task_specific_1, task_specific_2)
    probe_based_similarity = torch.dot(probe_based_1, probe_based_2)

    assert probe_based_similarity > task_specific_similarity
    assert torch.allclose(probe_based_1, probe_based_2)

