import math

import torch
import pytest

from src.facade import FunctionalAligner


def test_functional_aligner_matches_best_shared_signature():
    aligner = FunctionalAligner()
    new_signatures = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ]
    )
    shared_signatures = torch.tensor(
        [
            [0.9, 0.1],
            [0.1, 0.9],
        ]
    )

    result = aligner.match(new_signatures, shared_signatures, threshold=0.8)

    assert result.similarity_matrix.shape == (3, 2)
    assert result.best_shared_indices.tolist() == [0, 1, 1]
    assert result.shared_indices.tolist() == [0, 1]
    assert result.private_indices.tolist() == [2]
    assert result.best_scores[0] > 0.8
    assert result.best_scores[1] > 0.8
    assert result.best_scores[2] < 0.0


def test_functional_aligner_treats_all_new_components_as_private_without_shared_pool():
    aligner = FunctionalAligner()
    new_signatures = torch.randn(4, 8)
    shared_signatures = torch.empty(0, 8)

    result = aligner.match(new_signatures, shared_signatures, threshold=0.8)

    assert result.similarity_matrix.shape == (4, 0)
    assert result.best_shared_indices.tolist() == [-1, -1, -1, -1]
    assert result.shared_indices.tolist() == []
    assert result.private_indices.tolist() == [0, 1, 2, 3]
    assert all(math.isnan(score) for score in result.best_scores.tolist())


def test_functional_aligner_rejects_mismatched_embedding_dimensions():
    aligner = FunctionalAligner()

    with pytest.raises(ValueError, match="same embedding dimension"):
        aligner.match(torch.randn(2, 3), torch.randn(4, 5), threshold=0.8)

