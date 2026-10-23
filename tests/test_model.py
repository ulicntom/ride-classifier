from typing import Sequence

import pytest
import torch

from bike_classifier.ml.model import (
    BikeH3Classifier,
    RideTrajectoryDataset,
    build_h3_vocab,
    collate_ride_batch,
    encode_h3_sequence,
)


def test_build_h3_vocab_min_df_and_indexing() -> None:
    sequences = [
        ["cell_a", "cell_b", "cell_c"],
        ["cell_a", "cell_b", "cell_d"],
        ["cell_a", "cell_e"],
    ]
    # cell_a: df=3, cell_b: df=2, cell_c: df=1, cell_d: df=1, cell_e: df=1
    vocab = build_h3_vocab(sequences, min_df=2)

    # Only cell_a and cell_b meet min_df=2
    assert "cell_a" in vocab
    assert "cell_b" in vocab
    assert "cell_c" not in vocab
    assert "cell_d" not in vocab
    assert "cell_e" not in vocab

    # Values must be 1-based indices (0 reserved for <UNK>)
    assert set(vocab.values()) == {1, 2}
    assert 0 not in vocab.values()


def test_encode_h3_sequence_dedup_and_fallback() -> None:
    vocab = {"cell_a": 1, "cell_b": 2}

    # Deduplication and known cell lookup
    seq_with_duplicates = ["cell_a", "cell_a", "cell_b", "cell_unknown", "cell_a"]
    encoded = encode_h3_sequence(seq_with_duplicates, vocab)
    assert encoded == [1, 2]

    # All unknown fallback to [0]
    seq_all_unknown = ["cell_x", "cell_y"]
    assert encode_h3_sequence(seq_all_unknown, vocab) == [0]

    # Empty sequence fallback to [0]
    assert encode_h3_sequence([], vocab) == [0]


def test_ride_trajectory_dataset_len_and_getitem() -> None:
    kinematics = torch.randn(4, 8)
    encoded_h3 = [[1, 2], [3], [0], [1, 4, 5]]
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    dataset = RideTrajectoryDataset(kinematics, encoded_h3, labels)
    assert len(dataset) == 4

    kin, h3_t, lbl = dataset[1]
    assert torch.equal(kin, kinematics[1])
    assert torch.equal(h3_t, torch.tensor([3], dtype=torch.long))
    assert lbl.item() == 1


def test_collate_ride_batch_variable_lengths() -> None:
    batch = [
        (torch.randn(8), torch.tensor([1, 2, 3], dtype=torch.long), torch.tensor(0)),
        (torch.randn(8), torch.tensor([4, 5], dtype=torch.long), torch.tensor(1)),
        (torch.randn(8), torch.tensor([6], dtype=torch.long), torch.tensor(2)),
    ]

    batch_kin, flat_h3_ids, offsets, batch_labels = collate_ride_batch(batch)

    assert batch_kin.shape == (3, 8)
    assert batch_labels.shape == (3,)
    assert torch.equal(flat_h3_ids, torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long))
    assert torch.equal(offsets, torch.tensor([0, 3, 5], dtype=torch.long))


def test_collate_ride_batch_single_item() -> None:
    batch = [
        (torch.randn(8), torch.tensor([1, 2], dtype=torch.long), torch.tensor(0)),
    ]
    batch_kin, flat_h3_ids, offsets, batch_labels = collate_ride_batch(batch)
    assert batch_kin.shape == (1, 8)
    assert torch.equal(flat_h3_ids, torch.tensor([1, 2], dtype=torch.long))
    assert torch.equal(offsets, torch.tensor([0], dtype=torch.long))


def test_bike_h3_classifier_forward_eval_shape() -> None:
    vocab_size = 10
    model = BikeH3Classifier(
        vocab_size=vocab_size,
        kinematic_dim=8,
        kin_hidden_dim=16,
        h3_embed_dim=24,
        fusion_hidden_dim=32,
        num_classes=4,
    )
    model.eval()

    batch_size = 3
    kinematics = torch.randn(batch_size, 8)
    flat_h3_ids = torch.tensor([1, 2, 3, 0, 4], dtype=torch.long)
    offsets = torch.tensor([0, 2, 4], dtype=torch.long)

    with torch.no_grad():
        logits = model(kinematics, flat_h3_ids, offsets)

    assert logits.shape == (batch_size, 4)


def test_bike_h3_classifier_unk_masking() -> None:
    vocab_size = 10
    model = BikeH3Classifier(
        vocab_size=vocab_size,
        kinematic_dim=8,
        kin_hidden_dim=16,
        h3_embed_dim=24,
        fusion_hidden_dim=32,
        num_classes=4,
    )
    model.eval()

    # Ride 0 has tokens [1, 2], Ride 1 has ONLY [0] (<UNK>)
    flat_h3_ids = torch.tensor([1, 2, 0], dtype=torch.long)
    offsets = torch.tensor([0, 2], dtype=torch.long)

    # Check raw_h3_vec for ride 1: padding_idx=0 makes embedding for 0 all zero
    raw_h3 = model.h3_embedding_bag(flat_h3_ids, offsets)
    assert torch.all(raw_h3[1] == 0.0)

    # Check that after forward pass, the mask zeros out the second ride's H3 vector
    non_empty_mask = (raw_h3.abs().sum(dim=1, keepdim=True) > 1e-9).float()
    assert non_empty_mask[0].item() == 1.0
    assert non_empty_mask[1].item() == 0.0


def test_bike_h3_classifier_backward_gradients() -> None:
    torch.manual_seed(42)
    vocab_size = 20
    model = BikeH3Classifier(
        vocab_size=vocab_size,
        kinematic_dim=8,
        num_classes=4,
        modality_dropout_p=0.0,
    )
    model.train()

    kinematics = torch.randn(4, 8)
    flat_h3_ids = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    offsets = torch.tensor([0, 2, 4, 6], dtype=torch.long)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    criterion = torch.nn.CrossEntropyLoss()
    logits = model(kinematics, flat_h3_ids, offsets)
    loss = criterion(logits, targets)
    loss.backward()

    # Verify gradients exist and are non-zero across branches
    assert model.kinematics_branch[0].weight.grad is not None
    assert model.kinematics_branch[0].weight.grad.abs().sum() > 0

    assert model.h3_embedding_bag.weight.grad is not None
    assert model.h3_embedding_bag.weight.grad.abs().sum() > 0

    assert model.fusion_head[-1].weight.grad is not None
    assert model.fusion_head[-1].weight.grad.abs().sum() > 0
