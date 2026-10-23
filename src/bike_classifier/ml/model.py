from collections import Counter
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.data import Dataset


def build_h3_vocab(
    train_h3_sequences: Sequence[Sequence[str]],
    min_df: int = 2,
) -> dict[str, int]:
    """
    Builds a string-to-int vocabulary strictly from training split H3 sequences.
    Index 0 is reserved for <UNK> (unseen hexagons or rare cells appearing < min_df times).
    """
    doc_freq: Counter[str] = Counter()
    for seq in train_h3_sequences:
        doc_freq.update(set(seq))

    vocab: dict[str, int] = {}
    for cell_str, count in sorted(doc_freq.items()):
        if count >= min_df:
            vocab[cell_str] = len(vocab) + 1
    return vocab


def encode_h3_sequence(h3_cells: Sequence[str], vocab: dict[str, int]) -> list[int]:
    """
    Deduplicates a ride's H3 cells and maps them to vocabulary indices.
    Falls back to [0] (<UNK>) if no cells in the ride are present in the vocabulary.
    """
    unique_cells = list(dict.fromkeys(h3_cells))
    known_ids = [vocab[cell] for cell in unique_cells if cell in vocab]
    return known_ids if known_ids else [0]


class RideTrajectoryDataset(Dataset):
    """PyTorch Dataset pairing normalized 8D kinematics with encoded H3 token lists."""

    def __init__(
        self,
        kinematics_norm: torch.Tensor,
        encoded_h3_lists: Sequence[Sequence[int]],
        labels: torch.Tensor,
    ):
        self.kinematics = kinematics_norm
        self.h3_tensors = [torch.tensor(ids, dtype=torch.long) for ids in encoded_h3_lists]
        self.labels = labels

    def __len__(self) -> int:
        return int(self.labels.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.kinematics[idx], self.h3_tensors[idx], self.labels[idx]


def collate_ride_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collates variable-length H3 token lists into a 1D concatenated tensor + 1D offsets tensor
    for zero-copy pooling inside `nn.EmbeddingBag`.
    """
    kin_list, h3_list, label_list = zip(*batch)
    batch_kin = torch.stack(kin_list, dim=0)
    batch_labels = torch.stack(label_list, dim=0)

    lengths = [t.size(0) for t in h3_list]
    offsets = torch.tensor([0] + lengths[:-1], dtype=torch.long).cumsum(dim=0)
    flat_h3_ids = torch.cat(h3_list, dim=0)

    return batch_kin, flat_h3_ids, offsets, batch_labels


class BikeH3Classifier(nn.Module):
    """
    Two-branch neural network fusing 8D movement kinematics with H3 spatial hexagon embeddings.
    """

    def __init__(
        self,
        vocab_size: int,
        kinematic_dim: int = 8,
        kin_hidden_dim: int = 16,
        h3_embed_dim: int = 24,
        fusion_hidden_dim: int = 32,
        num_classes: int = 4,
        dropout_p: float = 0.20,
        modality_dropout_p: float = 0.25,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.kinematic_dim = kinematic_dim
        self.kin_hidden_dim = kin_hidden_dim
        self.h3_embed_dim = h3_embed_dim
        self.fusion_hidden_dim = fusion_hidden_dim
        self.num_classes = num_classes
        self.dropout_p = dropout_p
        self.modality_dropout_p = modality_dropout_p

        # Branch 1: Dense MLP over the 8 standardized kinematic features
        self.kinematics_branch = nn.Sequential(
            nn.Linear(kinematic_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(32, kin_hidden_dim),
            nn.BatchNorm1d(kin_hidden_dim),
            nn.ReLU(),
        )

        # Branch 2: Mean-pooled EmbeddingBag over H3 Resolution 9 cells (index 0 = <UNK>)
        self.h3_embedding_bag = nn.EmbeddingBag(
            num_embeddings=vocab_size + 1,
            embedding_dim=h3_embed_dim,
            mode="mean",
            padding_idx=0,
        )
        self.h3_norm = nn.Sequential(
            nn.LayerNorm(h3_embed_dim),
            nn.ReLU(),
        )

        # Fusion & Classification Head
        combined_dim = kin_hidden_dim + h3_embed_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(combined_dim, fusion_hidden_dim),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def forward(
        self,
        kinematics: torch.Tensor,
        flat_h3_ids: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        kin_vec = self.kinematics_branch(kinematics)
        raw_h3_vec = self.h3_embedding_bag(flat_h3_ids, offsets)

        # Zero out non-zero H3 vectors before LayerNorm when all tokens in a ride are <UNK> (0)
        non_empty_mask = (raw_h3_vec.abs().sum(dim=1, keepdim=True) > 1e-9).float()
        h3_vec = self.h3_norm(raw_h3_vec) * non_empty_mask

        # Modality dropout: drop the spatial branch on 25% of training examples so the
        # kinematics branch learns accurate decision boundaries for out-of-region rides.
        if self.training and self.modality_dropout_p > 0.0:
            keep_prob = 1.0 - self.modality_dropout_p
            keep_mask = (
                torch.rand(h3_vec.size(0), 1, device=h3_vec.device) < keep_prob
            ).float()
            h3_vec = h3_vec * keep_mask

        fused = torch.cat([kin_vec, h3_vec], dim=1)
        return self.fusion_head(fused)
