"""PyTorch Dataset and DataLoader factory backed by float32 Parquet files."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


def _passthrough_collate(batch: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return batch


class ParquetFlowDataset(Dataset):
    """Low-memory Parquet dataset returning physical-unit float32 tensors and int64 labels."""

    def __init__(
        self,
        parquet_path: str | Path,
        feature_names: Sequence[str],
        indices: np.ndarray | None = None,
        feature_mask: np.ndarray | torch.Tensor | None = None,
        return_group_id: bool = False,
    ) -> None:
        self.feature_names = list(feature_names)
        self.return_group_id = bool(return_group_id)

        cols = list(self.feature_names) + ["label_id"]
        if self.return_group_id:
            cols.append("session_group_id")

        table = pq.read_table(parquet_path, columns=cols)
        if indices is not None:
            idx_arr = np.asarray(indices, dtype=np.int64)
            table = table.take(idx_arr)

        feat_arrays = [
            table[col].to_numpy(zero_copy_only=False).astype(np.float32)
            for col in self.feature_names
        ]
        x_np = np.column_stack(feat_arrays).astype(np.float32, copy=False)

        if feature_mask is not None:
            mask_np = np.asarray(feature_mask, dtype=np.float32).reshape(1, -1)
            if mask_np.shape[1] != x_np.shape[1]:
                raise ValueError(
                    f"feature_mask length {mask_np.shape[1]} != num features {x_np.shape[1]}"
                )
            x_np = x_np * mask_np

        self.x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
        self.y = torch.from_numpy(
            table["label_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        )
        self.group_ids = (
            table["session_group_id"].to_numpy(zero_copy_only=False).astype(np.int64)
            if self.return_group_id
            else None
        )

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        if self.group_ids is not None:
            return self.x[index], self.y[index], torch.tensor(self.group_ids[index], dtype=torch.int64)
        return self.x[index], self.y[index]

    def __getitems__(self, indices: list[int]) -> tuple[torch.Tensor, ...]:
        idx_t = torch.as_tensor(indices, dtype=torch.long)
        if self.group_ids is not None:
            grp = torch.as_tensor(self.group_ids[idx_t.numpy()], dtype=torch.int64)
            return self.x[idx_t], self.y[idx_t], grp
        return self.x[idx_t], self.y[idx_t]


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 1024,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Create standardized DataLoader adhering to ProtoGuard hardware constraints."""
    use_pin = bool(pin_memory and torch.cuda.is_available())
    if isinstance(dataset, ParquetFlowDataset):
        base_sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
        batch_sampler = BatchSampler(base_sampler, batch_size=int(batch_size), drop_last=False)
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=0,
            pin_memory=use_pin,
            collate_fn=_passthrough_collate,
        )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=use_pin,
        persistent_workers=int(num_workers) > 0,
    )
