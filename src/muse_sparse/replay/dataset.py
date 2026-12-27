"""Self-replay dataset loader & atomic file helpers for ``NoPE-Indexer`` alignment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import torch

from ..runtime.env import assert_not_inside_readonly_models


def _atomic_write_text(text: str, target_path: Path) -> None:
    out = assert_not_inside_readonly_models(target_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)


@dataclass
class SelfReplaySample:
    """Single 100% self-replay alignment sequence."""

    sample_id: str
    family: str
    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    answer_start: int
    answer_end: int
    metadata: dict[str, Any]

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[0])


class SelfReplayDataset:
    """Dataset loading BF16 self-replay shards or direct in-memory token tensors."""

    def __init__(self, samples: list[SelfReplaySample]) -> None:
        if not samples:
            raise ValueError("SelfReplayDataset requires at least one sample.")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SelfReplaySample:
        return self.samples[idx]

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "SelfReplayDataset":
        m_path = Path(manifest_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Replay manifest not found: {m_path}")
        payload = json.loads(m_path.read_text(encoding="utf-8"))
        samples: list[SelfReplaySample] = []
        for s_entry in payload.get("shards", []):
            s_file = m_path.parent / str(s_entry["file"])
            shard = torch.load(str(s_file), map_location="cpu", weights_only=True)
            ids_all: torch.Tensor = shard["input_ids"]
            mask_all: torch.Tensor = shard["loss_mask"]
            for i, rec in enumerate(shard["records"]):
                sl = int(rec["seq_len"])
                samples.append(
                    SelfReplaySample(
                        sample_id=str(rec["sample_id"]),
                        family=str(rec["family"]),
                        input_ids=ids_all[i, :sl].clone(),
                        loss_mask=mask_all[i, :sl].clone(),
                        answer_start=int(rec.get("answer_start", max(0, sl - 128))),
                        answer_end=int(rec.get("answer_end", sl)),
                        metadata=dict(rec.get("metadata", {})),
                    )
                )
        return cls(samples)

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[torch.Tensor],
        *,
        family: str = "synthetic_self_replay",
    ) -> "SelfReplayDataset":
        samples: list[SelfReplaySample] = []
        for idx, seq in enumerate(sequences):
            s1d = seq.detach().cpu().reshape(-1).long()
            sl = int(s1d.shape[0])
            samples.append(
                SelfReplaySample(
                    sample_id=f"{family}_{idx:04d}",
                    family=family,
                    input_ids=s1d,
                    loss_mask=torch.ones((sl,), dtype=torch.uint8),
                    answer_start=max(0, sl // 2),
                    answer_end=sl,
                    metadata={},
                )
            )
        return cls(samples)


JointSelfReplayDataset = SelfReplayDataset
