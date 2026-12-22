"""Unified P=16 BF16 & unit-scale NVFP4 hierarchical paged KV cache + 2*B FlashInfer xqa engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from ..runtime.env import ensure_runtime_path

ensure_runtime_path()

try:
    import flashinfer
except ImportError:
    flashinfer = None  # type: ignore[assignment]
import torch
import torch.nn.functional as F

KVCacheMode = Literal["bfloat16", "nvfp4"]
_LN2: float = math.log(2.0)


def normalize_kv_mode(mode: str) -> KVCacheMode:
    m = mode.strip().lower()
    if m in ("bf16", "bfloat16"):
        return "bfloat16"
    if m in ("nvfp4", "nvfp4_unit_scale", "fp4"):
        return "nvfp4"
    raise ValueError(
        f"Unsupported kv_mode={mode!r}; expected 'bfloat16' or 'nvfp4' ('nvfp4_unit_scale')."
    )


@dataclass
class SparseDecodeResult:
    """Output bundle from ``HierarchicalPagedKVCache.decode_sparse``."""

    output: torch.Tensor
    lse: torch.Tensor | None = None
    block_tables_2b: torch.Tensor | None = None
    sparse_seq_lens_2b: torch.Tensor | None = None


class HierarchicalPagedKVCache:
    """Unified ``page_size = 16`` paged KV store for Muse-Glimmer's 13 Global NoPE layers (`32Q:2KV`).

    Key capabilities:
    1. **Dual KV Precision**:
       - ``kv_mode="bfloat16"``: Exact BF16 KV pages ``[max_pages, 2, 16, 128]``.
       - ``kv_mode="nvfp4"``: QAT-aligned unit-scale (``global_scale = 1.0``, ``block_size = 16``)
         NVFP4 KV pages ``[max_pages, 2, 16, 64] uint8`` + ``[max_pages, 2, 16, 8] float8_e4m3fn``
         via ``flashinfer.nvfp4_kv_quantize``.
    2. **Quantization-Exact Quest ``(m_p, M_p)`` Key Bounding Boxes**:
       Maintains per-page channelwise ``(k_min, k_max)`` bounds ``[max_pages, 2, 128]``. When
       ``kv_mode="nvfp4"``, bounds are computed strictly from **post-NVFP4-dequantized keys** at
       append time so Quest's upper-bound inequality holds with zero quantization violation relative
       to the keys consumed by ``xqa``.
    3. **Zero-Copy ``2*B`` (`16Q:1KV`) Independent Per-KV-Head Sparse Decode**:
       Views ``[max_pages, 2, 16, D]`` zero-copy as ``[max_pages * 2, 1, 16, D]``, transforms
       independent KV-head-0 and KV-head-1 page scores via ``flashinfer.top_k_page_table_transform``,
       and executes decode via ``flashinfer.decode.trtllm_batch_decode_with_kv_cache`` (`xqa`),
       plus exact natural-log ``lse`` (`[B, 32] float32`) support for Online-LSE Partition Merge.
    """

    def __init__(
        self,
        batch_size: int = 1,
        max_seq_len: int = 131072,
        page_size: int = 16,
        num_qo_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        kv_mode: str = "bfloat16",
        metadata_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        workspace_buffer: torch.Tensor | None = None,
        workspace_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if page_size != 16:
            raise ValueError(
                f"Unified Blackwell xqa + NVFP4 KV geometry requires page_size=16, got {page_size}"
            )
        if num_qo_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_qo_heads ({num_qo_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        if head_dim != 128:
            raise ValueError(f"Expected head_dim=128, got {head_dim}")

        self.batch_size = int(batch_size)
        self.page_size = int(page_size)
        self.num_qo_heads = int(num_qo_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa_group_size = self.num_qo_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.sm_scale: float = self.head_dim**-0.5
        self.kv_mode: KVCacheMode = normalize_kv_mode(kv_mode)
        self.metadata_dtype = metadata_dtype
        self.device = torch.device(device)

        self.max_pages_per_seq = (int(max_seq_len) + self.page_size - 1) // self.page_size
        self.max_seq_len = self.max_pages_per_seq * self.page_size
        self.max_pages = self.batch_size * self.max_pages_per_seq

        self.unit_global_scale = torch.tensor(
            1.0, dtype=torch.float32, device=self.device
        )

        if self.kv_mode == "bfloat16":
            self.k_cache = torch.zeros(
                (self.max_pages, self.num_kv_heads, self.page_size, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.v_cache = torch.zeros(
                (self.max_pages, self.num_kv_heads, self.page_size, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.k_scale: torch.Tensor | None = None
            self.v_scale: torch.Tensor | None = None
        else:
            self.k_cache = torch.zeros(
                (self.max_pages, self.num_kv_heads, self.page_size, self.head_dim // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            self.v_cache = torch.zeros(
                (self.max_pages, self.num_kv_heads, self.page_size, self.head_dim // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            self.k_scale = torch.zeros(
                (
                    self.max_pages,
                    self.num_kv_heads,
                    self.page_size,
                    self.head_dim // 16,
                ),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )
            self.v_scale = torch.zeros(
                (
                    self.max_pages,
                    self.num_kv_heads,
                    self.page_size,
                    self.head_dim // 16,
                ),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )

        # Quest channelwise min-max key bounding boxes per physical page and KV head.
        self.k_min = torch.full(
            (self.max_pages, self.num_kv_heads, self.head_dim),
            float("inf"),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.k_max = torch.full(
            (self.max_pages, self.num_kv_heads, self.head_dim),
            float("-inf"),
            dtype=torch.bfloat16,
            device=self.device,
        )

        # Page table mapping (batch_idx, logical_seq_page) -> physical_page_idx in [0, max_pages).
        # Partitioned cleanly across batch rows; supports arbitrary non-contiguous page tables too.
        base_offsets = (
            torch.arange(self.batch_size, dtype=torch.int32, device=self.device).unsqueeze(1)
            * self.max_pages_per_seq
        )
        page_offsets = torch.arange(
            self.max_pages_per_seq, dtype=torch.int32, device=self.device
        ).unsqueeze(0)
        self.page_table = (base_offsets + page_offsets).contiguous()
        self.seq_lens = torch.zeros(
            (self.batch_size,), dtype=torch.int32, device=self.device
        )

        if workspace_buffer is None:
            self.workspace_buffer = torch.zeros(
                workspace_bytes, dtype=torch.uint8, device=self.device
            )
        else:
            self.workspace_buffer = workspace_buffer
        self._bf16_lse_wrapper: flashinfer.BatchDecodeWithPagedKVCacheWrapper | None = (
            None
        )

    def reset(self) -> None:
        """Reset cached sequence lengths and Quest bounding boxes without reallocating VRAM."""
        self.seq_lens.zero_()
        self.k_min.fill_(float("inf"))
        self.k_max.fill_(float("-inf"))

    def get_seq_length(self, batch_idx: int = 0) -> int:
        return int(self.seq_lens[batch_idx].item())

    def num_valid_pages_tensor(self) -> torch.Tensor:
        """Return ``ceil(seq_lens / 16)`` per batch row as ``int32 [B]``."""
        return (self.seq_lens + (self.page_size - 1)) // self.page_size

    def _kv_views_1kv(
        self,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Zero-copy ``[max_pages * num_kv_heads, 1, 16, D_stored]`` views for ``2*B`` xqa."""
        total_1kv_pages = self.max_pages * self.num_kv_heads
        if self.kv_mode == "bfloat16":
            k_1kv = self.k_cache.view(total_1kv_pages, 1, self.page_size, self.head_dim)
            v_1kv = self.v_cache.view(total_1kv_pages, 1, self.page_size, self.head_dim)
            return (k_1kv, v_1kv), None
        assert self.k_scale is not None and self.v_scale is not None
        k_1kv = self.k_cache.view(total_1kv_pages, 1, self.page_size, self.head_dim // 2)
        v_1kv = self.v_cache.view(total_1kv_pages, 1, self.page_size, self.head_dim // 2)
        ks_1kv = self.k_scale.view(
            total_1kv_pages, 1, self.page_size, self.head_dim // 16
        )
        vs_1kv = self.v_scale.view(
            total_1kv_pages, 1, self.page_size, self.head_dim // 16
        )
        return (k_1kv, v_1kv), (ks_1kv, vs_1kv)

    def build_src_page_table_2b(self, max_logical_pages: int | None = None) -> torch.Tensor:
        """Build ``[2*B, L_pages] int32`` page table mapping ``(2*b + g, s) -> 2*phys_page + g``."""
        if max_logical_pages is None:
            max_logical_pages = int(self.num_valid_pages_tensor().max().item())
        max_logical_pages = max(1, int(max_logical_pages))
        pt = self.page_table[:, :max_logical_pages]  # [B, L_pages]
        kv_offsets = torch.arange(
            self.num_kv_heads, dtype=torch.int32, device=self.device
        ).view(1, self.num_kv_heads, 1)
        pt_2b = pt.unsqueeze(1) * self.num_kv_heads + kv_offsets  # [B, 2, L_pages]
        return pt_2b.reshape(
            self.batch_size * self.num_kv_heads, max_logical_pages
        ).contiguous()

    @torch.no_grad()
    def append(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        kv_input_layout: Literal["BHSD", "BSHD"] = "BHSD",
        batch_indices: torch.Tensor | None = None,
    ) -> None:
        """Append post-``qk_norm`` keys and post-``v_proj`` values into the paged KV cache.

        Vectorized across arbitrary prefill lengths ``S >= 1`` and single-token decode ``S == 1``.
        In ``nvfp4`` mode, quantizes via ``flashinfer.nvfp4_kv_quantize`` (``global_scale = 1.0``)
        and updates Quest ``(k_min, k_max)`` from **post-NVFP4-dequantized keys**.
        """
        if kv_input_layout == "BHSD":
            # [B, H_kv, S, D] -> [B, S, H_kv, D]
            k_bshd = key_states.permute(0, 2, 1, 3).contiguous()
            v_bshd = value_states.permute(0, 2, 1, 3).contiguous()
        elif kv_input_layout == "BSHD":
            k_bshd = key_states.contiguous()
            v_bshd = value_states.contiguous()
        else:
            raise ValueError(f"Unsupported kv_input_layout={kv_input_layout!r}")

        if k_bshd.dtype != torch.bfloat16:
            k_bshd = k_bshd.to(torch.bfloat16)
        if v_bshd.dtype != torch.bfloat16:
            v_bshd = v_bshd.to(torch.bfloat16)

        b_in, seq_add, h_kv, dim = k_bshd.shape
        if h_kv != self.num_kv_heads or dim != self.head_dim:
            raise ValueError(
                f"Expected KV shape [B, S, {self.num_kv_heads}, {self.head_dim}], got {tuple(k_bshd.shape)}"
            )
        if seq_add == 0:
            return

        if batch_indices is None:
            if b_in != self.batch_size:
                raise ValueError(
                    f"Input batch size {b_in} != cache batch_size {self.batch_size}"
                )
            b_idx = torch.arange(self.batch_size, dtype=torch.long, device=self.device)
        else:
            b_idx = batch_indices.to(device=self.device, dtype=torch.long)

        cur_lens = self.seq_lens.index_select(0, b_idx)  # [b_in]
        new_lens = cur_lens + seq_add
        if int(new_lens.max().item()) > self.max_seq_len:
            raise OverflowError(
                f"KV cache capacity exceeded: max new seq_len {int(new_lens.max().item())} > {self.max_seq_len}"
            )

        # Token positions [b_in, seq_add]
        t_offsets = torch.arange(
            seq_add, dtype=torch.int32, device=self.device
        ).unsqueeze(0)
        abs_pos = cur_lens.unsqueeze(1) + t_offsets  # [b_in, seq_add]
        logical_pages = (abs_pos // self.page_size).long()  # [b_in, seq_add]
        page_slots = (abs_pos % self.page_size).long()  # [b_in, seq_add]

        row_pt = self.page_table.index_select(0, b_idx)  # [b_in, max_pages_per_seq]
        phys_pages = torch.gather(row_pt, 1, logical_pages).long()  # [b_in, seq_add]
        flat_phys = phys_pages.reshape(-1)
        flat_slots = page_slots.reshape(-1)

        if self.kv_mode == "bfloat16":
            k_flat = k_bshd.reshape(-1, h_kv, dim)
            v_flat = v_bshd.reshape(-1, h_kv, dim)
            self.k_cache[flat_phys, :, flat_slots, :] = k_flat
            self.v_cache[flat_phys, :, flat_slots, :] = v_flat
            k_for_bounds = k_bshd  # [b_in, seq_add, H_kv, D]
        else:
            assert self.k_scale is not None and self.v_scale is not None
            k_2d = k_bshd.reshape(-1, dim)
            v_2d = v_bshd.reshape(-1, dim)
            k_fp4, k_sf_u8 = flashinfer.nvfp4_kv_quantize(k_2d, self.unit_global_scale)
            v_fp4, v_sf_u8 = flashinfer.nvfp4_kv_quantize(v_2d, self.unit_global_scale)

            # Dequantize ONLY the newly appended keys so Quest bounds match xqa's exact FP4 grid!
            k_deq = flashinfer.nvfp4_kv_dequantize(
                k_fp4, k_sf_u8, self.unit_global_scale, output_dtype=torch.bfloat16
            )
            k_for_bounds = k_deq.view(b_in, seq_add, h_kv, dim)

            self.k_cache[flat_phys, :, flat_slots, :] = k_fp4.view(
                -1, h_kv, dim // 2
            )
            self.v_cache[flat_phys, :, flat_slots, :] = v_fp4.view(
                -1, h_kv, dim // 2
            )
            self.k_scale[flat_phys, :, flat_slots, :] = k_sf_u8.view(
                torch.float8_e4m3fn
            ).view(-1, h_kv, dim // 16)
            self.v_scale[flat_phys, :, flat_slots, :] = v_sf_u8.view(
                torch.float8_e4m3fn
            ).view(-1, h_kv, dim // 16)

        # Update Quest (k_min, k_max) bounds monotonically (initialized at +inf / -inf!).
        # Fast path 1: single-token decode step (seq_add == 1 -> distinct physical page per batch row).
        if seq_add == 1:
            k_step = k_for_bounds[:, 0, :, :]  # [b_in, H_kv, D]
            self.k_min[flat_phys] = torch.minimum(self.k_min[flat_phys], k_step)
            self.k_max[flat_phys] = torch.maximum(self.k_max[flat_phys], k_step)
        else:
            # Vectorized bulk path for full-page chunks + clean boundary reduction for partial pages.
            for row_i in range(b_in):
                c_len = int(cur_lens[row_i].item())
                n_len = int(new_lens[row_i].item())
                k_row = k_for_bounds[row_i]  # [seq_add, H_kv, D]
                p_row = row_pt[row_i]  # [max_pages_per_seq]

                pos_cursor = c_len
                offset = 0
                # 1. Leading partial page if cur_len % 16 != 0
                lead_slot = pos_cursor % self.page_size
                if lead_slot != 0:
                    take = min(self.page_size - lead_slot, seq_add)
                    pp = int(p_row[pos_cursor // self.page_size].item())
                    chunk = k_row[offset : offset + take]
                    self.k_min[pp] = torch.minimum(self.k_min[pp], chunk.amin(dim=0))
                    self.k_max[pp] = torch.maximum(self.k_max[pp], chunk.amax(dim=0))
                    pos_cursor += take
                    offset += take

                # 2. Vectorized contiguous full 16-token pages (zero loop over thousands of pages!)
                rem = seq_add - offset
                num_full = rem // self.page_size
                if num_full > 0:
                    full_tokens = num_full * self.page_size
                    lp_start = pos_cursor // self.page_size
                    phys_full = p_row[lp_start : lp_start + num_full].long()
                    k_full = k_row[offset : offset + full_tokens].view(
                        num_full, self.page_size, h_kv, dim
                    )
                    self.k_min[phys_full] = k_full.amin(dim=1)
                    self.k_max[phys_full] = k_full.amax(dim=1)
                    pos_cursor += full_tokens
                    offset += full_tokens

                # 3. Trailing partial page if new_len % 16 != 0
                if offset < seq_add:
                    pp = int(p_row[pos_cursor // self.page_size].item())
                    chunk = k_row[offset:seq_add]
                    self.k_min[pp] = torch.minimum(self.k_min[pp], chunk.amin(dim=0))
                    self.k_max[pp] = torch.maximum(self.k_max[pp], chunk.amax(dim=0))

        self.seq_lens.index_copy_(0, b_idx, new_lens)

    def dequantize_logical_kv(
        self,
        batch_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize ``(K, V)`` of shape ``[seq_len, num_kv_heads, head_dim]`` in BF16 for tests/diagnostics."""
        length = int(self.seq_lens[batch_idx].item())
        if length == 0:
            empty = torch.empty(
                (0, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            return empty, empty
        num_p = (length + self.page_size - 1) // self.page_size
        phys = self.page_table[batch_idx, :num_p].long()
        if self.kv_mode == "bfloat16":
            k_seq = (
                self.k_cache[phys]
                .permute(0, 2, 1, 3)
                .reshape(num_p * self.page_size, self.num_kv_heads, self.head_dim)
            )
            v_seq = (
                self.v_cache[phys]
                .permute(0, 2, 1, 3)
                .reshape(num_p * self.page_size, self.num_kv_heads, self.head_dim)
            )
            return k_seq[:length].contiguous(), v_seq[:length].contiguous()

        assert self.k_scale is not None and self.v_scale is not None
        k_fp4 = self.k_cache[phys].permute(0, 2, 1, 3).contiguous()
        v_fp4 = self.v_cache[phys].permute(0, 2, 1, 3).contiguous()
        ks_u8 = (
            self.k_scale[phys]
            .view(torch.uint8)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        vs_u8 = (
            self.v_scale[phys]
            .view(torch.uint8)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        k_deq = flashinfer.nvfp4_kv_dequantize(
            k_fp4.view(-1, self.head_dim // 2),
            ks_u8.view(-1, self.head_dim // 16),
            self.unit_global_scale,
            output_dtype=torch.bfloat16,
        ).view(num_p * self.page_size, self.num_kv_heads, self.head_dim)
        v_deq = flashinfer.nvfp4_kv_dequantize(
            v_fp4.view(-1, self.head_dim // 2),
            vs_u8.view(-1, self.head_dim // 16),
            self.unit_global_scale,
            output_dtype=torch.bfloat16,
        ).view(num_p * self.page_size, self.num_kv_heads, self.head_dim)
        return k_deq[:length].contiguous(), v_deq[:length].contiguous()

    def quest_page_upper_bounds(self, query: torch.Tensor) -> torch.Tensor:
        """Compute exact NoPE channelwise Quest upper bounds ``U_p^(h)(q)`` via single GEMM.

        Uses the exact identity ``sum_c max(q_c * m_c, q_c * M_c) == ReLU(q) @ M.T + (-ReLU(-q)) @ m.T``,
        avoiding ``[B, 32, P, 128]`` 4D broadcast allocations!

        Args:
            query: Post-``qk_norm`` scaled query tensor ``[B, 32, 128]`` (or ``[B, 1, 32, 128]``).

        Returns:
            ``upper_bounds`` of shape ``[B, 32, max_valid_pages]`` in ``float32`` (with invalid
            padding pages masked to ``-inf``).
        """
        if query.ndim == 4:
            if query.shape[1] == 1:
                query = query.squeeze(1)
            elif query.shape[2] == 1:
                query = query.squeeze(2)
            else:
                raise ValueError(f"Expected decode query with S_q=1, got {tuple(query.shape)}")
        if query.shape != (self.batch_size, self.num_qo_heads, self.head_dim):
            raise ValueError(
                f"Expected query shape {(self.batch_size, self.num_qo_heads, self.head_dim)}, "
                f"got {tuple(query.shape)}"
            )

        num_pages_vec = self.num_valid_pages_tensor()  # [B]
        max_p = max(1, int(num_pages_vec.max().item()))
        pt = self.page_table[:, :max_p].long()  # [B, max_p]

        # Gather [B, max_p, 2, 128] -> permute to [B, 2, max_p, 128]
        m_p = self.k_min[pt].permute(0, 2, 1, 3)
        M_p = self.k_max[pt].permute(0, 2, 1, 3)
        if self.metadata_dtype == torch.float8_e4m3fn:
            # Optional FP8 metadata quantization check path (>256k mode)
            m_f = m_p.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            M_f = M_p.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        else:
            m_f = m_p.float()
            M_f = M_p.float()

        # Mask unpopulated pages (+inf/-inf) to 0 before GEMM so 0 * inf = NaN never occurs!
        page_idx = torch.arange(max_p, dtype=torch.int32, device=self.device).view(
            1, 1, max_p, 1
        )
        valid_page_mask = page_idx < num_pages_vec.view(self.batch_size, 1, 1, 1)
        m_f = torch.where(valid_page_mask, m_f, torch.zeros_like(m_f))
        M_f = torch.where(valid_page_mask, M_f, torch.zeros_like(M_f))

        q_f = query.float().view(
            self.batch_size, self.num_kv_heads, self.gqa_group_size, self.head_dim
        )
        q_pos = F.relu(q_f)
        q_neg = -F.relu(-q_f)  # min(q, 0)
        q_cat = torch.cat([q_pos, q_neg], dim=-1)  # [B, 2, 16, 256]
        bounds_cat = torch.cat([M_f, m_f], dim=-1)  # [B, 2, max_p, 256]

        ub = torch.matmul(q_cat, bounds_cat.transpose(-1, -2)) * self.sm_scale
        ub = ub.masked_fill(
            ~valid_page_mask.transpose(-1, -2), float("-inf")
        )  # [B, 2, 16, max_p]
        return ub.reshape(self.batch_size, self.num_qo_heads, max_p)

    def compute_anchor_lse(
        self,
        query: torch.Tensor,
        sink_pages: int = 4,
        recent_pages: int = 28,
    ) -> torch.Tensor:
        """Compute exact anchor log-partition ``l_{t,anchor}^(h)`` (`[B, 32] float32`)."""
        if query.ndim == 4:
            query = query.squeeze(1) if query.shape[1] == 1 else query.squeeze(2)
        q_grp = query.float().view(
            self.batch_size, self.num_kv_heads, self.gqa_group_size, self.head_dim
        )
        num_pages_vec = self.num_valid_pages_tensor()
        out_lse = torch.zeros(
            (self.batch_size, self.num_qo_heads),
            dtype=torch.float32,
            device=self.device,
        )

        for b in range(self.batch_size):
            seq_len = int(self.seq_lens[b].item())
            n_p = int(num_pages_vec[b].item())
            if seq_len == 0:
                out_lse[b].fill_(float("-inf"))
                continue
            if n_p <= sink_pages + recent_pages:
                anc_logical = torch.arange(n_p, dtype=torch.long, device=self.device)
            else:
                s_idx = torch.arange(
                    min(sink_pages, n_p), dtype=torch.long, device=self.device
                )
                r_start = max(int(s_idx.numel()), n_p - recent_pages)
                r_idx = torch.arange(r_start, n_p, dtype=torch.long, device=self.device)
                anc_logical = torch.cat([s_idx, r_idx], dim=0)

            phys = self.page_table[b, anc_logical].long()  # [P_anc]
            if self.kv_mode == "bfloat16":
                k_anc = self.k_cache[phys].float()  # [P_anc, 2, 16, 128]
            else:
                assert self.k_scale is not None
                k_fp4 = self.k_cache[phys].reshape(-1, self.head_dim // 2)
                ks_u8 = (
                    self.k_scale[phys]
                    .view(torch.uint8)
                    .reshape(-1, self.head_dim // 16)
                )
                k_anc = (
                    flashinfer.nvfp4_kv_dequantize(
                        k_fp4,
                        ks_u8,
                        self.unit_global_scale,
                        output_dtype=torch.bfloat16,
                    )
                    .float()
                    .view(-1, self.num_kv_heads, self.page_size, self.head_dim)
                )

            # [2, P_anc * 16, 128]
            k_anc_flat = k_anc.permute(1, 0, 2, 3).reshape(
                self.num_kv_heads, -1, self.head_dim
            )
            logits = (
                torch.matmul(q_grp[b], k_anc_flat.transpose(-1, -2)) * self.sm_scale
            )  # [2, 16, P_anc*16]

            # Mask unwritten slots on the final tail page if seq_len % 16 != 0
            tail_rem = seq_len % self.page_size
            if tail_rem != 0 and int(anc_logical[-1].item()) == n_p - 1:
                invalid_tail = self.page_size - tail_rem
                logits[..., -invalid_tail:] = float("-inf")

            out_lse[b] = torch.logsumexp(logits, dim=-1).reshape(self.num_qo_heads)

        return out_lse

    def score_pages_quest(
        self,
        query: torch.Tensor,
        gate: torch.Tensor | None = None,
        q_head_weights: torch.Tensor | None = None,
        sink_pages: int = 4,
        recent_pages: int = 28,
        pin_anchors: bool = True,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Compute per-KV-head Quest page scores ``[B, 2, max_valid_pages]`` (`float32`).

        Implements the Task-4 Architecture Spec's **Gate-Weighted Anchor-Normalized Softmax-Margin Max**:
        ``S_p^(g)(x_t) = max_{h in G_g} [U_p^(h)(q_tilde) - l_{t,anchor}^(h) + log(w_{l,h} * gamma_{t,h} + eps)]``.
        """
        ub = self.quest_page_upper_bounds(query)  # [B, 32, max_p]
        max_p = ub.shape[-1]

        if sink_pages + recent_pages > 0:
            anc_lse = self.compute_anchor_lse(
                query, sink_pages=sink_pages, recent_pages=recent_pages
            ).unsqueeze(-1)  # [B, 32, 1]
        else:
            anc_lse = torch.zeros(
                (self.batch_size, self.num_qo_heads, 1),
                dtype=torch.float32,
                device=self.device,
            )

        if gate is not None:
            g_t = gate.float().view(
                self.batch_size, self.num_qo_heads, self.head_dim
            )
            gamma = g_t.norm(p=2, dim=-1) / math.sqrt(float(self.head_dim))  # [B, 32]
        else:
            gamma = torch.ones(
                (self.batch_size, self.num_qo_heads),
                dtype=torch.float32,
                device=self.device,
            )

        if q_head_weights is not None:
            w_lh = (
                q_head_weights.float()
                .to(self.device)
                .view(1, self.num_qo_heads)
            )
            gamma = gamma * w_lh

        head_bias = torch.log(gamma + eps).unsqueeze(-1)  # [B, 32, 1]
        margin = ub - anc_lse + head_bias  # [B, 32, max_p]
        group_scores = (
            margin.view(
                self.batch_size, self.num_kv_heads, self.gqa_group_size, max_p
            )
            .amax(dim=2)
            .contiguous()
        )  # [B, 2, max_p]

        if pin_anchors and (sink_pages > 0 or recent_pages > 0):
            num_pages_vec = self.num_valid_pages_tensor()
            for b in range(self.batch_size):
                n_p = int(num_pages_vec[b].item())
                if n_p == 0:
                    continue
                if sink_pages > 0:
                    group_scores[b, :, : min(sink_pages, n_p)] = 1.0e6
                if recent_pages > 0:
                    r0 = max(0, n_p - recent_pages)
                    group_scores[b, :, r0:n_p] = 1.0e6

        return group_scores

    def select_topk_page_tables_2b(
        self,
        page_scores: torch.Tensor,
        top_k_pages: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select independent per-KV-head top-``k`` physical page tables in ``2*B`` layout.

        Uses ``flashinfer.top_k_page_table_transform`` and guarantees that whenever a sequence has
        a partially filled causal tail page (``seq_len % 16 != 0``), that partial tail page is
        placed at the **final valid page slot** of ``block_tables_2b`` so ``xqa`` never reads
        unwritten padding slots or truncates a full 16-token page.
        """
        if top_k_pages <= 0:
            raise ValueError(f"top_k_pages must be >= 1, got {top_k_pages}")

        b2 = self.batch_size * self.num_kv_heads
        if page_scores.ndim == 3:
            if page_scores.shape[:2] != (self.batch_size, self.num_kv_heads):
                raise ValueError(
                    f"Expected page_scores shape [B={self.batch_size}, 2, P], got {tuple(page_scores.shape)}"
                )
            scores_2b = page_scores.reshape(b2, page_scores.shape[2]).contiguous()
        elif page_scores.ndim == 2 and page_scores.shape[0] == b2:
            scores_2b = page_scores.contiguous()
        else:
            raise ValueError(
                f"Expected page_scores shape [{self.batch_size}, {self.num_kv_heads}, P] or [{b2}, P], "
                f"got {tuple(page_scores.shape)}"
            )

        max_cols = scores_2b.shape[1]
        src_pt_2b = self.build_src_page_table_2b(max_logical_pages=max_cols)

        seq_lens_2b = self.seq_lens.repeat_interleave(self.num_kv_heads)  # [2*B]
        num_pages_2b = (seq_lens_2b + (self.page_size - 1)) // self.page_size
        k_eff = min(int(top_k_pages), max_cols)

        tail_rems_2b = seq_lens_2b % self.page_size
        has_partial_tail = bool((tail_rems_2b != 0).any().item())

        if not has_partial_tail:
            raw_topk = flashinfer.top_k_page_table_transform(
                scores_2b, src_pt_2b, num_pages_2b, k_eff
            )
            sel_pages_2b = torch.minimum(
                num_pages_2b,
                torch.full_like(num_pages_2b, k_eff),
            )
            sparse_lens_2b = sel_pages_2b * self.page_size
            safe_tables_2b = torch.where(
                raw_topk >= 0, raw_topk, torch.zeros_like(raw_topk)
            )
            return safe_tables_2b, sparse_lens_2b

        # General path supporting arbitrary partial tail pages (seq_len % 16 != 0) mixed across batch:
        num_full_2b = seq_lens_2b // self.page_size
        # For rows with a partial tail page, reserve 1 slot for the tail page and select k_eff - 1 full pages;
        # for rows with no partial tail page, all num_full_2b == num_pages_2b pages are full!
        out_tables = torch.zeros((b2, k_eff), dtype=torch.int32, device=self.device)
        sparse_lens_2b = torch.zeros((b2,), dtype=torch.int32, device=self.device)

        if k_eff > 1 and int(num_full_2b.max().item()) > 0:
            # First gather top k_eff full pages for aligned rows and top (k_eff - 1) full pages for partial-tail rows.
            topk_full_k = flashinfer.top_k_page_table_transform(
                scores_2b, src_pt_2b, num_full_2b, k_eff
            )
            topk_full_km1 = flashinfer.top_k_page_table_transform(
                scores_2b, src_pt_2b, num_full_2b, k_eff - 1
            )
        else:
            topk_full_k = None
            topk_full_km1 = None

        for row in range(b2):
            s_len = int(seq_lens_2b[row].item())
            if s_len == 0:
                continue
            rem = s_len % self.page_size
            n_full = s_len // self.page_size
            if rem == 0:
                if k_eff == 1:
                    # Pick argmax among full pages
                    best_idx = int(scores_2b[row, :n_full].argmax().item())
                    out_tables[row, 0] = src_pt_2b[row, best_idx]
                    sparse_lens_2b[row] = self.page_size
                else:
                    assert topk_full_k is not None
                    n_sel = min(k_eff, n_full)
                    out_tables[row, :n_sel] = topk_full_k[row, :n_sel]
                    sparse_lens_2b[row] = n_sel * self.page_size
            else:
                tail_phys = src_pt_2b[row, n_full]
                if k_eff == 1 or n_full == 0:
                    out_tables[row, 0] = tail_phys
                    sparse_lens_2b[row] = rem
                else:
                    assert topk_full_km1 is not None
                    n_sel_full = min(k_eff - 1, n_full)
                    out_tables[row, :n_sel_full] = topk_full_km1[row, :n_sel_full]
                    out_tables[row, n_sel_full] = tail_phys
                    sparse_lens_2b[row] = n_sel_full * self.page_size + rem

        out_tables = torch.where(
            out_tables >= 0, out_tables, torch.zeros_like(out_tables)
        )
        return out_tables, sparse_lens_2b

    def _compute_nvfp4_exact_lse_2b(
        self,
        q_2b: torch.Tensor,
        block_tables_2b: torch.Tensor,
        sparse_seq_lens_2b: torch.Tensor,
        page_chunk: int = 256,
    ) -> torch.Tensor:
        """Compute exact natural-log LSE ``[2*B, 16] float32`` over selected NVFP4 key pages only.

        Streams in ``page_chunk`` tiles (`256 pages = 4,096 tokens -> 1 MiB BF16`) via online
        log-sum-exp so transient memory is negligible even at ``top_k = 16,384`` tokens.
        """
        (k_1kv, _), (ks_1kv, _) = self._kv_views_1kv()
        assert ks_1kv is not None
        b2 = q_2b.shape[0]
        total_k_pages = block_tables_2b.shape[1]
        q_f = q_2b.float()  # [2*B, 16, 128]

        running_lse = torch.full(
            (b2, self.gqa_group_size),
            float("-inf"),
            dtype=torch.float32,
            device=self.device,
        )

        for p0 in range(0, total_k_pages, page_chunk):
            p1 = min(p0 + page_chunk, total_k_pages)
            pt_slice = block_tables_2b[:, p0:p1].long()  # [2*B, P_chunk]
            k_sel_fp4 = k_1kv[pt_slice, 0].reshape(-1, self.head_dim // 2)
            ks_sel_u8 = (
                ks_1kv[pt_slice, 0]
                .view(torch.uint8)
                .reshape(-1, self.head_dim // 16)
            )
            k_deq = flashinfer.nvfp4_kv_dequantize(
                k_sel_fp4,
                ks_sel_u8,
                self.unit_global_scale,
                output_dtype=torch.bfloat16,
            ).view(b2, (p1 - p0) * self.page_size, self.head_dim)

            logits = (
                torch.bmm(q_f, k_deq.float().transpose(1, 2)) * self.sm_scale
            )  # [2*B, 16, T_chunk]
            del k_deq
            tok_pos = torch.arange(
                p0 * self.page_size,
                p1 * self.page_size,
                dtype=torch.int32,
                device=self.device,
            ).unsqueeze(0)
            valid = tok_pos < sparse_seq_lens_2b.unsqueeze(1)
            logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
            chunk_lse = torch.logsumexp(logits, dim=-1)  # [2*B, 16]
            running_lse = torch.logaddexp(running_lse, chunk_lse)

        return running_lse

    def decode_with_page_tables_2b(
        self,
        query: torch.Tensor,
        block_tables_2b: torch.Tensor,
        sparse_seq_lens_2b: torch.Tensor,
        return_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute ``2*B`` (`16Q:1KV`) independent per-KV-head sparse paged decode on ``sm_120``.

        * When ``return_lse=False``: dispatches directly to ``flashinfer.decode.trtllm_batch_decode_with_kv_cache``
          (``xqa`` backend on ``sm_120``) in both ``bfloat16`` and ``nvfp4`` KV modes.
        * When ``return_lse=True``:
          - In ``bfloat16`` mode: executes ``flashinfer.BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)``
            with ``return_lse=True`` and rescales FlashInfer's base-2 ``lse`` by ``ln(2)`` into exact natural-log LSE.
          - In ``nvfp4`` mode: executes ``xqa`` directly on packed NVFP4 paged KV for ``out`` and computes
            exact natural-log LSE over only the selected NVFP4 key pages.
        """
        if query.ndim == 4:
            query = query.squeeze(1) if query.shape[1] == 1 else query.squeeze(2)
        if query.dtype != torch.bfloat16:
            query = query.to(torch.bfloat16)
        if query.shape != (self.batch_size, self.num_qo_heads, self.head_dim):
            raise ValueError(
                f"Expected query shape {(self.batch_size, self.num_qo_heads, self.head_dim)}, "
                f"got {tuple(query.shape)}"
            )

        b2 = self.batch_size * self.num_kv_heads
        q_2b = query.reshape(b2, self.gqa_group_size, self.head_dim).contiguous()
        kv_1kv, kv_sf_1kv = self._kv_views_1kv()
        max_sparse_len = max(
            self.page_size, int(block_tables_2b.shape[1] * self.page_size)
        )

        if return_lse and self.kv_mode == "bfloat16":
            if self._bf16_lse_wrapper is None:
                self._bf16_lse_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace_buffer,
                    kv_layout="HND",
                    use_tensor_cores=True,
                )
            num_pages_row = (sparse_seq_lens_2b + (self.page_size - 1)) // self.page_size
            indptr = torch.zeros((b2 + 1,), dtype=torch.int32, device=self.device)
            indptr[1:] = torch.cumsum(num_pages_row, dim=0)
            total_indices = int(indptr[-1].item())
            if num_pages_row.min().item() == num_pages_row.max().item():
                n_col = int(num_pages_row[0].item())
                indices = block_tables_2b[:, :n_col].reshape(-1).contiguous()
            else:
                idx_chunks = [
                    block_tables_2b[r, : int(num_pages_row[r].item())]
                    for r in range(b2)
                ]
                indices = (
                    torch.cat(idx_chunks, dim=0).contiguous()
                    if total_indices > 0
                    else torch.empty((0,), dtype=torch.int32, device=self.device)
                )
            last_page_len = torch.where(
                sparse_seq_lens_2b > 0,
                ((sparse_seq_lens_2b - 1) % self.page_size) + 1,
                torch.zeros_like(sparse_seq_lens_2b),
            )
            self._bf16_lse_wrapper.plan(
                indptr,
                indices,
                last_page_len,
                num_qo_heads=self.gqa_group_size,
                num_kv_heads=1,
                head_dim=self.head_dim,
                page_size=self.page_size,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
            )
            out_2b, lse_base2 = self._bf16_lse_wrapper.run(
                q_2b, kv_1kv, return_lse=True
            )
            lse_ln = (lse_base2.float() * _LN2).view(
                self.batch_size, self.num_qo_heads
            )
            return (
                out_2b.view(self.batch_size, self.num_qo_heads, self.head_dim),
                lse_ln,
            )

        out_2b = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q_2b,
            kv_cache=kv_1kv,
            kv_cache_sf=kv_sf_1kv,
            workspace_buffer=self.workspace_buffer,
            block_tables=block_tables_2b,
            seq_lens=sparse_seq_lens_2b,
            max_seq_len=max_sparse_len,
            bmm1_scale=self.sm_scale,
            kv_layout="HND",
            return_lse=False,
        )
        assert isinstance(out_2b, torch.Tensor)
        out = out_2b.view(self.batch_size, self.num_qo_heads, self.head_dim)

        if not return_lse:
            return out, None

        lse_2b = self._compute_nvfp4_exact_lse_2b(
            q_2b=q_2b,
            block_tables_2b=block_tables_2b,
            sparse_seq_lens_2b=sparse_seq_lens_2b,
        )
        return out, lse_2b.view(self.batch_size, self.num_qo_heads)

    def decode_sparse(
        self,
        query: torch.Tensor,
        top_k_pages: int | None = None,
        top_k_tokens: int | None = None,
        page_scores: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        q_head_weights: torch.Tensor | None = None,
        sink_pages: int = 4,
        recent_pages: int = 28,
        pin_anchors: bool = True,
        return_lse: bool = False,
    ) -> SparseDecodeResult:
        """Score (or accept pre-computed router scores), select ``2*B`` top-``k`` page tables, and run ``xqa``."""
        if top_k_pages is None:
            if top_k_tokens is None:
                raise ValueError("Specify either top_k_pages or top_k_tokens.")
            top_k_pages = max(1, int(top_k_tokens) // self.page_size)

        if page_scores is None:
            page_scores = self.score_pages_quest(
                query=query,
                gate=gate,
                q_head_weights=q_head_weights,
                sink_pages=sink_pages,
                recent_pages=recent_pages,
                pin_anchors=pin_anchors,
            )

        block_tables_2b, sparse_lens_2b = self.select_topk_page_tables_2b(
            page_scores=page_scores,
            top_k_pages=top_k_pages,
        )
        out, lse = self.decode_with_page_tables_2b(
            query=query,
            block_tables_2b=block_tables_2b,
            sparse_seq_lens_2b=sparse_lens_2b,
            return_lse=return_lse,
        )
        return SparseDecodeResult(
            output=out,
            lse=lse,
            block_tables_2b=block_tables_2b,
            sparse_seq_lens_2b=sparse_lens_2b,
        )

    def decode_dense(
        self,
        query: torch.Tensor,
        return_lse: bool = False,
    ) -> SparseDecodeResult:
        """Execute full dense paged decode across all cached tokens via the identical ``2*B`` engine."""
        max_p = max(1, int(self.num_valid_pages_tensor().max().item()))
        block_tables_2b = self.build_src_page_table_2b(max_logical_pages=max_p)
        seq_lens_2b = self.seq_lens.repeat_interleave(self.num_kv_heads)
        out, lse = self.decode_with_page_tables_2b(
            query=query,
            block_tables_2b=block_tables_2b,
            sparse_seq_lens_2b=seq_lens_2b,
            return_lse=return_lse,
        )
        return SparseDecodeResult(
            output=out,
            lse=lse,
            block_tables_2b=block_tables_2b,
            sparse_seq_lens_2b=seq_lens_2b,
        )
