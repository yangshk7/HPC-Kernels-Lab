"""Huawei Ascend 910B (Da Vinci) Unified Buffer (UB) tiling & 32-byte DMA alignment analyzer."""

from __future__ import annotations

from dataclasses import dataclass

ASCEND_UB_ALIGN_BYTES = 32
ASCEND_910B_UB_CAPACITY_BYTES = 262144  # 256 KB per Da Vinci AI Core


def align32(n_bytes: int) -> int:
    """Round byte size up to the 32-byte Ascend Da Vinci DMA / vector block alignment boundary."""
    if n_bytes < 0:
        raise ValueError(f"n_bytes must be non-negative, got {n_bytes}")
    return ((n_bytes + ASCEND_UB_ALIGN_BYTES - 1) // ASCEND_UB_ALIGN_BYTES) * ASCEND_UB_ALIGN_BYTES


@dataclass(frozen=True)
class AscendUBTilingReport:
    """Unified Buffer (UB) capacity, double-buffer queue footprint, and 32B alignment audit."""

    op_name: str
    tile_elements: int
    dtype_bytes: int
    raw_tile_bytes: int
    aligned_tile_bytes: int
    is_32b_aligned: bool
    double_buffer: bool
    buffer_num: int
    num_input_buffers: int
    num_output_buffers: int
    num_scratch_buffers: int
    total_ub_bytes: int
    ub_capacity_bytes: int
    fits_in_ub: bool
    ub_utilization_pct: float
    recommended_max_tile_elements: int


def analyze_ascend_ub_tiling(
    op_name: str,
    tile_elements: int,
    dtype_bytes: int,
    *,
    num_input_buffers: int = 2,
    num_output_buffers: int = 1,
    num_scratch_buffers: int = 2,
    double_buffer: bool = True,
    ub_capacity_bytes: int = ASCEND_910B_UB_CAPACITY_BYTES,
) -> AscendUBTilingReport:
    """Analyze Ascend C ``TQue`` / ``TBuf`` Unified Buffer footprint for a Vector operator.

    Models Da Vinci's explicit 3-stage ``CopyIn -> Compute -> CopyOut`` pipeline:
    - Input (``VECIN``) and output (``VECOUT``) ``TQue`` queues allocate ``BUFFER_NUM``
      ping-pong slots (2 when ``double_buffer=True``, else 1) so MTE2/MTE3 DMA overlaps Compute.
    - Compute scratchpads (``TBuf<TPosition::VECCALC>``) allocate 1 aligned slot per buffer.
    - Every UB allocation is rounded up to a 32-byte DMA/vector block boundary (``align32``).
    """
    if tile_elements <= 0 or dtype_bytes <= 0 or ub_capacity_bytes <= 0:
        raise ValueError("tile_elements, dtype_bytes, and ub_capacity_bytes must be > 0")
    if num_input_buffers < 0 or num_output_buffers < 0 or num_scratch_buffers < 0:
        raise ValueError("Buffer counts must be non-negative")

    buffer_num = 2 if double_buffer else 1
    total_slots = (num_input_buffers + num_output_buffers) * buffer_num + num_scratch_buffers
    if total_slots <= 0:
        raise ValueError("At least one input, output, or scratch buffer is required")

    raw_tile_bytes = tile_elements * dtype_bytes
    aligned_tile_bytes = align32(raw_tile_bytes)
    is_32b_aligned = (raw_tile_bytes % ASCEND_UB_ALIGN_BYTES) == 0

    total_ub_bytes = total_slots * aligned_tile_bytes
    fits_in_ub = total_ub_bytes <= ub_capacity_bytes
    ub_utilization_pct = 100.0 * (total_ub_bytes / float(ub_capacity_bytes))

    max_aligned_slot_bytes = (
        (ub_capacity_bytes // total_slots) // ASCEND_UB_ALIGN_BYTES
    ) * ASCEND_UB_ALIGN_BYTES
    recommended_max_tile_elements = max_aligned_slot_bytes // dtype_bytes

    return AscendUBTilingReport(
        op_name=op_name,
        tile_elements=tile_elements,
        dtype_bytes=dtype_bytes,
        raw_tile_bytes=raw_tile_bytes,
        aligned_tile_bytes=aligned_tile_bytes,
        is_32b_aligned=is_32b_aligned,
        double_buffer=double_buffer,
        buffer_num=buffer_num,
        num_input_buffers=num_input_buffers,
        num_output_buffers=num_output_buffers,
        num_scratch_buffers=num_scratch_buffers,
        total_ub_bytes=total_ub_bytes,
        ub_capacity_bytes=ub_capacity_bytes,
        fits_in_ub=fits_in_ub,
        ub_utilization_pct=ub_utilization_pct,
        recommended_max_tile_elements=recommended_max_tile_elements,
    )
