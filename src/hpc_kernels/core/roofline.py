"""Roofline performance modeling for GPU kernel bottleneck analysis."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    """Peak compute and HBM bandwidth specifications for a target accelerator."""

    name: str
    peak_fp32_tflops: float
    peak_fp16_tensor_tflops: float
    hbm_bandwidth_gbs: float

    @property
    def ridge_point_fp32(self) -> float:
        """FP32 arithmetic intensity ridge point (FLOPs / Byte)."""
        return (self.peak_fp32_tflops * 1e3) / self.hbm_bandwidth_gbs

    @property
    def ridge_point_fp16(self) -> float:
        """FP16/BF16 Tensor Core arithmetic intensity ridge point (FLOPs / Byte)."""
        return (self.peak_fp16_tensor_tflops * 1e3) / self.hbm_bandwidth_gbs


HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "H100_PCIE": HardwareSpec(
        name="NVIDIA H100 PCIe 80GB",
        peak_fp32_tflops=51.2,
        peak_fp16_tensor_tflops=756.0,
        hbm_bandwidth_gbs=2039.0,
    ),
    "H100_SXM5": HardwareSpec(
        name="NVIDIA H100 SXM5 80GB",
        peak_fp32_tflops=66.9,
        peak_fp16_tensor_tflops=989.0,
        hbm_bandwidth_gbs=3350.0,
    ),
    "A100_80GB": HardwareSpec(
        name="NVIDIA A100 SXM4 80GB",
        peak_fp32_tflops=19.5,
        peak_fp16_tensor_tflops=312.0,
        hbm_bandwidth_gbs=2039.0,
    ),
    "RTX_4090": HardwareSpec(
        name="NVIDIA GeForce RTX 4090",
        peak_fp32_tflops=82.6,
        peak_fp16_tensor_tflops=330.0,
        hbm_bandwidth_gbs=1008.0,
    ),
    "ASCEND_910B": HardwareSpec(
        name="Huawei Ascend 910B (Da Vinci NPU)",
        peak_fp32_tflops=80.0,
        peak_fp16_tensor_tflops=320.0,
        hbm_bandwidth_gbs=1200.0,
    ),
}


@dataclass(frozen=True)
class RooflineReport:
    """Computed Roofline metrics for a single kernel measurement."""

    hardware: str
    precision: str
    arithmetic_intensity: float
    achieved_tflops: float
    achieved_bandwidth_gbs: float
    roofline_ceiling_tflops: float
    roofline_efficiency_pct: float
    regime: str  # "memory-bound" | "compute-bound"


def analyze_roofline(
    *,
    flops: float,
    bytes_moved: float,
    elapsed_ms: float,
    hardware: HardwareSpec | str = "H100_PCIE",
    precision: str = "fp32",
) -> RooflineReport:
    """Compute achieved throughput, bandwidth, and Roofline efficiency."""
    if flops < 0.0 or bytes_moved <= 0.0 or elapsed_ms <= 0.0:
        raise ValueError("flops must be >= 0, and bytes_moved / elapsed_ms must be > 0")

    hw = HARDWARE_PRESETS[hardware] if isinstance(hardware, str) else hardware
    elapsed_s = elapsed_ms * 1e-3
    ai = flops / bytes_moved
    achieved_tflops = (flops / elapsed_s) / 1e12
    achieved_bw_gbs = (bytes_moved / elapsed_s) / 1e9

    if precision.lower() == "fp8":
        peak_tflops = hw.peak_fp16_tensor_tflops * 2.0
    elif precision.lower() in {"fp16", "bf16", "tensor"}:
        peak_tflops = hw.peak_fp16_tensor_tflops
    elif precision.lower() == "fp32":
        peak_tflops = hw.peak_fp32_tflops
    else:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'fp16', or 'fp8'")

    mem_ceiling_tflops = (hw.hbm_bandwidth_gbs * 1e9 * ai) / 1e12
    ceiling_tflops = min(peak_tflops, mem_ceiling_tflops)
    regime = "memory-bound" if mem_ceiling_tflops < peak_tflops else "compute-bound"
    eff_pct = 100.0 * (achieved_tflops / ceiling_tflops) if ceiling_tflops > 0.0 else 0.0

    return RooflineReport(
        hardware=hw.name,
        precision=precision.lower(),
        arithmetic_intensity=ai,
        achieved_tflops=achieved_tflops,
        achieved_bandwidth_gbs=achieved_bw_gbs,
        roofline_ceiling_tflops=ceiling_tflops,
        roofline_efficiency_pct=eff_pct,
        regime=regime,
    )
