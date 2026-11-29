"""Shared helpers for the layer benchmark (bench_layers.py) and the synthetic-task training (train_synth.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def cap_vram(torch, headroom_gb):
    """Limit the caching allocator to the physical VRAM that is free now (minus headroom). Under WSL2 the driver
    otherwise spills allocations beyond VRAM into system RAM (sysmem fallback): no OOM, but meaningless timings."""
    free, total = torch.cuda.mem_get_info()
    frac = max(0.05, (free - headroom_gb * 2 ** 30) / total)
    torch.cuda.set_per_process_memory_fraction(frac)
    return frac * total
