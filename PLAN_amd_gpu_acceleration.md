# Coding Agent Plan: AMD GPU Acceleration (incl. Strix Halo / RDNA 3.5)

## Context and Objective

The current MMM codebase only supports NVIDIA GPUs via CUDA (PyTorch `cuda` device,
CuPy with `cupy-cuda12x`, and `nvidia-smi` subprocess calls). This plan extends it
to support AMD GPUs via ROCm, with explicit handling for the Strix Halo / Ryzen AI Max
APU family (architecture codename `gfx1151`, RDNA 3.5).

Read `mmm/optimized_processor.py` and `mmm/turbo_analysis.py` in full before writing
any code — all patterns (class structure, fallback behaviour, print formatting) must
remain consistent.

---

## AMD GPU Stack — What the Coding Agent Needs to Know

### ROCm / HIP

ROCm is AMD's GPU compute platform. It provides a HIP (Heterogeneous-computing
Interface for Portability) translation layer that maps CUDA API calls to AMD GPU
hardware. Critically:

- `torch.cuda.is_available()` returns `True` on ROCm-enabled PyTorch — the same
  `torch.cuda.*` namespace is used. No separate `torch.hip.*` is needed.
- `torch.device("cuda")` works on ROCm PyTorch and dispatches to the AMD GPU.
- To distinguish AMD from NVIDIA at runtime: `torch.version.hip is not None`
  returns `True` only when PyTorch was built against ROCm.

### CuPy on ROCm

CuPy provides a NumPy/SciPy-compatible GPU array API. On AMD hardware:
- Install with: `pip install cupy-rocm-7-0`  (for ROCm 7.0)
  or via AMD's index: `pip install amd-cupy --extra-index-url https://pypi.amd.com/rocm-7.0.2/simple`
- Once installed, `import cupy as cp` works identically — CuPy auto-translates
  CUDA calls to HIP internally. No code changes needed in existing CuPy paths.

### Strix Halo (gfx1151) Specifics

Strix Halo is AMD's Ryzen AI Max 300-series APU. Its GPU is RDNA 3.5, identified
as `gfx1151`. Key differences from a discrete GPU:

1. **Unified memory** — there is no dedicated VRAM pool. The GPU shares system
   DRAM. `torch.cuda.get_device_properties(0).total_memory` returns the GPU
   memory pool size (set in BIOS), not total system RAM.
2. **HSA_OVERRIDE_GFX_VERSION** — some ROCm userspace builds do not include
   pre-compiled kernels for gfx1151. Setting the environment variable
   `HSA_OVERRIDE_GFX_VERSION=11.5.1` instructs the ROCm runtime to use
   gfx1101-compatible kernels (safe for audio workloads — no numerical
   precision difference).
3. **ROCm version requirement** — ROCm 7.2+ is required for production gfx1151
   support. ROCm 7.0 requires the HSA_OVERRIDE workaround.
4. **amd-smi / rocm-smi** — replaces `nvidia-smi`. Use `amd-smi` (preferred on
   ROCm 7+) or `rocm-smi` (available on all ROCm versions) for device queries.
5. **BIOS VRAM allocation** — the GPU memory pool must be pre-allocated in BIOS
   (typically 8–24 GB on a 64/128 GB system). This does not affect code but
   affects how much memory can be used; the code should read the allocated pool
   size from `torch.cuda.get_device_properties()` and not assume a fixed amount.

### ROCm version detection

```python
import subprocess
result = subprocess.run(["rocminfo"], capture_output=True, text=True)
# Look for "gfx1151" in output to confirm Strix Halo
```

---

## Files to Create

### 1. `mmm/gpu/__init__.py`

Empty module init — just the docstring:
```python
"""AMD and NVIDIA GPU backend abstraction for MMM."""
```

### 2. `mmm/gpu/backend.py`

The central GPU abstraction layer. All GPU-specific code in `optimized_processor.py`
and `turbo_analysis.py` must be refactored to call this module instead of touching
torch/cupy directly.

#### Full specification:

```python
"""
GPU backend abstraction — detects NVIDIA CUDA, AMD ROCm, or CPU-only
and exposes a unified API used throughout MMM.
"""

import os
import subprocess
import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)
```

##### Constants / detection at import time

Perform all detection once at module load. Store results in module-level constants:

```
GPU_VENDOR    : str   — "nvidia", "amd", or "none"
GPU_ARCH      : str   — e.g. "gfx1151", "sm_89", or "unknown"
GPU_NAME      : str   — human-readable device name
GPU_AVAILABLE : bool  — True if any GPU is usable
GPU_VRAM_GB   : float — allocated GPU memory in GB (0.0 if CPU-only)
IS_STRIX_HALO : bool  — True when gfx1151 is detected
TORCH_DEVICE  : str   — "cuda" if GPU available, else "cpu"
```

Detection logic (run in order, stop at first success):

```
Step 1 — Try torch:
  try:
      import torch
      if torch.cuda.is_available():
          props = torch.cuda.get_device_properties(0)
          GPU_NAME = props.name
          GPU_VRAM_GB = props.total_memory / 1024**3
          TORCH_DEVICE = "cuda"
          GPU_AVAILABLE = True
          if torch.version.hip is not None:
              GPU_VENDOR = "amd"
              GPU_ARCH = _get_rocm_arch()   # see helper below
          else:
              GPU_VENDOR = "nvidia"
              GPU_ARCH = f"sm_{props.major}{props.minor}"
  except ImportError:
      GPU_AVAILABLE = False

Step 2 — Set IS_STRIX_HALO:
  IS_STRIX_HALO = (GPU_ARCH == "gfx1151")
```

##### Function: `_get_rocm_arch() -> str`

```
Run rocminfo and parse for the first "gfx\d+" string.
Return it as a string, e.g. "gfx1151".
If rocminfo is not available, return "unknown".
Use subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=5).
Search output with re.search(r'(gfx\d+)', result.stdout).
```

##### Function: `configure_strix_halo() -> None`

Call this function ONCE at MMM startup when `IS_STRIX_HALO` is True.
It configures the environment so ROCm kernels dispatch correctly.

```
1. If HSA_OVERRIDE_GFX_VERSION is not already set:
       os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.5.1"
       logger.info("Set HSA_OVERRIDE_GFX_VERSION=11.5.1 for gfx1151 (Strix Halo)")

2. Set GPU memory pool behaviour for unified memory:
   try:
       import torch
       # Allow PyTorch to use up to 90% of the allocated pool.
       # On Strix Halo this avoids OOM when the GPU and CPU share DRAM.
       torch.cuda.set_per_process_memory_fraction(0.90, device=0)
   except Exception as e:
       logger.debug(f"Could not set memory fraction: {e}")

3. Log the BIOS-allocated pool size so the user knows what is available:
   logger.info(f"Strix Halo GPU pool: {GPU_VRAM_GB:.1f} GB allocated in BIOS")
```

##### Function: `get_device_summary() -> dict`

Returns a dict suitable for printing in the startup banner and for
`optimize_system()` logging. Keys:

```python
{
    "available": bool,
    "vendor": str,          # "nvidia" | "amd" | "none"
    "arch": str,            # "gfx1151" | "sm_89" | "unknown"
    "name": str,
    "vram_gb": float,
    "is_strix_halo": bool,
    "rocm_version": str,    # from rocm-smi or "N/A"
    "driver_version": str,  # from amd-smi/nvidia-smi or "N/A"
}
```

To get `rocm_version`: run `rocm-smi --showdriverversion --csv`, parse output.
Fallback to `rocminfo` header line. If neither available, return "N/A".

To get `driver_version` on AMD: run `amd-smi version` first; if not found,
try `rocm-smi --showdriverversion`. On NVIDIA: existing `nvidia-smi` call.

##### Function: `print_gpu_banner() -> None`

Replaces the existing inline print statements in `optimized_processor.py`.
Format must match the existing emoji-prefixed style:

```
If GPU_AVAILABLE and GPU_VENDOR == "amd":
    print(f"🚀 AMD GPU Detected: {GPU_NAME}")
    print(f"   Architecture: {GPU_ARCH}")
    print(f"   Memory Pool:  {GPU_VRAM_GB:.1f} GB")
    if IS_STRIX_HALO:
        print(f"   Mode: Strix Halo (unified memory, RDNA 3.5)")

elif GPU_AVAILABLE and GPU_VENDOR == "nvidia":
    print(f"🚀 NVIDIA GPU Detected: {GPU_NAME}")
    print(f"   Memory: {GPU_VRAM_GB:.1f} GB")

else:
    print("💻 No GPU detected — CPU-only mode")
```

##### Function: `get_cupy() -> Optional[module]`

Returns the cupy module if available (either ROCm or CUDA version), else None.
The existing code does `try: import cupy as cp` everywhere — replace all those
with a single call to this function.

```python
def get_cupy():
    try:
        import cupy as cp
        return cp
    except ImportError:
        return None
```

No logic needed beyond the try/except — CuPy handles CUDA/ROCm internally.

---

### 3. `mmm/gpu/amd_setup.py`

AMD-specific installation helper and diagnostic tool.

```python
"""
AMD ROCm setup utilities and diagnostics for MMM.
Run directly: python -m mmm.gpu.amd_setup
"""
```

#### Contents

##### Function: `check_rocm_installation() -> dict`

Runs a series of checks and returns a structured report. Each check returns
`{"status": "ok"|"warning"|"error", "message": str}`.

Checks to perform (in order):

```
1. rocminfo available:
   Run ["rocminfo"], check returncode == 0.
   
2. GPU architecture detected:
   Parse gfx arch from rocminfo. Flag if gfx1151 (Strix Halo).
   
3. ROCm version:
   Run ["rocm-smi", "--showdriverversion"], parse version string.
   Warn if version < 7.0.

4. PyTorch ROCm build:
   Import torch, check torch.version.hip is not None.
   Error if torch.cuda.is_available() is False even with ROCm installed
   (this means PyTorch was not built for ROCm).

5. CuPy ROCm available:
   Try import cupy. Check cupy.cuda.runtime.runtimeGetVersion().
   
6. Strix Halo HSA override needed:
   If arch == gfx1151 and ROCm < 7.2:
       Warn that HSA_OVERRIDE_GFX_VERSION=11.5.1 is required.
       Check if it is currently set in os.environ.
   If ROCm >= 7.2:
       Note that override is not required but harmless.
       
7. Unified memory pool size:
   If Strix Halo detected:
       Read from torch.cuda.get_device_properties(0).total_memory.
       Warn if < 4 GB (suggests BIOS allocation is too small).
       Recommend 16–24 GB allocation for audio batch processing.
       
8. Linux kernel version:
   Run ["uname", "-r"], parse version.
   Warn if < 6.8 (ROCm KFD driver fixes for gfx1151 require 6.8+).
```

Returns:
```python
{
    "overall": "ok" | "warning" | "error",
    "checks": [{"name": str, "status": str, "message": str}, ...],
    "recommendations": [str, ...],
}
```

##### Function: `print_setup_report(report: dict) -> None`

Prints the check report in the MMM style (emoji-prefixed, consistent with
the existing `optimize_system()` output format).

##### `if __name__ == "__main__":` block

```python
report = check_rocm_installation()
print_setup_report(report)
```

This allows `python -m mmm.gpu.amd_setup` to be used as a diagnostic command.

---

## Files to Modify

### 4. `mmm/optimized_processor.py`

This file has the most CUDA-specific code. Changes are described in order of
line number (read the file first to confirm exact positions).

#### 4a. Replace top-of-file GPU detection block

Current code (lines ~6–30):
```python
try:
    import cupy as cp
except ImportError:
    cp = None

try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    if GPU_AVAILABLE:
        print(f"🚀 GPU Detected: ...")
except ImportError:
    GPU_AVAILABLE = False
    print("💻 GPU not available, using CPU-only mode")
```

Replace with:
```python
from .gpu.backend import (
    GPU_AVAILABLE, GPU_VENDOR, GPU_NAME, GPU_VRAM_GB,
    IS_STRIX_HALO, TORCH_DEVICE, configure_strix_halo,
    get_cupy, print_gpu_banner,
)

cp = get_cupy()

# Apply Strix Halo environment configuration at import time
if IS_STRIX_HALO:
    configure_strix_halo()

print_gpu_banner()
```

#### 4b. `OptimizedAudioProcessor.__init__`

The print block inside `__init__` duplicates `print_gpu_banner()`.
Remove the three existing GPU-related print lines from `__init__` — the banner
is now printed once at module level.

#### 4c. `GPUAcceleratedWatermarkDetector.__init__`

Replace:
```python
self.device = torch.device("cuda")
print(f"🚀 GPU Watermark Detector Initialized on {torch.cuda.get_device_name()}")
```
With:
```python
self.device = torch.device(TORCH_DEVICE)
print(f"🚀 GPU Watermark Detector: {GPU_NAME} ({GPU_VENDOR.upper()})")
```

Replace:
```python
self.device = None
print("💻 GPU not available, using CPU mode")
```
With:
```python
self.device = None
print(f"💻 GPU not available — CPU mode")
```

#### 4d. `optimize_system()` function

Replace the `nvidia-smi` subprocess block at the bottom:
```python
# Current (NVIDIA only):
result = subprocess.run(["nvidia-smi", "--query-gpu=..."], ...)
```
With a vendor-aware block:
```python
from .gpu.backend import GPU_VENDOR, get_device_summary

summary = get_device_summary()
if GPU_VENDOR == "amd":
    try:
        result = subprocess.run(
            ["amd-smi", "metric", "--gpu", "0"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            print("🎮 AMD GPU Status:")
            # Print first 5 lines only (amd-smi output can be verbose)
            for line in result.stdout.splitlines()[:5]:
                print(f"   {line}")
    except FileNotFoundError:
        # Fall back to rocm-smi if amd-smi is not installed
        try:
            result = subprocess.run(
                ["rocm-smi", "--showmeminfo", "vram"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                print("🎮 AMD GPU Status (rocm-smi):")
                for line in result.stdout.splitlines()[:5]:
                    print(f"   {line}")
        except FileNotFoundError:
            pass
    except Exception:
        pass
elif GPU_VENDOR == "nvidia":
    # Keep existing nvidia-smi block unchanged
    ...
```

---

### 5. `mmm/turbo_analysis.py`

#### 5a. `_detect_gpu_name()` function

Replace entirely with:
```python
def _detect_gpu_name() -> str:
    """Return GPU name, vendor, and architecture for banner display."""
    from .gpu.backend import GPU_AVAILABLE, GPU_NAME, GPU_VENDOR, GPU_ARCH
    if GPU_AVAILABLE:
        return f"{GPU_NAME} ({GPU_VENDOR.upper()}, {GPU_ARCH})"
    return "Not detected (CPU mode)"
```

#### 5b. `_is_gpu_available()` function

Replace entirely with:
```python
def _is_gpu_available() -> bool:
    from .gpu.backend import GPU_AVAILABLE
    return GPU_AVAILABLE
```

#### 5c. `turbo_analysis()` — GPU status line

The existing status line:
```python
"GPU acceleration: " + ("✅ ENABLED" if _is_gpu_available() else "❌ DISABLED (CPU fallback)")
```
Extend to include vendor:
```python
from .gpu.backend import GPU_VENDOR, IS_STRIX_HALO
gpu_label = (
    f"✅ ENABLED ({GPU_VENDOR.upper()}"
    + (" — Strix Halo unified memory" if IS_STRIX_HALO else "")
    + ")"
    if _is_gpu_available() else "❌ DISABLED (CPU fallback)"
)
"GPU acceleration: " + gpu_label
```

---

### 6. `mmm/cli.py`

Locate the `obliterate` and `massacre` command handlers. At the top of each
command's handler function body, add the Strix Halo configuration call so it
runs before any audio processing begins:

```python
from .gpu.backend import IS_STRIX_HALO, configure_strix_halo
if IS_STRIX_HALO:
    configure_strix_halo()
```

Only add this once per command function, guarded by `IS_STRIX_HALO` to avoid
unnecessary calls on non-AMD systems.

---

### 7. `mmm/gpu/__init__.py` exports

```python
from .backend import (
    GPU_AVAILABLE,
    GPU_VENDOR,
    GPU_ARCH,
    GPU_NAME,
    GPU_VRAM_GB,
    IS_STRIX_HALO,
    TORCH_DEVICE,
    configure_strix_halo,
    get_cupy,
    get_device_summary,
    print_gpu_banner,
)

__all__ = [
    "GPU_AVAILABLE", "GPU_VENDOR", "GPU_ARCH", "GPU_NAME", "GPU_VRAM_GB",
    "IS_STRIX_HALO", "TORCH_DEVICE", "configure_strix_halo", "get_cupy",
    "get_device_summary", "print_gpu_banner",
]
```

---

### 8. `requirements.txt`

Append a new comment block after the existing optional neural watermark block:

```
# Optional — AMD ROCm GPU acceleration
# Install ONE of the following depending on your ROCm version:
#   ROCm 7.0:  pip install cupy-rocm-7-0
#   ROCm 7.2:  pip install amd-cupy --extra-index-url https://pypi.amd.com/rocm-7.2.0/simple
#
# PyTorch for ROCm (replaces standard torch):
#   pip install torch torchvision torchaudio \
#       --index-url https://download.pytorch.org/whl/rocm6.2
#
# Strix Halo (gfx1151) — ROCm 7.2+ recommended:
#   Set in environment: HSA_OVERRIDE_GFX_VERSION=11.5.1
#   Required kernel: Linux 6.8+ (KFD driver fixes for gfx1151)
#   Allocate GPU memory pool in BIOS: 16–24 GB recommended
```

---

## Architecture: Call Graph After Changes

```
mmm/cli.py
    │
    ├── configure_strix_halo()   ← mmm/gpu/backend.py
    │
mmm/core/audio_sanitizer.py
    │
mmm/optimized_processor.py
    │
    ├── GPU_AVAILABLE            ← mmm/gpu/backend.py  (module-level constant)
    ├── get_cupy()               ← mmm/gpu/backend.py
    ├── print_gpu_banner()       ← mmm/gpu/backend.py
    └── GPUAcceleratedWatermarkDetector
            └── torch.device(TORCH_DEVICE)   ← "cuda" on both NVIDIA and AMD ROCm

mmm/turbo_analysis.py
    ├── _detect_gpu_name()       ← mmm/gpu/backend.GPU_NAME / GPU_ARCH
    └── _is_gpu_available()      ← mmm/gpu/backend.GPU_AVAILABLE
```

---

## Strix Halo Unified Memory Considerations

Unlike discrete GPUs, Strix Halo shares DRAM between CPU and GPU. This has two
practical implications the code must handle:

### Batch size guidance

In `GPUAcceleratedWatermarkDetector.batch_process_files()`, the comment
`# Adjust based on VRAM` next to `batch_size = 4` must be updated:

```python
# Strix Halo unified memory: batch size is limited by the BIOS-allocated
# GPU pool, not a separate VRAM bank. Default 4 is safe for 8 GB pools.
# Increase to 8 for 16+ GB BIOS allocations.
from .gpu.backend import IS_STRIX_HALO, GPU_VRAM_GB
batch_size = 8 if (IS_STRIX_HALO and GPU_VRAM_GB >= 16) else 4
```

### Memory allocation on load

In `batch_process_files()`, the audio tensors are moved to GPU with
`.to(self.device)`. On Strix Halo this is a zero-copy operation (unified
memory) but PyTorch may still enforce the pool limit. If `GPU_VRAM_GB` is
small (< 8 GB BIOS allocation), pad detection should truncate chunks more
aggressively. Add before the `.to(self.device)` call:

```python
chunk_seconds = 10.0 if (IS_STRIX_HALO and GPU_VRAM_GB < 8) else 30.0
chunk = y[:int(chunk_seconds * sr)]
```

---

## Testing Instructions

Create or append to `mmm/tests/test_gpu_backend.py`:

1. `test_get_device_summary_returns_dict` — always returns a dict with all
   required keys regardless of hardware.
2. `test_gpu_available_bool` — `GPU_AVAILABLE` is a bool.
3. `test_torch_device_string` — `TORCH_DEVICE` is either "cuda" or "cpu".
4. `test_configure_strix_halo_safe_without_amd` — calling `configure_strix_halo()`
   on a non-AMD system does not raise; logs a debug message.
5. `test_get_cupy_returns_module_or_none` — return type is module or NoneType.
6. `test_amd_setup_check_runs` — `check_rocm_installation()` completes without
   exception even when ROCm is absent; returns `{"overall": "error", ...}`.
7. `test_strix_halo_flag_requires_gfx1151` — `IS_STRIX_HALO` is only `True`
   when `GPU_ARCH == "gfx1151"`.

All tests must pass in CPU-only environments (no GPU required to run the suite).

---

## Summary of Changes

| File | Action | Purpose |
|---|---|---|
| `mmm/gpu/__init__.py` | Create | Module package |
| `mmm/gpu/backend.py` | Create | CUDA/ROCm/CPU abstraction, Strix Halo config |
| `mmm/gpu/amd_setup.py` | Create | ROCm diagnostic / setup checker |
| `mmm/optimized_processor.py` | Modify | Replace hardcoded CUDA with backend calls |
| `mmm/turbo_analysis.py` | Modify | Vendor-aware GPU reporting |
| `mmm/cli.py` | Modify | Strix Halo config call at command entry |
| `requirements.txt` | Modify | AMD ROCm install instructions |
| `mmm/tests/test_gpu_backend.py` | Create | Backend unit tests |

---

## Sources

- [AMD Strix Halo system optimization — ROCm Documentation](https://rocm.docs.amd.com/en/latest/how-to/system-optimization/strixhalo.html)
- [PyTorch on ROCm installation](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/3rd-party/pytorch-install.html)
- [PyTorch 2.9 Wheel Variant support expands to ROCm (AMD, 2025)](https://www.amd.com/en/developer/resources/technical-articles/2025/pytorch-2-9-wheel-variant-support-expands-to-rocm.html)
- [Plug-and-Play CuPy on ROCm — ROCm Blogs](https://rocm.blogs.amd.com/artificial-intelligence/cupy-v13/README.html)
- [Upgrading ROCm 7.0 to 7.2 on AMD Strix Halo (gfx1151)](https://tinycomputers.io/posts/upgrading-rocm-7.0-to-7.2-on-amd-strix-halo-gfx1151.html)
- [Self-contained Navi 3 and Strix Halo PyTorch Wheels — TheRock #655](https://github.com/ROCm/TheRock/discussions/655)
