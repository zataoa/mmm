# Coding Agent Plan: Neural Watermark Disruptor Module

## Overview

This document is a complete, self-contained specification for a coding agent to implement
a new module that extends MMM with techniques drawn from the 2024–2025 academic literature
on attacking cryptographically robust neural audio watermarking systems
(AudioSeal, WavMark, Timbre, and undisclosed proprietary schemes).

The module follows the exact same structural patterns as the existing codebase:
- Classes with `paranoid_mode: bool` and `config: Dict` constructor args
- Per-channel processing inside methods
- All methods return `Dict[str, Any]` with standardised keys
- RMS preservation after every destructive transform
- Graceful degradation when optional dependencies (torch, encodec) are absent

Academic sources for each technique are cited inline. Read the existing modules
`mmm/sanitization/spectral_cleaner.py` and `mmm/sanitization/fingerprint_remover.py`
before writing any code — all patterns must match those files.

---

## Files to Create

### 1. `mmm/sanitization/neural_watermark_disruptor.py`

Main sanitization class. See full specification below.

### 2. `mmm/detection/neural_watermark_detector.py`

Companion detection class. See full specification below.

---

## Files to Modify

### 3. `mmm/sanitization/__init__.py`

Add one import and one export:

```python
from .neural_watermark_disruptor import NeuralWatermarkDisruptor
# append to __all__:
__all__ = ["MetadataCleaner", "SpectralCleaner", "FingerprintRemover", "NeuralWatermarkDisruptor"]
```

### 4. `mmm/detection/__init__.py`

```python
from .neural_watermark_detector import NeuralWatermarkDetector
# append to __all__:
__all__ = ["WatermarkDetector", "MetadataScanner", "StatisticalAnalyzer", "NeuralWatermarkDetector"]
```

### 5. `mmm/core/audio_sanitizer.py`

#### 5a. Add import at top alongside existing detection/sanitization imports:
```python
from ..sanitization.neural_watermark_disruptor import NeuralWatermarkDisruptor
from ..detection.neural_watermark_detector import NeuralWatermarkDetector
```

#### 5b. Instantiate in `AudioSanitizer.__init__` alongside existing modules:
```python
self.neural_disruptor = NeuralWatermarkDisruptor(paranoid_mode, config)
self.neural_detector  = NeuralWatermarkDetector(config)
```

#### 5c. Add Phase 5 in `sanitize_audio()` after Phase 3 (fingerprint removal),
before Phase 4 (paranoid pass):

```python
# Phase 5: Neural watermark disruption
self._info("Phase 5: Neural watermark disruption...")
neural_result = self.neural_disruptor.disrupt(sanitized_audio, self.sample_rate)
sanitized_audio = neural_result["cleaned_audio"]
self.processing_stats["neural_disruption_methods"] = neural_result["methods_applied"]
```

#### 5d. Add deep-scan call in `analyze_file()` alongside existing detectors:
```python
if deep:
    neural_analysis = self.neural_detector.detect(self.audio_data, self.sample_rate)
    analysis["neural_watermarks"] = neural_analysis
```

### 6. `requirements.txt`

Append the following optional-dependency comment block at the end:

```
# Optional — neural watermark disruption (install manually if needed)
# encodec>=0.1.1
# torch>=2.0.0
# torchaudio>=2.0.0
```

---

## Specification: `NeuralWatermarkDisruptor`

File: `mmm/sanitization/neural_watermark_disruptor.py`

### Imports

```python
import logging
import numpy as np
from scipy import signal
from scipy.fft import fft, ifft, fftfreq
from typing import Dict, List, Any, Optional, Callable
import librosa
import soundfile as sf
import io
import tempfile
import os
```

Attempt optional imports at module level with graceful fallback:

```python
try:
    import torch
    import torchaudio
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from encodec import EncodecModel
    from encodec.utils import convert_audio
    _ENCODEC_AVAILABLE = True
except ImportError:
    _ENCODEC_AVAILABLE = False
```

### Class Signature

```python
class NeuralWatermarkDisruptor:
    """
    Disrupts neural and cryptographically robust audio watermarks using
    techniques from AudioMarkBench (NeurIPS 2024) and SoK (2025).

    Attack tiers implemented:
      no-box   : neural_codec_roundtrip, analogue_channel_simulation
      black-box: square_attack (requires external detector callable)
      white-box: pgd_attack (requires AudioSeal decoder weights path)
      overwrite: surrogate_overwrite
      purify   : diffusion_proxy_purification
    """

    def __init__(self, paranoid_mode: bool = False, config: Dict[str, Any] = None):
        self.paranoid_mode = paranoid_mode
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        # Square attack budget: number of random block queries
        self.square_attack_queries = 500 if paranoid_mode else 200
        # PGD: perturbation budget in L-inf norm (roughly inaudible at 1e-3)
        self.pgd_epsilon = 1e-3
        self.pgd_steps   = 50 if paranoid_mode else 20
        # Surrogate overwrite: PRNG seed for surrogate watermark sequence
        self.surrogate_seed = self.config.get("surrogate_seed", 42)
        # Codec bitrate for lossy round-trip (kbps)
        self.codec_bitrate_kbps = self.config.get("codec_bitrate_kbps", 48)
```

### Public Entry Point

```python
def disrupt(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """
    Run all applicable disruption methods in sequence.

    Args:
        audio_data: numpy array shape (N,) mono or (N, C) multi-channel
        sample_rate: integer sample rate

    Returns:
        {
          "cleaned_audio": np.ndarray,
          "methods_applied": List[str],
          "details": List[Dict],
          "quality_metrics": Dict,
        }
    """
```

Implementation steps inside `disrupt()`:

1. Copy input, normalise to (N, C) with `_ensure_stereo(audio_data)`.
2. Record original RMS per channel with `_rms(audio)`.
3. Run `_neural_codec_roundtrip()` — always applied (no-box, most effective).
4. Run `_surrogate_overwrite()` — always applied.
5. Run `_analogue_channel_simulation()` — always applied.
6. If `paranoid_mode`:
   - Run `_diffusion_proxy_purification()`.
   - Run `_square_attack()` if a detector callable is configured.
   - Run `_pgd_attack()` if decoder weights path is configured.
7. Restore RMS to original levels with `_restore_rms()`.
8. Repair non-finite values.
9. Return result dict.

---

### Private Methods — Detailed Specifications

---

#### `_neural_codec_roundtrip`

**Source**: AudioMarkBench NeurIPS 2024, Section 4.2 — "Neural codec attacks
(EnCodec, Opus) are the most effective no-box removal technique across all
tested watermarking systems."

**Algorithm**:

```
If _ENCODEC_AVAILABLE and _TORCH_AVAILABLE:
    1. Convert numpy array to torch.Tensor, shape (1, C, N), float32.
    2. Load EncodecModel.encodec_24khz() (24 kHz model).
       If sample_rate != 24000, resample with torchaudio.functional.resample().
    3. Set model bandwidth to lowest available (1.5 kbps = maximum distortion
       within perceptual tolerance; use 3.0 kbps for quality preservation).
       Use self.codec_bitrate_kbps converted to nearest model bandwidth.
    4. encoded_frames = model.encode(tensor)
    5. decoded = model.decode(encoded_frames)
    6. Resample back to original sample_rate if needed.
    7. Convert back to numpy float32.
else:
    Fallback — simulate via pydub MP3 round-trip:
    1. Write audio to in-memory WAV buffer using soundfile.write().
    2. Load with pydub.AudioSegment.from_wav().
    3. Export to in-memory MP3 buffer at self.codec_bitrate_kbps kbps.
    4. Reload from MP3 buffer.
    5. Convert back to numpy float32.
    6. Resample to original length if length differs (use scipy.signal.resample).
```

**Return**: `{"cleaned_data": np.ndarray, "method": "encodec" or "mp3_fallback"}`

**Why it works**: EnCodec is trained to reconstruct perceptual content only. The
neural watermark lives in the imperceptible residual that the codec discards.
MP3 at low bitrate achieves the same effect via quantisation of DCT coefficients.

---

#### `_surrogate_overwrite`

**Source**: "Yours or Mine? Overwriting Attacks Against Neural Audio Watermarking"
arxiv:2509.05835, 2025. Attack success rate ~100% against AudioSeal/WavMark/Timbre.

**Algorithm**:

```
1. Generate a deterministic pseudo-random binary sequence using numpy RNG
   seeded with self.surrogate_seed.
   Length = audio_data.shape[0].
   Values in {-1, +1}.

2. Shape the sequence to match audio frequency characteristics:
   - Apply 4th-order Butterworth bandpass filter, passband 100 Hz – 18 kHz.
   - This ensures the surrogate occupies the same spectral region as real watermarks.

3. Scale the sequence to an imperceptible amplitude:
   surrogate_amplitude = rms(audio_data) * 0.008   # ~0.8% of signal level

4. Add the surrogate signal to each channel independently.

5. The surrogate occupies the same latent-space "budget" as any embedded
   watermark. The original watermark's decoder now receives a corrupted signal
   that does not decode to its original bitstring.
```

**Return**: `{"cleaned_data": np.ndarray, "surrogate_amplitude": float}`

**Important**: the PRNG seed must be constant and documented. In a real security
research context, a keyed PRNG (HMAC-based) would be used. Use numpy's default_rng
with the seed, not the legacy np.random interface.

---

#### `_analogue_channel_simulation`

**Source**: SoK arxiv:2503.19176, Section 5.3 — "Physical-level distortions:
room re-recording causes catastrophic failure across all tested systems."

**Algorithm**:

Simulate playback-through-speaker-and-re-recording without physical hardware by
applying a synthetic room impulse response (RIR) and ADC/DAC non-linearity.

```
Step 1 — Synthetic RIR generation:
  Use the image-source method (simplified):
  - Generate an exponentially decaying random noise burst:
      t = np.linspace(0, 0.3, int(sample_rate * 0.3))
      rir = np.random.randn(len(t)) * np.exp(-t * 15.0)
  - Apply a slight comb filter to simulate early reflections:
      delay_samples = int(sample_rate * 0.008)   # 8 ms first reflection
      rir[delay_samples:] += 0.3 * rir[:-delay_samples]
  - Normalise to unit peak.

Step 2 — Convolve audio with RIR:
  Use scipy.signal.fftconvolve(channel, rir, mode='same') per channel.

Step 3 — ADC/DAC non-linearity (soft saturation):
  Apply tanh compression at drive=1.02 (same pattern as existing
  preserving_sanitizer.py analog_warmth step):
      output = np.tanh(audio * 1.02) / np.tanh(np.array(1.02))

Step 4 — Simulate microphone high-pass (remove sub-20 Hz):
  Apply 2nd-order Butterworth high-pass at 20 Hz.

Step 5 — Trim to original length (fftconvolve may add samples).
```

**Return**: `{"cleaned_data": np.ndarray, "rir_length_ms": float}`

---

#### `_diffusion_proxy_purification`

**Source**: "Invisible Image Watermarks Are Provably Removable Using Generative AI"
NeurIPS 2024. Audio equivalent: add noise then denoise to purge the watermark
from outside the generative model's learned distribution.

**Algorithm** (no generative model required — proxy via spectral subtraction):

```
1. Estimate the noise floor of the audio:
   noise_floor_estimate = median(|STFT(audio)|) across time frames

2. Add calibrated Gaussian noise at 2× the noise floor:
   noise_std = noise_floor_estimate * 2.0 * (audio_rms / (noise_floor_estimate + 1e-8))
   noisy = audio + np.random.randn(*audio.shape) * noise_std

3. Denoise via Wiener-filter spectral subtraction:
   - Compute STFT of noisy signal.
   - Estimate noise PSD from first 0.1 s (assumed near-silence or consistent texture).
   - Subtract noise PSD with over-subtraction factor beta=1.5:
       S_clean = max(|S_noisy|^2 - beta * noise_psd, 0) ^ 0.5
   - Preserve original phase.
   - Reconstruct via ISTFT.

4. Blend with original at ratio 0.3 (30% denoised, 70% original) to
   preserve perceptual quality:
       output = 0.3 * denoised + 0.7 * audio

The noise-then-denoise cycle moves the audio off the watermark manifold.
The blended output retains musical quality while breaking the decoder's
expectation of the exact signal it encoded.
```

**Return**: `{"cleaned_data": np.ndarray, "snr_estimate_db": float}`

**Only runs when** `paranoid_mode=True`. Gate with a try/except around STFT
operations — if audio is too short, skip gracefully.

---

#### `_square_attack`

**Source**: AudioMarkBench NeurIPS 2024, Section 4.3 — Black-box watermark removal
via the Square Attack (Andriushchenko et al., 2020, adapted for audio).

**Algorithm**:

This method requires an external detector callable. It only runs if
`self.config.get("detector_callable")` is not None.

```
detector: Callable[[np.ndarray, int], float]
  A function that accepts (audio_data, sample_rate) and returns a float
  score ∈ [0, 1] where higher = more confident watermark is present.
  Example: wrap the NeuralWatermarkDetector.score() method.

Parameters:
  epsilon = 0.005        # L-inf perturbation budget per block
  block_size = int(sample_rate * 0.05)  # 50 ms blocks
  n_queries = self.square_attack_queries

Algorithm:
  current_audio = audio.copy()
  current_score = detector(current_audio, sample_rate)

  for query_i in range(n_queries):
      # Pick a random block position
      start = np.random.randint(0, len(current_audio) - block_size)
      block = current_audio[start:start + block_size].copy()

      # Generate random perturbation: square-shaped in time
      delta = np.random.choice([-epsilon, +epsilon], size=block.shape)

      # Apply perturbation
      candidate = current_audio.copy()
      candidate[start:start + block_size] = np.clip(
          block + delta,
          current_audio[start:start + block_size] - epsilon,
          current_audio[start:start + block_size] + epsilon,
      )
      # Clip to valid audio range
      candidate = np.clip(candidate, -1.0, 1.0)

      # Accept if score decreases (watermark confidence goes down)
      new_score = detector(candidate, sample_rate)
      if new_score < current_score:
          current_audio = candidate
          current_score = new_score

      # Early exit if watermark confidence is negligible
      if current_score < 0.1:
          break

  return current_audio
```

**Return**: `{"cleaned_data": np.ndarray, "queries_used": int, "final_score": float,
"initial_score": float}`

**Note for the coding agent**: The detector callable is intentionally decoupled from
this class. The `AudioSanitizer` wires them together at the call site. If no
callable is configured, log a debug message and skip.

---

#### `_pgd_attack`

**Source**: White-box adversarial perturbation using PGD (Madry et al., 2018).
Applicable to AudioSeal whose decoder weights are public on HuggingFace
(facebook/audioseal).

**Algorithm**:

This method only runs if `_TORCH_AVAILABLE` and
`self.config.get("audioseal_decoder_path")` is not None.

```
decoder_path = self.config["audioseal_decoder_path"]

1. Load AudioSeal detector:
   from audioseal import AudioSeal
   detector = AudioSeal.load_detector(decoder_path)
   detector.eval()

2. Convert audio to torch.Tensor x, shape (1, 1, N) or (1, 2, N), requires_grad=False.

3. Initialise perturbation delta = torch.zeros_like(x), requires_grad=True.

4. Optimiser = torch.optim.Adam([delta], lr=self.pgd_epsilon / self.pgd_steps)

5. For step in range(self.pgd_steps):
   a. x_perturbed = x + delta
   b. result, message = detector.detect_watermark(x_perturbed, sample_rate)
      (result is detection probability float)
   c. loss = result   # Minimise detection probability
   d. optimiser.zero_grad()
   e. loss.backward()
   f. optimiser.step()
   g. # Project back into L-inf epsilon ball:
      delta.data = torch.clamp(delta.data, -self.pgd_epsilon, self.pgd_epsilon)
   h. # Keep audio in valid range:
      delta.data = torch.clamp(x + delta.data, -1.0, 1.0) - x

6. x_adversarial = (x + delta).detach().numpy().squeeze()

7. Return x_adversarial as float32 numpy array.
```

**Return**: `{"cleaned_data": np.ndarray, "final_detection_prob": float,
"steps_run": int}`

**Exception handling**: if the audioseal package is not installed, or if
the weights path does not exist, log a warning and return the input unchanged.
Never raise — always degrade gracefully.

---

### Helper Methods

The following helpers follow identical patterns to those in `spectral_cleaner.py`:

```python
def _ensure_stereo(self, audio: np.ndarray) -> np.ndarray:
    """Ensure shape is (N, C). If 1-D, expand to (N, 1)."""

def _rms(self, audio: np.ndarray) -> np.ndarray:
    """Return per-channel RMS, shape (C,)."""

def _restore_rms(self, audio: np.ndarray, original_rms: np.ndarray) -> np.ndarray:
    """Scale each channel so RMS matches original_rms."""

def _repair_nonfinite(self, audio: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf with 0.0."""

def _calculate_snr(self, original: np.ndarray, processed: np.ndarray) -> float:
    """Signal-to-noise ratio in dB between original and processed."""
```

---

## Specification: `NeuralWatermarkDetector`

File: `mmm/detection/neural_watermark_detector.py`

This class provides proxy detection for neural watermarks. Because the actual
encoder/decoder are not available for closed systems, detection is statistical —
it scores the likelihood that a neural watermark is present based on features
that are characteristic of AudioSeal/WavMark-style encoding.

### Class Signature

```python
class NeuralWatermarkDetector:
    """
    Proxy detector for neural watermarking systems (AudioSeal, WavMark, Timbre).

    Uses statistical features that correlate with neural watermark presence:
    - Latent-space phase consistency across the stereo field
    - Unnaturally flat high-frequency spectral envelope
    - MFCC coefficient distribution anomalies
    - Temporal regularity of amplitude modulation
    """

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        self.detection_methods = [
            "stereo_phase_consistency",
            "hf_spectral_flatness",
            "mfcc_distribution",
            "temporal_regularity",
        ]
```

### Public Entry Point

```python
def detect(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    """
    Run all proxy detection methods.

    Returns:
        {
          "detected": bool,
          "overall_confidence": float,      # 0.0 – 1.0
          "method_scores": Dict[str, float],
          "details": List[str],
        }
    """
```

```python
def score(self, audio_data: np.ndarray, sample_rate: int) -> float:
    """
    Convenience method: return overall_confidence as a single float.
    Used as the detector callable in _square_attack().
    """
    return self.detect(audio_data, sample_rate)["overall_confidence"]
```

### Detection Methods

#### `_detect_stereo_phase_consistency`

Neural encoders (especially AudioSeal) embed watermarks that are phase-coherent
across stereo channels because the encoder operates on a mono mix then adds the
watermark identically to both channels. Real stereo recordings have natural
inter-channel phase variation.

```
1. If audio is mono, return score 0.0 (cannot test).
2. Compute STFT of left and right channels separately.
3. Compute inter-channel phase difference: delta_phi = angle(L) - angle(R)
4. Measure consistency: consistency = 1 - std(delta_phi) / pi
   (higher = more phase-locked = more likely to be watermarked)
5. Focus on 200 Hz – 8 kHz range (watermarks are often in mid-band).
6. Return consistency as confidence score, clamped to [0, 1].
```

#### `_detect_hf_spectral_flatness`

AI-generated audio has an unnaturally smooth high-frequency spectral envelope.
Neural watermarks compound this by adding a flat-spectrum signal in the 14–18 kHz
range.

```
1. Compute power spectral density via scipy.signal.welch().
2. Extract HF band: 14,000 – 18,000 Hz.
3. Compute spectral flatness = geometric_mean(PSD) / arithmetic_mean(PSD)
   (Wiener entropy; 0 = tonal, 1 = flat/noise-like).
4. An unusually HIGH flatness in this band (> 0.85) suggests a
   flat-spectrum embedded signal.
5. Return flatness score clamped to [0, 1].
```

#### `_detect_mfcc_distribution`

Watermarked audio shows characteristic MFCC coefficient distributions that
differ from natural music. Specifically, MFCCs 6–12 (upper-mid cepstral
coefficients) have reduced variance in watermarked audio because the encoder
smooths out irregular coefficients during embedding.

```
1. Compute MFCCs using librosa.feature.mfcc(n_mfcc=13).
2. For coefficients 6–12, compute the coefficient of variation (std/mean).
3. Compare to a reference range for natural music: CV ∈ [0.3, 2.0].
4. Score = fraction of coefficients falling outside this range.
5. Return score clamped to [0, 1].
```

#### `_detect_temporal_regularity`

AudioSeal embeds a watermark that is uniform across time (same bit-pattern in
every frame). This manifests as unusually low variance in the short-time energy
envelope compared to natural music.

```
1. Compute short-time RMS energy in 50 ms frames.
2. Compute coefficient of variation of the RMS series.
3. Natural music has high CV (loud passages, quiet passages).
   CV < 0.15 is anomalously regular and suggests a uniform-energy watermark
   component.
4. Score = max(0, 0.15 - CV) / 0.15   (higher score = more regular)
5. Return score clamped to [0, 1].
```

### Aggregate Scoring

```python
overall_confidence = np.mean([
    stereo_phase_score,
    hf_flatness_score,
    mfcc_score,
    temporal_score,
])
detected = overall_confidence > 0.55
```

---

## Integration: Wiring `_square_attack` to the Detector

In `mmm/core/audio_sanitizer.py`, after instantiating both modules, wire the
detector into the disruptor config so the square attack can call it:

```python
self.neural_disruptor = NeuralWatermarkDisruptor(paranoid_mode, {
    **config,
    "detector_callable": self.neural_detector.score,
})
```

This decouples the disruptor from the detector class directly, matching the
dependency-injection style used elsewhere in the codebase.

---

## Testing Instructions

Create `mmm/tests/test_neural_watermark_disruptor.py` (only if a tests/ directory
exists; otherwise skip).

Minimum test cases:
1. `test_disrupt_returns_same_shape` — output shape must match input shape.
2. `test_disrupt_preserves_rms` — output RMS must be within 5% of input RMS.
3. `test_codec_roundtrip_mp3_fallback` — run with encodec unavailable, verify
   the MP3 fallback produces a valid numpy array of the same shape.
4. `test_surrogate_overwrite_deterministic` — same input + same seed → same output.
5. `test_detector_score_range` — `NeuralWatermarkDetector.score()` always returns
   a float in [0.0, 1.0].
6. `test_square_attack_reduces_score` — feed detector-confirmed "watermarked"
   audio (synthesise with surrogate), run square attack, confirm score decreases.

---

## Dependency Notes

- `encodec` is not in `requirements.txt`. The module must function fully without it.
- `torch` / `torchaudio` are optional. All torch code must be guarded by
  `if _TORCH_AVAILABLE:` checks.
- `audioseal` (the Meta package) is optional. The PGD attack silently skips if
  absent.
- All fallback paths must be exercised by the MP3 round-trip test.

---

## Code Quality Requirements

Match the existing codebase exactly on:
- Docstring style: one-line summary, then Args/Returns blocks.
- Logging: `self.logger.debug(...)` for verbose steps, `self.logger.warning(...)`
  for skipped optional features.
- No bare `except:` clauses — always catch `Exception as e` and log the error.
- Type hints on all public method signatures.
- No global state — all configuration through `__init__` parameters.
- Channel loop pattern: iterate `for ch in range(audio.shape[1])`, process
  each channel independently, reconstruct with `np.column_stack(channels)`.

---

## Summary of Attack Coverage After Implementation

| Attack class  | Method                       | Source                        | Requires         |
|---------------|------------------------------|-------------------------------|------------------|
| No-box        | `_neural_codec_roundtrip`    | AudioMarkBench NeurIPS 2024   | pydub (fallback) |
| No-box        | `_analogue_channel_simulation`| SoK arxiv:2503.19176         | scipy            |
| No-box        | `_surrogate_overwrite`       | arxiv:2509.05835              | numpy            |
| No-box        | `_diffusion_proxy_purification`| NeurIPS 2024 (proxy)        | scipy (paranoid) |
| Black-box     | `_square_attack`             | AudioMarkBench NeurIPS 2024   | detector callable|
| White-box     | `_pgd_attack`                | Madry et al. / AudioSeal      | torch + audioseal|
