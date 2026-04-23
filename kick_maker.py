#!/usr/bin/env python3
"""
kick_maker.py - Synthesized kick drum generator
Replicates Max/MSP Kick_101.amxd with 8-point pitch envelope and overdrive~

Usage:
    python kick_maker.py --count 5 --bpm 145 --output-dir ./kicks/
    python kick_maker.py --count 10 --freq1 180 --freq3 40 --variation 0.2
"""

import argparse
import numpy as np
import os
import sys
from pathlib import Path
from scipy import interpolate
from typing import List, Tuple

# Constants
SAMPLE_RATE = 48000
EXPORT_RATE = 44100
MAX_DURATION_MS = 207  # 1/8th note at 145 BPM


class KickSynthesizer:
    """Synthesizes kick drums with pitch envelope and overdrive."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        duration_ms: float = MAX_DURATION_MS,
        bpm: float = 145.0
    ):
        self.sample_rate = sample_rate
        self.duration_ms = duration_ms
        self.bpm = bpm
        self.duration_samples = int((duration_ms / 1000.0) * sample_rate)

    def generate_blend_amount_envelope(
        self,
        blend_amounts: List[float],
        time_points: List[float]
    ) -> np.ndarray:
        """
        Generate blend amount envelope from 5 breakpoints (controls waveshaping intensity).

        Args:
            blend_amounts: List of 5 blend amounts (0-1, where 0=clean, 1=full shaping)
            time_points: Time positions corresponding to the 5 blend amounts (interpolated across full duration)

        Returns:
            Array of blend amounts for each sample (smoothly interpolates between blend_amounts)
        """
        # Use the first 5 time points to define blend amount keyframes
        # Extend beyond that so blending tapers to the last value
        if len(blend_amounts) != 5:
            blend_amounts = [1.0, 1.0, 0.5, 0.0, 0.0]  # Default envelope

        # Map 5 blend amounts to 8 time points by interpolating
        # Assumption: blend amounts change at time points 1, 2, 3, 4, 5 (plus times 6, 7, 8)
        # Create interpolation: time-based keyframes at roughly equal intervals
        blend_time_points = np.array([0, 10, 25, 45, 70])  # ms - evenly spaced through pitch envelope
        blend_time_samples = np.array([int((t / 1000.0) * self.sample_rate) for t in blend_time_points])
        blend_time_samples = np.clip(blend_time_samples, 0, self.duration_samples - 1)

        # Remove duplicates
        unique_indices = np.unique(blend_time_samples, return_index=True)[1]
        unique_times = blend_time_samples[unique_indices]
        unique_amounts = np.array(blend_amounts)[unique_indices]

        # Interpolate across full duration
        interp_func = interpolate.interp1d(
            unique_times, unique_amounts, kind='linear',
            bounds_error=False, fill_value=(unique_amounts[0], unique_amounts[-1])
        )
        all_samples = np.arange(self.duration_samples)
        blend_envelope = interp_func(all_samples)

        return np.clip(blend_envelope, 0.0, 1.0)  # Ensure values stay in [0, 1]

    def generate_drive_envelope(
        self,
        drive_points: List[float],
        time_points: List[float]
    ) -> np.ndarray:
        """
        Generate drive envelope from 8 breakpoints.

        Args:
            drive_points: List of 8 drive breakpoints (0-2.0)
            time_points: Time positions in ms (0 to duration_ms)

        Returns:
            Array of drive amounts for each sample
        """
        # Convert time points to sample positions
        time_samples = np.array([int((t / 1000.0) * self.sample_rate) for t in time_points])
        time_samples = np.clip(time_samples, 0, self.duration_samples - 1)

        # Ensure drive points are positive
        drive_points = np.array([max(0.0, min(2.0, d)) for d in drive_points])

        # Remove duplicate time points if they exist
        unique_indices = np.unique(time_samples, return_index=True)[1]
        unique_times = time_samples[unique_indices]
        unique_drives = drive_points[unique_indices]

        # Linear interpolation
        interp_func = interpolate.interp1d(
            unique_times, unique_drives, kind='linear',
            bounds_error=False, fill_value=(unique_drives[0], unique_drives[-1])
        )
        all_samples = np.arange(self.duration_samples)
        drive_envelope = interp_func(all_samples)

        return drive_envelope

    def generate_pitch_envelope(
        self,
        frequencies: List[float],
        time_points: List[float],
        interpolation_mode: str = "mixed"
    ) -> np.ndarray:
        """
        Generate pitch envelope from frequency breakpoints.

        Args:
            frequencies: List of 8 frequency breakpoints (Hz)
            time_points: Time positions in ms (0 to duration_ms)
            interpolation_mode: "linear", "exponential", or "mixed"

        Returns:
            Array of instantaneous frequencies for each sample
        """
        # Convert time points to sample positions
        time_samples = np.array([int((t / 1000.0) * self.sample_rate) for t in time_points])
        time_samples = np.clip(time_samples, 0, self.duration_samples - 1)

        # Ensure frequencies are positive
        frequencies = np.array([max(20.0, f) for f in frequencies])

        # Create interpolation function - simplified to handle any time layout
        # Remove duplicate time points if they exist
        unique_indices = np.unique(time_samples, return_index=True)[1]
        unique_times = time_samples[unique_indices]
        unique_freqs = frequencies[unique_indices]

        if interpolation_mode == "exponential":
            # Use log space for exponential interpolation
            log_freqs = np.log(unique_freqs)
            interp_func = interpolate.interp1d(
                unique_times, log_freqs, kind='linear',
                bounds_error=False, fill_value=(log_freqs[0], log_freqs[-1])
            )
            all_samples = np.arange(self.duration_samples)
            pitch_envelope = np.exp(interp_func(all_samples))
        elif interpolation_mode == "linear":
            interp_func = interpolate.interp1d(
                unique_times, unique_freqs, kind='linear',
                bounds_error=False, fill_value=(unique_freqs[0], unique_freqs[-1])
            )
            all_samples = np.arange(self.duration_samples)
            pitch_envelope = interp_func(all_samples)
        else:  # mixed mode - exponential for first half, linear for second
            interp_func = interpolate.interp1d(
                unique_times, unique_freqs, kind='linear',
                bounds_error=False, fill_value=(unique_freqs[0], unique_freqs[-1])
            )
            all_samples = np.arange(self.duration_samples)
            pitch_envelope = interp_func(all_samples)

        return pitch_envelope

    def generate_sine_wave(self, pitch_envelope: np.ndarray) -> np.ndarray:
        """
        Generate sine wave with time-varying frequency.

        Args:
            pitch_envelope: Array of instantaneous frequencies

        Returns:
            Audio signal as numpy array
        """
        # Calculate phase accumulation
        phase_increment = pitch_envelope / self.sample_rate
        phase = np.cumsum(phase_increment) * 2 * np.pi

        # Generate sine wave
        signal = np.sin(phase)

        return signal

    def generate_pink_noise(self, num_samples: int) -> np.ndarray:
        """
        Generate pink noise (1/f noise).

        Args:
            num_samples: Number of samples to generate

        Returns:
            Pink noise signal
        """
        # Generate white noise
        white = np.random.randn(num_samples)

        # Apply simple pink filter (approximation)
        # Use running sum algorithm for efficiency
        pink = np.zeros(num_samples)
        b0, b1, b2, b3, b4, b5, b6 = 0, 0, 0, 0, 0, 0, 0

        for i in range(num_samples):
            b0 = 0.99886 * b0 + white[i] * 0.0555179
            b1 = 0.99332 * b1 + white[i] * 0.0750759
            b2 = 0.96900 * b2 + white[i] * 0.1538520
            b3 = 0.86650 * b3 + white[i] * 0.3104856
            b4 = 0.55000 * b4 + white[i] * 0.5329522
            b5 = -0.7616 * b5 - white[i] * 0.0168980
            pink[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white[i] * 0.5362
            b6 = white[i] * 0.115926

        # Normalize
        pink = pink / np.max(np.abs(pink)) * 0.5

        return pink

    def remove_dc_offset(self, signal: np.ndarray) -> np.ndarray:
        """Remove DC offset (bias) from signal."""
        return signal - np.mean(signal)

    def waveshaper(self, signal: np.ndarray, drive: float = 1.0, circuit_blend: dict = None, drive_envelope: np.ndarray = None, blend_amount_envelope: np.ndarray = None) -> np.ndarray:
        """
        Single unified waveshaper with blendable circuits and blend amount envelope (AGGRESSIVE).

        Args:
            signal: Input audio signal
            drive: Base drive amount (0-2.0)
            circuit_blend: Dict of circuit weights, e.g., {'tanh': 1.0} or {'tanh': 0.5, 'sine': 0.5}
            drive_envelope: Time-varying drive modulation (modulates circuit saturation per sample)
            blend_amount_envelope: Time-varying blend amount (0=clean, 1=full shaping)

        Returns:
            Waveshaped signal (blend of clean and shaped based on blend_amount_envelope)
        """
        if circuit_blend is None:
            circuit_blend = {'tanh': 1.0}

        # If drive_envelope provided, modulate drive per-sample
        if drive_envelope is not None:
            driven = signal * drive * drive_envelope
        else:
            driven = signal * drive
        circuits = {}

        # AGGRESSIVE waveshapers - high saturation, hard clipping
        # tanh: heavy saturation
        circuits['tanh'] = np.tanh(driven * 1.5) / 1.5
        circuits['tanh'] = np.clip(circuits['tanh'], -1.0, 1.0)

        # hard_clip: aggressive clipping at ±0.5
        circuits['hard_clip'] = np.clip(driven, -0.5, 0.5)

        # sine: folding with hard boundaries
        circuits['sine'] = np.sin(driven * np.pi / 2)
        circuits['sine'] = np.clip(circuits['sine'], -0.98, 0.98)

        # diode: asymmetric hard saturation
        diode_out = driven.copy()
        pos = np.where(driven >= 0)
        neg = np.where(driven < 0)
        diode_out[pos] = np.clip(1.2 * (1 - np.exp(-driven[pos])), 0, 1.2)
        diode_out[neg] = np.clip(-0.5 * (1 - np.exp(driven[neg] * 0.5)), -0.5, 0)
        circuits['diode'] = np.clip(diode_out, -1.0, 1.0)

        # bit_crush: aggressive quantization
        bit_depth = max(4, int(6 - drive * 0.3))
        quantize_levels = 2 ** bit_depth
        circuits['bit_crush'] = np.round(driven * quantize_levels) / quantize_levels
        circuits['bit_crush'] = np.clip(circuits['bit_crush'], -0.98, 0.98)

        # fold: simple wrapping
        circuits['fold'] = np.mod(driven + 1.0, 2.0) - 1.0
        circuits['fold'] = np.clip(circuits['fold'], -0.95, 0.95)

        # soft_clip: smooth but firm clipping
        circuits['soft_clip'] = np.tanh(driven * 2.0)

        # asymmetric: aggressive on positives, soft on negatives
        asym_out = driven.copy()
        asym_out[pos] = np.clip(driven[pos] * 1.5, -0.8, 1.2)
        asym_out[neg] = np.tanh(driven[neg] * 0.8)
        circuits['asymmetric'] = asym_out

        # Blend circuits based on weights
        output = np.zeros_like(signal)

        # Filter out "amount" key if it exists (it's metadata, not a circuit)
        circuit_dict = {k: v for k, v in circuit_blend.items() if k != 'amount'}
        total_weight = sum(circuit_dict.values())

        for circuit_type, weight in circuit_dict.items():
            if circuit_type in circuits:
                output += circuits[circuit_type] * weight

        output = output / total_weight if total_weight > 0 else output

        # Remove DC offset and normalize
        output = self.remove_dc_offset(output)

        rms = np.sqrt(np.mean(output ** 2))
        if rms > 0.001:
            target_rms = 0.5
            output = output * (target_rms / rms) * 0.9  # Slightly more aggressive scaling

        # Blend between clean signal and shaped signal based on blend_amount_envelope
        if blend_amount_envelope is not None:
            # blend_amount_envelope: 0=clean, 1=fully shaped
            output = signal * (1.0 - blend_amount_envelope) + output * blend_amount_envelope

        return output

    def apply_overdrive(
        self,
        signal: np.ndarray,
        drive: float = 1.25,
        circuit: str = "tanh"
    ) -> np.ndarray:
        """
        Legacy wrapper for backwards compatibility. Uses unified waveshaper.

        Args:
            signal: Input audio signal
            drive: Drive amount (0-2.0)
            circuit: Circuit type (tanh, hard_clip, sine, diode, bit_crush)

        Returns:
            Overdriven signal (normalized)
        """
        circuit_blend = {circuit: 1.0}
        return self.waveshaper(signal, drive=drive, circuit_blend=circuit_blend)

    def apply_amplitude_envelope(
        self,
        signal: np.ndarray,
        attack_hold_ms: float = 164.0,
        decay_ms: float = 43.0
    ) -> np.ndarray:
        """
        Apply multi-stage amplitude envelope with log curves.

        Stages:
        1. 0-26ms: log0.5 curve DOWN from 100% to 30% (transient compression)
        2. 26-52ms: linear curve UP from 30% to 100% (recovery)
        3. 52-103ms: sustain at 100%
        4. 103-207ms: smooth exponential decay (rate controlled by decay_ms)

        Args:
            signal: Input audio signal
            attack_hold_ms: Not used (kept for compatibility)
            decay_ms: Controls decay curve rate (larger = slower, longer-lasting sub)

        Returns:
            Signal with amplitude envelope applied
        """
        num_samples = len(signal)
        envelope = np.zeros(num_samples)

        # Convert time points to samples (at 48kHz)
        t1_samples = int(10 * 48)   # 10ms (snappy attack)
        t2_samples = int(28 * 48)   # 28ms (quick recovery)
        t3_samples = int(85 * 48)   # 85ms (shorter sustain, more time for decay)
        t4_samples = num_samples    # 207ms (end)

        # Stage 1: log0.5 curve DOWN (0-10ms: 100% → 30%, snappy attack)
        stage1_len = t1_samples
        if stage1_len > 0:
            progress = np.linspace(0, 1, stage1_len)
            curve1 = 1.0 * (0.30 ** progress)
            envelope[:stage1_len] = curve1

        # Stage 2: linear curve UP (10-28ms: 30% → 100%, quick recovery)
        stage2_len = t2_samples - t1_samples
        if stage2_len > 0:
            progress = np.linspace(0, 1, stage2_len)
            curve2 = 0.30 + (0.70 * progress)
            envelope[t1_samples:t2_samples] = curve2

        # Stage 3: sustain at 100% (52-103ms)
        stage3_len = t3_samples - t2_samples
        if stage3_len > 0:
            envelope[t2_samples:t3_samples] = 1.0

        # Stage 4: exponential decay (103-207ms), rate controlled by decay_ms
        # decay_ms controls how fast sub fades: smaller = faster, larger = slower/longer
        stage4_len = t4_samples - t3_samples
        if stage4_len > 0:
            progress = np.linspace(0, 1, stage4_len)
            # decay_ms 43 → decay_rate 6.0 (original), 100 → decay_rate 2.58 (slower)
            decay_rate = 6.0 * (43.0 / max(decay_ms, 1.0))
            curve4 = 1.0 * np.exp(-decay_rate * progress)
            envelope[t3_samples:t4_samples] = curve4

        return signal * envelope

    def find_zero_crossing_tail(self, signal: np.ndarray, threshold: float = 0.001) -> int:
        """
        Find natural zero crossing point where signal drops below threshold.

        Args:
            signal: Audio signal
            threshold: Amplitude threshold for silence detection

        Returns:
            Sample index of zero crossing
        """
        # Find where amplitude drops below threshold
        abs_signal = np.abs(signal)
        below_threshold = np.where(abs_signal < threshold)[0]

        if len(below_threshold) == 0:
            return len(signal) - 1

        # Find first sustained region below threshold
        for i in below_threshold:
            if i >= len(signal) - 100:  # Near end
                return i
            # Check if next 100 samples also below threshold
            if np.all(abs_signal[i:i+100] < threshold):
                # Find nearest zero crossing
                segment = signal[i:min(i+100, len(signal))]
                zero_crossings = np.where(np.diff(np.sign(segment)))[0]
                if len(zero_crossings) > 0:
                    return i + zero_crossings[0]
                return i

        return len(signal) - 1

    def synthesize_kick(
        self,
        frequencies: List[float],
        time_points: List[float],
        drive_points: List[float] = None,
        interpolation_mode: str = "mixed",
        noise_mix: float = 0.25,
        overdrive_amount: float = 1.25,
        overdrive_circuit: str = "tanh",
        hold_ms: float = 164.0,
        decay_ms: float = 40.0,
        final_volume_db: float = -6.0
    ) -> np.ndarray:
        """
        Synthesize complete kick drum.

        Args:
            frequencies: 8 frequency breakpoints (Hz)
            time_points: 8 time positions (ms)
            interpolation_mode: Pitch interpolation mode
            noise_mix: Pink noise mix amplitude (0-1)
            overdrive_amount: Overdrive drive (0-2)
            decay_ms: Amplitude decay time
            final_volume_db: Final output level in dB

        Returns:
            Synthesized kick drum audio
        """
        # Generate pitch envelope
        pitch_envelope = self.generate_pitch_envelope(
            frequencies, time_points, interpolation_mode
        )

        # Generate sine wave
        sine_wave = self.generate_sine_wave(pitch_envelope)

        # Add pink noise
        if noise_mix > 0:
            pink_noise = self.generate_pink_noise(self.duration_samples)
            mixed = sine_wave + (pink_noise * noise_mix)
        else:
            mixed = sine_wave

        # Generate drive envelope (or use constant if not specified)
        if drive_points is None:
            drive_points = [overdrive_amount] * 8

        drive_envelope = self.generate_drive_envelope(drive_points, time_points)

        # Determine circuit blend to use
        # If no circuit_blends specified, use default single circuit
        if hasattr(self, '_circuit_blends_from_config') and self._circuit_blends_from_config:
            # Average all 8 blend specs into a single blend for the full signal
            avg_blend = {}
            for circuit_type in ['tanh', 'hard_clip', 'sine', 'diode', 'bit_crush', 'fold', 'soft_clip', 'asymmetric']:
                total_weight = 0
                for blend_spec in self._circuit_blends_from_config:
                    total_weight += blend_spec.get(circuit_type, 0)
                if total_weight > 0:
                    avg_blend[circuit_type] = total_weight / len(self._circuit_blends_from_config)

            if avg_blend:
                circuit_blend = avg_blend
            else:
                circuit_blend = {overdrive_circuit: 1.0}
        else:
            circuit_blend = {overdrive_circuit: 1.0}

        # Generate blend amount envelope if circuit_blends have "amount" metadata
        blend_amount_envelope = None
        if hasattr(self, '_circuit_blends_from_config') and self._circuit_blends_from_config:
            # Extract blend amounts from each blend definition
            blend_amounts = []
            for blend_spec in self._circuit_blends_from_config:
                blend_amounts.append(blend_spec.get('amount', 1.0))

            # Only use if we have 5 amounts (new system)
            if len(blend_amounts) == 5:
                blend_amount_envelope = self.generate_blend_amount_envelope(blend_amounts, time_points)

        # Apply waveshaper with time-varying drive envelope and blend amount envelope
        # Drive envelope modulates circuit saturation (intensity)
        # Blend amount envelope controls whether waveshaping is applied at all (0=clean, 1=shaped)
        final_signal = self.waveshaper(mixed, drive=1.0, circuit_blend=circuit_blend, drive_envelope=drive_envelope, blend_amount_envelope=blend_amount_envelope)

        # Apply amplitude envelope
        enveloped = self.apply_amplitude_envelope(final_signal, attack_hold_ms=hold_ms, decay_ms=decay_ms)

        # Apply final volume
        volume_linear = 10 ** (final_volume_db / 20.0)
        final = enveloped * volume_linear

        # NORMALIZE TO 0dB (peak = 0.99) - consistent across all circuits
        peak = np.max(np.abs(final))
        if peak > 0.001:  # Prevent divide by zero
            final = final * (0.99 / peak)

        return final

    def resample(self, signal: np.ndarray, target_rate: int) -> np.ndarray:
        """
        Resample audio to target sample rate.

        Args:
            signal: Input audio at self.sample_rate
            target_rate: Target sample rate

        Returns:
            Resampled audio
        """
        if self.sample_rate == target_rate:
            return signal

        # Calculate resampling ratio
        ratio = target_rate / self.sample_rate
        new_length = int(len(signal) * ratio)

        # Use linear interpolation
        old_indices = np.arange(len(signal))
        new_indices = np.linspace(0, len(signal) - 1, new_length)
        resampled = np.interp(new_indices, old_indices, signal)

        return resampled


def apply_variation(
    base_frequencies: List[float],
    base_decay: float,
    variation_amount: float,
    seed: int
) -> Tuple[List[float], float]:
    """
    Generate different envelope shapes while maintaining downward pitch trajectory.

    Creates unique 8-point frequency curves with different personalities:
    - Fast drop, smooth tail
    - Multi-step descent
    - Plateau then drop
    - Exponential curve
    - Step-wise drops
    - Smooth exponential
    - Gradual linear descent
    - Bumpy descent (dips and rises within downward trend)

    Args:
        base_frequencies: Base frequency breakpoints [start, ..., end]
        base_decay: Base decay time
        variation_amount: Amount of variation (0-1)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (new_8_point_envelope, varied_decay)
    """
    rng = np.random.RandomState(seed)

    start_freq = base_frequencies[0]
    end_freq = base_frequencies[-1]

    # Choose variation style (8 different approaches)
    style = seed % 8
    varied_freqs = [start_freq]

    if style == 0:
        # Fast drop at start, then gradual
        varied_freqs.append(start_freq * 0.6)
        varied_freqs.append(start_freq * 0.35)
        varied_freqs.extend([start_freq * (0.35 - i*0.02) for i in range(5)])

    elif style == 1:
        # Smooth exponential decay
        for i in range(1, 8):
            ratio = i / 7.0
            freq = start_freq * ((end_freq / start_freq) ** (ratio ** 1.5))
            varied_freqs.append(freq)

    elif style == 2:
        # Multi-step: big drops then plateau
        varied_freqs.extend([start_freq * 0.7, start_freq * 0.45, start_freq * 0.4])
        varied_freqs.extend([start_freq * 0.38] * 4)

    elif style == 3:
        # Bumpy descent (small dips within downward trend)
        for i in range(1, 8):
            ratio = i / 7.0
            base_freq = start_freq * (1.0 - ratio * 0.85)
            bump = np.sin(ratio * np.pi * 2) * (start_freq * 0.05)
            varied_freqs.append(base_freq + bump)

    elif style == 4:
        # Steep then shallow
        varied_freqs.extend([start_freq * 0.5, start_freq * 0.3])
        varied_freqs.extend([start_freq * (0.3 - i*0.01) for i in range(5)])

    elif style == 5:
        # Linear descent with slight curve
        for i in range(1, 8):
            ratio = i / 7.0
            freq = start_freq - (start_freq - end_freq) * ratio
            freq *= (1.0 + 0.02 * np.sin(ratio * np.pi))  # Slight wobble
            varied_freqs.append(freq)

    elif style == 6:
        # Hold then drop
        varied_freqs.extend([start_freq * 0.95] * 2)
        varied_freqs.extend([start_freq * (0.95 - (i-2)*0.12) for i in range(2, 8)])

    else:  # style == 7
        # Aggressive drop with extended tail
        varied_freqs.extend([start_freq * 0.55, start_freq * 0.28])
        varied_freqs.extend([start_freq * (0.28 - i*0.03) for i in range(5)])

    # Ensure all frequencies are positive and descending trend maintained
    varied_freqs = [max(20.0, f) for f in varied_freqs]

    # Vary decay (±15%)
    decay_variation = variation_amount * 0.15
    decay_factor = 1.0 + rng.uniform(-decay_variation, decay_variation)
    varied_decay = base_decay * decay_factor

    return varied_freqs[:8], varied_decay


def export_wav(
    audio: np.ndarray,
    filepath: Path,
    sample_rate: int = EXPORT_RATE,
    bit_depth: int = 16
) -> None:
    """
    Export audio as WAV file.

    Args:
        audio: Audio signal (float32, -1 to 1)
        filepath: Output file path
        sample_rate: Sample rate (default 44.1kHz)
        bit_depth: Bit depth (16 or 24)
    """
    import wave
    import struct

    # Ensure audio is in valid range
    audio = np.clip(audio, -1.0, 1.0)

    # Convert to integer format
    if bit_depth == 16:
        audio_int = (audio * 32767).astype(np.int16)
        sample_width = 2
    elif bit_depth == 24:
        audio_int = (audio * 8388607).astype(np.int32)
        sample_width = 3
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")

    # Write WAV file
    with wave.open(str(filepath), 'w') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)

        if bit_depth == 16:
            wav_file.writeframes(audio_int.tobytes())
        else:  # 24-bit
            # Pack 24-bit samples
            for sample in audio_int:
                wav_file.writeframes(struct.pack('<i', sample)[:3])


def calculate_peak_db(audio: np.ndarray) -> float:
    """Calculate peak level in dB."""
    peak = np.max(np.abs(audio))
    if peak > 0:
        return 20 * np.log10(peak)
    return -np.inf


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate kick drums with pitch envelope and overdrive",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python kick_maker.py --count 5 --output-dir ./kicks/
  python kick_maker.py --config kick.json --output-dir ./kicks/
  python kick_maker.py --count 10 --freq1 180 --freq3 40 --variation 0.2
        """
    )

    # Config file option
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Load kick configuration from JSON file'
    )

    # Required arguments (unless --config is used)
    parser.add_argument(
        '--count',
        type=int,
        default=1,
        help='Number of kick variations to generate (default: 1)'
    )

    # Output options
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./kicks',
        help='Output directory (default: ./kicks)'
    )

    parser.add_argument(
        '--prefix',
        type=str,
        default='kick',
        help='Output filename prefix (default: kick)'
    )

    # Timing parameters
    parser.add_argument(
        '--bpm',
        type=float,
        default=145.0,
        help='BPM for duration calculation (default: 145)'
    )

    parser.add_argument(
        '--duration',
        type=float,
        default=MAX_DURATION_MS,
        help=f'Duration in ms (default: {MAX_DURATION_MS})'
    )

    # Frequency envelope (8 breakpoints)
    parser.add_argument('--freq1', type=float, default=4500.0, help='Frequency 1 (Hz, default: 4500)')
    parser.add_argument('--freq2', type=float, default=2250.0, help='Frequency 2 (Hz, default: 2250)')
    parser.add_argument('--freq3', type=float, default=1125.0, help='Frequency 3 (Hz, default: 1125)')
    parser.add_argument('--freq4', type=float, default=562.5, help='Frequency 4 (Hz, default: 562.5)')
    parser.add_argument('--freq5', type=float, default=300.0, help='Frequency 5 (Hz, default: 300)')
    parser.add_argument('--freq6', type=float, default=180.0, help='Frequency 6 (Hz, default: 180)')
    parser.add_argument('--freq7', type=float, default=100.0, help='Frequency 7 (Hz, default: 100)')
    parser.add_argument('--freq8', type=float, default=40.0, help='Frequency 8 (Hz, default: 40)')

    # Time envelope points (8 breakpoints) - exponentially distributed for better high-end control
    parser.add_argument('--time1', type=float, default=0.0, help='Time 1 (ms, default: 0)')
    parser.add_argument('--time2', type=float, default=2.0, help='Time 2 (ms, default: 2)')
    parser.add_argument('--time3', type=float, default=5.0, help='Time 3 (ms, default: 5)')
    parser.add_argument('--time4', type=float, default=10.0, help='Time 4 (ms, default: 10)')
    parser.add_argument('--time5', type=float, default=18.0, help='Time 5 (ms, default: 18)')
    parser.add_argument('--time6', type=float, default=32.0, help='Time 6 (ms, default: 32)')
    parser.add_argument('--time7', type=float, default=55.0, help='Time 7 (ms, default: 55)')
    parser.add_argument('--time8', type=float, default=70.0, help='Time 8 (ms, default: 70 — freq drop completes, then amplitude decay)')

    # Interpolation mode
    parser.add_argument(
        '--interp',
        type=str,
        choices=['linear', 'exponential', 'mixed'],
        default='mixed',
        help='Pitch interpolation mode (default: mixed)'
    )

    # Synthesis parameters
    parser.add_argument(
        '--variation',
        type=float,
        default=0.15,
        help='Variation amount 0-1 (default: 0.15)'
    )

    parser.add_argument(
        '--hold',
        type=float,
        default=164.0,
        help='Amplitude sustain time in ms (default: 164 — full volume before decay)'
    )

    parser.add_argument(
        '--decay',
        type=float,
        default=43.0,
        help='Amplitude decay time in ms after sustain (default: 43 — smooth tail to 0dB at 207ms)'
    )

    # Drive envelope (8 breakpoints)
    parser.add_argument('--drive1', type=float, default=1.15, help='Drive 1 (default: 1.15)')
    parser.add_argument('--drive2', type=float, default=1.15, help='Drive 2 (default: 1.15)')
    parser.add_argument('--drive3', type=float, default=1.15, help='Drive 3 (default: 1.15)')
    parser.add_argument('--drive4', type=float, default=1.15, help='Drive 4 (default: 1.15)')
    parser.add_argument('--drive5', type=float, default=1.15, help='Drive 5 (default: 1.15)')
    parser.add_argument('--drive6', type=float, default=1.15, help='Drive 6 (default: 1.15)')
    parser.add_argument('--drive7', type=float, default=1.15, help='Drive 7 (default: 1.15)')
    parser.add_argument('--drive8', type=float, default=1.15, help='Drive 8 (default: 1.15)')

    parser.add_argument(
        '--drive-min',
        type=float,
        default=None,
        help='Min drive for progressive generation (overrides all drive points)'
    )

    parser.add_argument(
        '--drive-max',
        type=float,
        default=None,
        help='Max drive for progressive generation (generates kicks from min to max)'
    )

    parser.add_argument(
        '--circuit',
        type=str,
        choices=['tanh', 'hard_clip', 'sine', 'diode', 'bit_crush'],
        default='tanh',
        help='Overdrive circuit type (default: tanh) — try diode, sine, or bit_crush for more texture'
    )

    parser.add_argument(
        '--noise-mix',
        type=float,
        default=0.0,
        help='Pink noise mix 0-1 (default: 0.0 — no noise)'
    )

    parser.add_argument(
        '--volume',
        type=float,
        default=-6.0,
        help='Final volume in dB (default: -6.0)'
    )

    return parser.parse_args()


def load_config_from_json(config_path: str, args: argparse.Namespace) -> argparse.Namespace:
    """Load kick configuration from JSON file and override CLI args."""
    import json

    with open(config_path, 'r') as f:
        config = json.load(f)

    # Set defaults for all required attributes
    if not hasattr(args, 'overdrive'):
        args.overdrive = 1.25
    if not hasattr(args, 'circuit'):
        args.circuit = 'tanh'
    if not hasattr(args, 'drive_min'):
        args.drive_min = None
    if not hasattr(args, 'drive_max'):
        args.drive_max = None
    if not hasattr(args, 'variation'):
        args.variation = 0.15
    if not hasattr(args, 'bpm'):
        args.bpm = 145.0
    if not hasattr(args, 'duration'):
        args.duration = MAX_DURATION_MS

    # Override pitch envelope
    pitch = config.get('pitch_envelope', {})
    for i in range(1, 9):
        setattr(args, f'freq{i}', pitch.get(f'freq{i}', getattr(args, f'freq{i}', 4500.0)))

    # Override time envelope
    times = config.get('time_envelope', {})
    for i in range(1, 9):
        default_times = [0.0, 2.0, 5.0, 10.0, 18.0, 32.0, 55.0, 70.0]
        setattr(args, f'time{i}', times.get(f'time{i}', getattr(args, f'time{i}', default_times[i-1])))

    # Override drive envelope
    drives = config.get('drive_envelope', {})
    for i in range(1, 9):
        setattr(args, f'drive{i}', drives.get(f'drive{i}', getattr(args, f'drive{i}', 1.15)))

    # Override amplitude envelope
    amp = config.get('amplitude_envelope', {})
    args.hold = amp.get('hold_ms', getattr(args, 'hold', 164.0))
    args.decay = amp.get('decay_ms', getattr(args, 'decay', 43.0))

    # Override synthesis parameters
    synth = config.get('synthesis', {})
    args.volume = synth.get('volume_db', getattr(args, 'volume', -6.0))
    args.noise_mix = synth.get('noise_mix', getattr(args, 'noise_mix', 0.0))
    args.interp = synth.get('interpolation', getattr(args, 'interp', 'mixed'))

    # Store circuit blends if present
    args.circuit_blends = config.get('circuit_blends', None)
    args.config_metadata = config.get('metadata', {})

    return args


def main():
    """Main execution function."""
    args = parse_arguments()

    # Load from JSON config if specified
    if args.config:
        try:
            args = load_config_from_json(args.config, args)
        except Exception as e:
            print(f"ERROR: Failed to load config: {e}", file=sys.stderr)
            sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"ERROR: Could not create output directory: {e}", file=sys.stderr)
        sys.exit(1)

    # Collect base frequencies
    base_frequencies = [
        args.freq1, args.freq2, args.freq3, args.freq4,
        args.freq5, args.freq6, args.freq7, args.freq8
    ]

    # Get time points from CLI arguments
    time_points = [
        args.time1, args.time2, args.time3, args.time4,
        args.time5, args.time6, args.time7, args.time8
    ]

    # Get drive points from CLI arguments (if not using progressive generation)
    base_drive_points = None
    if args.drive_min is None and args.drive_max is None:
        base_drive_points = [
            args.drive1, args.drive2, args.drive3, args.drive4,
            args.drive5, args.drive6, args.drive7, args.drive8
        ]

    # Initialize synthesizer
    synth = KickSynthesizer(
        sample_rate=SAMPLE_RATE,
        duration_ms=args.duration,
        bpm=args.bpm
    )

    # Pass circuit blends if loaded from config
    if hasattr(args, 'circuit_blends') and args.circuit_blends:
        synth._circuit_blends_from_config = args.circuit_blends

    # Determine drive progression
    if args.drive_min is not None and args.drive_max is not None:
        # Progressive drive: interpolate from min to max
        drive_values = np.linspace(args.drive_min, args.drive_max, args.count)
        mode = "progressive drive"
    else:
        # Fixed drive for all kicks
        drive_values = [args.overdrive] * args.count
        mode = "fixed overdrive"

    print(f"\n{'='*60}")
    print(f"Kick Maker - Generating {args.count} kicks ({mode})")
    print(f"{'='*60}")
    print(f"Output directory: {output_dir.absolute()}")
    print(f"Base frequencies: {[f'{f:.2f}' for f in base_frequencies]} Hz")
    print(f"Circuit: {args.circuit}")
    print(f"Interpolation: {args.interp}")
    print(f"Decay: {args.decay}ms")
    if args.drive_min is not None and args.drive_max is not None:
        print(f"Drive range: {args.drive_min:.2f} → {args.drive_max:.2f}")
    else:
        print(f"Overdrive: {args.overdrive:.2f}")
    print(f"{'='*60}\n")

    # Generate kicks
    for i in range(args.count):
        drive_amount = drive_values[i]

        # For progressive generation, use constant drive across all 8 points
        # For normal generation, use the drive envelope
        if args.drive_min is not None and args.drive_max is not None:
            # Progressive: use the constant drive_amount for all points
            kick_drive_points = [drive_amount] * 8
        else:
            # Normal: use the drive envelope from CLI args
            kick_drive_points = base_drive_points

        # Synthesize with specified envelope points
        try:
            kick = synth.synthesize_kick(
                frequencies=base_frequencies,
                time_points=time_points,
                drive_points=kick_drive_points,
                interpolation_mode=args.interp,
                noise_mix=args.noise_mix,
                overdrive_amount=drive_amount,
                overdrive_circuit=args.circuit,
                hold_ms=args.hold,
                decay_ms=args.decay,
                final_volume_db=args.volume
            )
        except Exception as e:
            print(f"ERROR: Failed to synthesize kick {i+1}: {e}", file=sys.stderr)
            continue

        # Resample to 44.1kHz for export
        kick_resampled = synth.resample(kick, EXPORT_RATE)

        # Calculate stats
        peak_db = calculate_peak_db(kick_resampled)
        duration_actual = len(kick_resampled) / EXPORT_RATE * 1000

        # Export
        filename = f"{args.prefix}_{i+1:03d}.wav"
        filepath = output_dir / filename

        try:
            export_wav(kick_resampled, filepath, sample_rate=EXPORT_RATE)
            print(f"✓ {filename:<20} | Drive: {drive_amount:.2f} | {duration_actual:>6.1f}ms | Peak: {peak_db:>+6.2f} dB")
        except Exception as e:
            print(f"ERROR: Failed to export {filename}: {e}", file=sys.stderr)
            continue

    print(f"\n{'='*60}")
    print(f"✓ Generated {args.count} kicks in {output_dir.absolute()}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
