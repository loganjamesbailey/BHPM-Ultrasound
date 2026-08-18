import math
import struct
import wave

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
SAMPLE_RATE = 44100  # 44.1 kHz standard
BPM = 115            # "Head Like a Hole" tempo
BEATS_PER_BAR = 4
TOTAL_BARS = 4
SIXTEENTHS_PER_BEAT = 4

TOTAL_STEPS = TOTAL_BARS * BEATS_PER_BAR * SIXTEENTHS_PER_BEAT  # 64 steps
SECONDS_PER_BEAT = 60.0 / BPM
SECONDS_PER_STEP = SECONDS_PER_BEAT / SIXTEENTHS_PER_BEAT
SAMPLES_PER_STEP = int(SAMPLE_RATE * SECONDS_PER_STEP)
TOTAL_SAMPLES = SAMPLES_PER_STEP * TOTAL_STEPS

OUTPUT_FILENAME = "industrial_bass_loop.wav"

# ==============================================================================
# 2. NOTE FREQUENCIES (E Minor Industrial Palette)
# ==============================================================================
E1 = 41.20   # Root fundamental
G1 = 49.00   # Minor 3rd
A1 = 55.00   # 4th
D1 = 36.71   # Flat 7th (low)
D2 = 73.42   # Octave stab
REST = 0.0

# 4-Bar 16th-Note "Head Like a Hole" Inspired Bass Sequence (64 steps)
# Pattern: Aggressive driving E1 chug with syncopated octave, minor 3rd, and 4th punches
PATTERN = [
    # Bar 1: Driving E chug with G1/A1 syncopation
    E1, E1, E1, E1,   E1, G1, E1, E1,   E1, A1, E1, G1,   E1, E1, D1, E1,
    # Bar 2: Accented octave pump & turnaround
    E1, E1, D2, E1,   E1, G1, E1, E1,   A1, E1, G1, E1,   E1, D1, E1, REST,
    # Bar 3: High-energy rhythmic variation
    E1, E1, E1, E1,   G1, E1, E1, A1,   E1, E1, G1, E1,   D2, E1, E1, D1,
    # Bar 4: Industrial turnaround into loop point
    E1, E1, G1, E1,   A1, G1, E1, E1,   D1, D1, E1, E1,   G1, A1, D2, REST
]

# ==============================================================================
# 3. DSP HELPER FUNCTIONS
# ==============================================================================
def soft_clip(x, drive=4.5):
    """Digital overdrive saturation using hyperbolic tangent."""
    return math.tanh(drive * x)

# ==============================================================================
# 4. SYNTHESIS ENGINE
# ==============================================================================
print(f"Generating {TOTAL_BARS}-bar industrial synth bass loop at {BPM} BPM...")

audio_buffer = []

# Oscillator Phase Trackers
phase_osc1 = 0.0
phase_osc2 = 0.0

# Chamberlin State Variable Filter (SVF) State
svf_low = 0.0
svf_band = 0.0

# 1-Pole Crossover State for clean sub split
sub_prev = 0.0
crossover_cutoff = 160.0  # Hz
sub_alpha = math.exp(-2.0 * math.pi * crossover_cutoff / SAMPLE_RATE)

# Filter envelope settings
CUTOFF_MIN = 180.0    # Hz
CUTOFF_MAX = 4200.0   # Sharp industrial bite peak
DECAY_TIME = 0.25     # 250ms decay
SUSTAIN_LEVEL = 0.20  # 20% sustain
FILTER_Q = 3.8        # High resonance

for step_idx in range(TOTAL_STEPS):
    note_freq = PATTERN[step_idx]
    gate_duration = SECONDS_PER_STEP * 0.85  # 85% gate length for tight industrial articulation

    for s in range(SAMPLES_PER_STEP):
        t_note = s / SAMPLE_RATE

        if note_freq == REST:
            # Silence / decay on rests
            raw_sample = 0.0
            amp_env = 0.0
            cutoff = CUTOFF_MIN
        else:
            # ------------------------------------------------------------------
            # 1. Oscillators
            # Osc 1: Sawtooth | Osc 2: Square (+1 octave @ 30% volume)
            # ------------------------------------------------------------------
            phase_osc1 = (phase_osc1 + note_freq / SAMPLE_RATE) % 1.0
            saw_wave = 2.0 * phase_osc1 - 1.0

            phase_osc2 = (phase_osc2 + (note_freq * 2.0) / SAMPLE_RATE) % 1.0
            sq_wave = 1.0 if phase_osc2 < 0.5 else -1.0

            raw_sample = saw_wave + (sq_wave * 0.30)

            # ------------------------------------------------------------------
            # 2. Envelopes
            # Amp Envelope: 2ms Attack, tight release at gate off
            # ------------------------------------------------------------------
            if t_note < 0.002:
                amp_env = t_note / 0.002
            elif t_note < gate_duration:
                amp_env = 1.0
            else:
                release_t = (t_note - gate_duration) / (SECONDS_PER_STEP - gate_duration)
                amp_env = max(0.0, 1.0 - release_t)

            # Filter Envelope: 0ms attack, 250ms decay down to 20% sustain
            if t_note < DECAY_TIME:
                filt_env = 1.0 - (1.0 - SUSTAIN_LEVEL) * (t_note / DECAY_TIME)
            else:
                filt_env = SUSTAIN_LEVEL

            cutoff = CUTOFF_MIN + (CUTOFF_MAX - CUTOFF_MIN) * filt_env

        # ----------------------------------------------------------------------
        # 3. Resonant State Variable Filter (SVF)
        # ----------------------------------------------------------------------
        f = 2.0 * math.sin(math.pi * min(cutoff, SAMPLE_RATE * 0.45) / SAMPLE_RATE)
        q = 1.0 / FILTER_Q

        svf_low = svf_low + f * svf_band
        svf_high = raw_sample - svf_low - q * svf_band
        svf_band = svf_band + f * svf_high

        filtered_sample = svf_low * amp_env

        # ----------------------------------------------------------------------
        # 4. Multiband Overdrive: Clean Sub + Distorted Mid/Highs
        # ----------------------------------------------------------------------
        # Extract low-end sub via 1-pole LPF
        sub_prev = (1.0 - sub_alpha) * filtered_sample + sub_alpha * sub_prev
        clean_sub = sub_prev

        # High-pass component (mids & highs)
        mid_high = filtered_sample - clean_sub

        # Saturated overdrive on mid/highs
        distorted_mid_high = soft_clip(mid_high, drive=5.0)

        # Sum back together: solid sub punch + aggressive buzzing top
        final_sample = (clean_sub * 1.15) + (distorted_mid_high * 0.85)
        audio_buffer.append(final_sample)

# ==============================================================================
# 5. MASTERING & WAV EXPORT
# ==============================================================================
# Peak normalization to -0.5 dB
max_peak = max(abs(x) for x in audio_buffer) or 1.0
target_peak = 10 ** (-0.5 / 20.0)  # ~0.944
gain = target_peak / max_peak

int16_samples = bytearray()
for s in audio_buffer:
    norm_s = s * gain
    # Hard clamp protection
    clamped_s = max(-1.0, min(1.0, norm_s))
    pcm_val = int(clamped_s * 32767.0)
    int16_samples.extend(struct.pack('<h', pcm_val))

with wave.open(OUTPUT_FILENAME, 'w') as wav_file:
    wav_file.setnchannels(1)        # Mono
    wav_file.setsampwidth(2)        # 16-bit PCM
    wav_file.setframerate(SAMPLE_RATE)
    wav_file.writeframes(int16_samples)

print(f"Export Complete: '{OUTPUT_FILENAME}' successfully created.")
