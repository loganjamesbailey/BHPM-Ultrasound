import math
import struct
import sys
import wave

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
SAMPLE_RATE = 44100  # 44.1 kHz standard

MIDI_FILENAME = sys.argv[1] if len(sys.argv) > 1 else "beat_adtof_plus.midi"
OUTPUT_FILENAME = "industrial_bass_loop.wav"

DRUM_CHANNEL = 9  # zero-based channel 10

# Play the file's nominal-tempo timeline at 110 BPM instead of 120 (x12/11
# stretch) - matched against the reference render of this MIDI by comb-fitting
# its onsets.
PLAYBACK_TEMPO_SCALE = 12.0 / 11.0

TAIL_SECONDS = 2.5  # Rendered after the final hit so the last voices decay out

# Per-voice envelope: the MIDI's note durations are 10ms drum stubs, so the
# sustain comes from the patch, matching the ringing tone of the reference.
ATTACK_SECONDS = 0.002
GATE_SECONDS = 0.15
RELEASE_SECONDS = 0.45

# ==============================================================================
# 2. PITCH MAPPING
# ==============================================================================
# The reference render plays each drum-channel MIDI note number literally as a
# chromatic pitch (35 -> B1, 38 -> D2, 42 -> F#2, 46 -> A#2, 47 -> B2,
# 49 -> C#3), all hits sounding polyphonically. Map the same way.
def note_to_freq(note):
    return 440.0 * 2.0 ** ((note - 69) / 12.0)

# ==============================================================================
# 3. MIDI PARSING (Standard MIDI File, stdlib only)
# ==============================================================================
def read_vlq(data, i):
    """Read a MIDI variable-length quantity, returning (value, next_index)."""
    value = 0
    while True:
        byte = data[i]
        i += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, i


def parse_midi_note_ons(path):
    """Parse an SMF file into a list of (time_seconds, channel, note, velocity).

    Tick times are converted to seconds via the file's tempo map.
    """
    data = open(path, "rb").read()
    if data[:4] != b"MThd":
        raise ValueError(f"{path} is not a Standard MIDI File")
    _, num_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")

    note_ons = []          # (abs_tick, channel, note, velocity)
    tempo_map = [(0, 500000)]  # (abs_tick, microseconds per quarter note)

    i = 14
    for _ in range(num_tracks):
        if data[i:i + 4] != b"MTrk":
            raise ValueError("Malformed track chunk")
        track_len = struct.unpack(">I", data[i + 4:i + 8])[0]
        j = i + 8
        end = j + track_len
        tick = 0
        running_status = None
        while j < end:
            delta, j = read_vlq(data, j)
            tick += delta
            status_byte = data[j]
            if status_byte == 0xFF:  # Meta event (clears running status per SMF spec)
                running_status = None
                meta_type = data[j + 1]
                meta_len, k = read_vlq(data, j + 2)
                if meta_type == 0x51:  # Set Tempo
                    tempo = struct.unpack(">I", b"\x00" + data[k:k + 3])[0]
                    tempo_map.append((tick, tempo))
                j = k + meta_len
            elif status_byte in (0xF0, 0xF7):  # SysEx (clears running status)
                running_status = None
                sysex_len, k = read_vlq(data, j + 1)
                j = k + sysex_len
            else:
                if status_byte & 0x80:
                    running_status = status_byte
                    j += 1
                if running_status is None:
                    raise ValueError("Data byte with no running status")
                status = running_status
                kind = status & 0xF0
                channel = status & 0x0F
                if kind in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    d1, d2 = data[j], data[j + 1]
                    j += 2
                    if kind == 0x90 and d2 > 0:
                        note_ons.append((tick, channel, d1, d2))
                else:  # Program Change / Channel Pressure: one data byte
                    j += 1
        i = end

    # Convert ticks to seconds through the tempo map
    tempo_map.sort()
    events = []
    for tick, channel, note, velocity in sorted(note_ons):
        seconds = 0.0
        prev_tick, prev_tempo = tempo_map[0]
        for change_tick, tempo in tempo_map[1:]:
            if change_tick >= tick:
                break
            seconds += (change_tick - prev_tick) * prev_tempo / (division * 1e6)
            prev_tick, prev_tempo = change_tick, tempo
        seconds += (tick - prev_tick) * prev_tempo / (division * 1e6)
        events.append((seconds, channel, note, velocity))
    return events

# ==============================================================================
# 4. BEAT GRID ESTIMATION & QUANTIZATION
# ==============================================================================
QUANTIZE = True          # Snap hits to the estimated grid
QUANTIZE_DIVISION = 4    # Grid resolution in subdivisions per beat (4 = 16ths)


def estimate_beat_period(times):
    """Estimate the beat period by comb-fitting an eighth-note grid (60-200 BPM).

    ADTOF onsets are unquantized real-time positions, so the musical tempo must
    be recovered from the onsets themselves. Alignment is scored by the
    circular-mean magnitude of onset phases against each candidate grid.
    """
    best_score, best_period = -1.0, None
    for bpm10 in range(600, 2001):  # 60.0 .. 200.0 BPM in 0.1 steps
        eighth = 60.0 / (bpm10 / 10.0) / 2.0
        c = s = 0.0
        for t in times:
            phase = 2.0 * math.pi * ((t / eighth) % 1.0)
            c += math.cos(phase)
            s += math.sin(phase)
        score = math.hypot(c, s) / len(times)
        if score > best_score:
            best_score, best_period = score, eighth * 2.0
    return best_period, best_score


def quantize_times(times, division):
    """Snap each time to the nearest grid subdivision, phase-fitted to the hits."""
    beat_period, score = estimate_beat_period(times)
    step = beat_period / division
    # Grid phase: circular mean of onset phases at the subdivision period
    c = sum(math.cos(2.0 * math.pi * ((t / step) % 1.0)) for t in times)
    s = sum(math.sin(2.0 * math.pi * ((t / step) % 1.0)) for t in times)
    offset = (math.atan2(s, c) / (2.0 * math.pi)) * step % step
    snapped = [max(0.0, round((t - offset) / step) * step + offset) for t in times]
    shift_ms = [abs(a - b) * 1000.0 for a, b in zip(snapped, times)]
    shift_ms.sort()
    print(f"  quantized to 1/{division * 4} grid at {60.0 / beat_period:.1f} BPM "
          f"(fit {score:.2f}); median shift {shift_ms[len(shift_ms) // 2]:.0f}ms, "
          f"max {shift_ms[-1]:.0f}ms")
    return snapped

# ==============================================================================
# 5. TRIGGER MAPPING: every drum hit -> a pitched polyphonic voice
# ==============================================================================
print(f"Mapping bass line onto drum groove from '{MIDI_FILENAME}'...")

all_events = parse_midi_note_ons(MIDI_FILENAME)
note_ons = [(t, n, v) for t, ch, n, v in all_events if ch == DRUM_CHANNEL]
if not note_ons:
    raise SystemExit(f"No drum-channel (10) note-on events found in {MIDI_FILENAME}")

times = [t * PLAYBACK_TEMPO_SCALE for t, _, _ in note_ons]
if QUANTIZE:
    times = quantize_times(times, QUANTIZE_DIVISION)
triggers = [(qt, note_to_freq(n), v) for qt, (_, n, v) in zip(times, note_ons)]
triggers.sort()

print(f"  {len(triggers)} hits mapped to pitched voices "
      f"({60.0 / (0.5 * PLAYBACK_TEMPO_SCALE):.0f} BPM playback)")

TOTAL_SAMPLES = int((triggers[-1][0] + TAIL_SECONDS) * SAMPLE_RATE)

# ==============================================================================
# 6. DSP HELPER FUNCTIONS
# ==============================================================================
def soft_clip(x, drive=4.5):
    """Digital overdrive saturation using hyperbolic tangent."""
    return math.tanh(drive * x)

# ==============================================================================
# 7. SYNTHESIS ENGINE (polyphonic: each hit renders an independent voice)
# ==============================================================================
print(f"Rendering {TOTAL_SAMPLES / SAMPLE_RATE:.2f}s of MIDI-locked industrial bass...")

audio_buffer = [0.0] * TOTAL_SAMPLES

# Filter envelope settings
CUTOFF_MIN = 180.0    # Hz
CUTOFF_MAX = 4200.0   # Sharp industrial bite peak
DECAY_TIME = 0.25     # 250ms decay
SUSTAIN_LEVEL = 0.20  # 20% sustain
FILTER_Q = 3.8        # High resonance

VOICE_SECONDS = GATE_SECONDS + RELEASE_SECONDS
VOICE_SAMPLES = int(VOICE_SECONDS * SAMPLE_RATE)

for onset, note_freq, velocity in triggers:
    # Squared velocity curve keeps the drummer's dynamics audible
    vel_scale = 0.30 + 0.70 * (velocity / 127.0) ** 2

    # Per-voice oscillator and filter state
    phase_osc1 = 0.0
    phase_osc2 = 0.0
    svf_low = 0.0
    svf_band = 0.0

    start_sample = int(onset * SAMPLE_RATE)
    for s in range(min(VOICE_SAMPLES, TOTAL_SAMPLES - start_sample)):
        t_note = s / SAMPLE_RATE

        # ----------------------------------------------------------------------
        # 1. Oscillators
        # Osc 1: Sawtooth | Osc 2: Square (+1 octave @ 30% volume)
        # ----------------------------------------------------------------------
        phase_osc1 = (phase_osc1 + note_freq / SAMPLE_RATE) % 1.0
        saw_wave = 2.0 * phase_osc1 - 1.0

        phase_osc2 = (phase_osc2 + (note_freq * 2.0) / SAMPLE_RATE) % 1.0
        sq_wave = 1.0 if phase_osc2 < 0.5 else -1.0

        raw_sample = saw_wave + (sq_wave * 0.30)

        # ----------------------------------------------------------------------
        # 2. Envelopes
        # Amp Envelope: 2ms attack, hold through the gate, linear release
        # ----------------------------------------------------------------------
        if t_note < ATTACK_SECONDS:
            amp_env = t_note / ATTACK_SECONDS
        elif t_note < GATE_SECONDS:
            amp_env = 1.0
        else:
            amp_env = max(0.0, 1.0 - (t_note - GATE_SECONDS) / RELEASE_SECONDS)
        amp_env *= vel_scale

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

        audio_buffer[start_sample + s] += svf_low * amp_env

# ==============================================================================
# 8. MULTIBAND OVERDRIVE ON THE SUMMED MIX: Clean Sub + Distorted Mid/Highs
# ==============================================================================
sub_prev = 0.0
crossover_cutoff = 160.0  # Hz
sub_alpha = math.exp(-2.0 * math.pi * crossover_cutoff / SAMPLE_RATE)

# DC blocker (one-pole HPF ~10 Hz): tanh of the asymmetric mid/high band
# rectifies a signal-correlated DC offset that would waste headroom and thump
dc_in_prev = 0.0
dc_out_prev = 0.0
DC_R = 1.0 - (2.0 * math.pi * 10.0 / SAMPLE_RATE)

for idx in range(TOTAL_SAMPLES):
    mixed = audio_buffer[idx]

    # Extract low-end sub via 1-pole LPF
    sub_prev = (1.0 - sub_alpha) * mixed + sub_alpha * sub_prev
    clean_sub = sub_prev

    # High-pass component (mids & highs)
    mid_high = mixed - clean_sub

    # Saturated overdrive on mid/highs
    distorted_mid_high = soft_clip(mid_high, drive=5.0)

    # Sum back together: solid sub punch + aggressive buzzing top
    final_sample = (clean_sub * 1.15) + (distorted_mid_high * 0.85)

    # DC blocker on the summed output
    dc_out = final_sample - dc_in_prev + DC_R * dc_out_prev
    dc_in_prev = final_sample
    dc_out_prev = dc_out
    audio_buffer[idx] = dc_out

# ==============================================================================
# 9. MASTERING & WAV EXPORT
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
    pcm_val = int(round(clamped_s * 32767.0))
    pcm_val = max(-32768, min(32767, pcm_val))
    int16_samples.extend(struct.pack('<h', pcm_val))

with wave.open(OUTPUT_FILENAME, 'w') as wav_file:
    wav_file.setnchannels(1)        # Mono
    wav_file.setsampwidth(2)        # 16-bit PCM
    wav_file.setframerate(SAMPLE_RATE)
    wav_file.writeframes(int16_samples)

print(f"Export Complete: '{OUTPUT_FILENAME}' successfully created.")
