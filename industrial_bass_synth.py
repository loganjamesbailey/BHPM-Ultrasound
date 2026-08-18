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

# ==============================================================================
# 2. PITCH MAPPING
# ==============================================================================
# The reference render plays each drum-channel MIDI note number literally as a
# chromatic pitch (35 -> B1, 38 -> D2, 42 -> F#2, 46 -> A#2, 47 -> B2,
# 49 -> C#3), all hits sounding polyphonically. Map the same way.
def note_to_freq(note):
    return 440.0 * 2.0 ** ((note - 69) / 12.0)

# ==============================================================================
# 3. VOICE TIMBRE (matched to the reference render)
# ==============================================================================
# Measured from the reference: sharp few-ms attack, exponential decay around
# 18 dB/s (60 dB in ~3.4 s), energy concentrated in partials 2-8 with a weak
# fundamental (low-register piano voicing), steep rolloff above ~3 kHz, high
# crest factor, and no distortion. Each voice is additive: a bank of decaying
# sinusoidal partials with slight inharmonic stretch, upper partials dying
# faster so the tone darkens as it rings.
NUM_PARTIALS = 12
FUNDAMENTAL_LEVEL = 0.015     # Nearly absent fundamental, as in the reference
BASE_DECAY_DB_S = 15.0        # Decay rate of the fundamental, dB/s
DECAY_PER_PARTIAL_DB_S = 6.0  # Upper partials decay faster (tone darkens)
INHARMONICITY = 0.0004        # f_n = n*f0*sqrt(1 + B*n^2) piano-style stretch
MAX_PARTIAL_HZ = 2800.0       # Reference has no energy above ~3 kHz
ATTACK_SECONDS = 0.003
VOICE_FLOOR_DB = 50.0         # Track each partial until it fades this far down
MAX_VOICE_SECONDS = 3.2


def partial_amplitude(n):
    if n == 1:
        return FUNDAMENTAL_LEVEL
    return 1.0 / (1.0 + 0.18 * (n - 2) ** 1.5)

# ==============================================================================
# 4. MIDI PARSING (Standard MIDI File, stdlib only)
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
# 5. BEAT GRID ESTIMATION & QUANTIZATION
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
# 6. TRIGGER MAPPING: every drum hit -> a pitched polyphonic voice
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
# 7. SYNTHESIS ENGINE (additive: each hit is a bank of decaying partials)
# ==============================================================================
print(f"Rendering {TOTAL_SAMPLES / SAMPLE_RATE:.2f}s of MIDI-locked bass...")

audio_buffer = [0.0] * TOTAL_SAMPLES
attack_samples = int(ATTACK_SECONDS * SAMPLE_RATE)

for onset, f0, velocity in triggers:
    vel_scale = 0.25 + 0.75 * (velocity / 127.0) ** 2
    start_sample = int(onset * SAMPLE_RATE)

    for n in range(1, NUM_PARTIALS + 1):
        freq = n * f0 * math.sqrt(1.0 + INHARMONICITY * n * n)
        if freq > min(MAX_PARTIAL_HZ, SAMPLE_RATE * 0.45):
            break
        amp = partial_amplitude(n) * vel_scale
        decay_db_s = BASE_DECAY_DB_S + DECAY_PER_PARTIAL_DB_S * (n - 1)
        # Per-sample exponential decay factor for this partial
        r = 10.0 ** (-decay_db_s / (20.0 * SAMPLE_RATE))
        # Track the partial until it falls VOICE_FLOOR_DB below its start
        dur = min(MAX_VOICE_SECONDS, VOICE_FLOOR_DB / decay_db_s)
        num = min(int(dur * SAMPLE_RATE), TOTAL_SAMPLES - start_sample)

        # Complex phasor oscillator: z *= r * e^{iw}; sample = amp * Im(z)
        step = complex(r * math.cos(2.0 * math.pi * freq / SAMPLE_RATE),
                       r * math.sin(2.0 * math.pi * freq / SAMPLE_RATE))
        z = complex(amp, 0.0)
        idx = start_sample
        for s in range(num):
            z *= step
            val = z.imag
            if s < attack_samples:
                val *= s / attack_samples
            audio_buffer[idx] += val
            idx += 1

# ==============================================================================
# 8. OUTPUT CONDITIONING
# ==============================================================================
# DC blocker (one-pole HPF ~10 Hz) - keeps the mix bus centered
dc_in_prev = 0.0
dc_out_prev = 0.0
DC_R = 1.0 - (2.0 * math.pi * 10.0 / SAMPLE_RATE)

for idx in range(TOTAL_SAMPLES):
    sample = audio_buffer[idx]
    dc_out = sample - dc_in_prev + DC_R * dc_out_prev
    dc_in_prev = sample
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
