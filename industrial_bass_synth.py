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

# General MIDI percussion notes (channel 10) used as bass triggers
DRUM_CHANNEL = 9  # zero-based channel 10
KICK_NOTES = {35, 36}
SNARE_NOTES = {38, 40}
CRASH_NOTES = {49, 57}

TAIL_SECONDS = 1.0       # Silence rendered after the final trigger for release/decay
MAX_GATE_SECONDS = 0.60  # Cap sustain on widely spaced hits to stay percussive
GATE_RATIO = 0.85        # 85% gate length for tight industrial articulation
CRASH_ACCENT_WINDOW = 0.030  # Crash within 30ms of a trigger accents it to full velocity

# ==============================================================================
# 2. NOTE FREQUENCIES (E Minor Industrial Palette)
# ==============================================================================
E1 = 41.20   # Root fundamental
G1 = 49.00   # Minor 3rd
A1 = 55.00   # 4th
D1 = 36.71   # Flat 7th (low)
D2 = 73.42   # Octave stab

SNARE_NOTE = D2  # Snare hits punch the octave stab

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

    Tick times are converted to seconds via the file's tempo map so triggers
    land at their real-time positions (ADTOF transcriptions encode the audio
    timeline in ticks against a nominal tempo).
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
# 4. BEAT GRID ESTIMATION
# ==============================================================================
def estimate_beat_period(times):
    """Estimate the beat period by comb-fitting an eighth-note grid (60-200 BPM).

    ADTOF writes real-time onsets against a nominal file tempo, so the musical
    tempo must be recovered from the onsets themselves. Alignment is scored by
    the circular-mean magnitude of onset phases against each candidate grid.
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

# ==============================================================================
# 5. TRIGGER MAPPING: Drum hits -> metrically-anchored monophonic bass line
# ==============================================================================
print(f"Mapping bass line onto drum groove from '{MIDI_FILENAME}'...")

all_events = parse_midi_note_ons(MIDI_FILENAME)
note_ons = [(t, n, v) for t, ch, n, v in all_events if ch == DRUM_CHANNEL]
if not note_ons:
    raise SystemExit(f"No drum-channel (10) note-on events found in {MIDI_FILENAME}")

beat_period, grid_score = estimate_beat_period([t for t, _, _ in note_ons])
print(f"  estimated tempo: {60.0 / beat_period:.1f} BPM (grid alignment {grid_score:.2f})")

kick_times = sorted(t for t, n, _ in note_ons if n in KICK_NOTES)
crash_times = sorted(t for t, n, _ in note_ons if n in CRASH_NOTES)
if not kick_times:
    raise SystemExit("No kick hits to anchor the bass line on")
grid_origin = kick_times[0]  # First kick defines beat 1 of bar 1


def kick_pitch(seconds):
    """Choose a riff pitch from the hit's metric position, not hit order.

    Strong quarters chug the root; offbeat eighths alternate the color tones
    (minor 3rd / 4th); the last beat of every 4th bar drops to the flat-7
    turnaround; 16th-note pickups stay on the root.
    """
    beats = (seconds - grid_origin) / beat_period
    bar = int(beats // 4)
    pos = round((beats % 4) * 4) / 4  # snap to nearest 16th within the bar
    if bar % 4 == 3 and pos >= 3.0:
        return D1
    frac = pos % 1.0
    if frac == 0.5:
        return G1 if (int(pos) % 2 == 0) else A1
    return E1


triggers = []  # (time_seconds, frequency, velocity)
for seconds, note, velocity in note_ons:
    if note in KICK_NOTES:
        triggers.append((seconds, kick_pitch(seconds), velocity))
    elif note in SNARE_NOTES:
        triggers.append((seconds, SNARE_NOTE, velocity))

if not triggers:
    raise SystemExit("No kick or snare hits found to map onto the bass line")

# Crash hits accent the coinciding trigger to full velocity
for crash_t in crash_times:
    for idx, (t, freq, vel) in enumerate(triggers):
        if abs(t - crash_t) <= CRASH_ACCENT_WINDOW:
            triggers[idx] = (t, freq, 127)

triggers.sort()
# Monophonic voice: collapse simultaneous hits, keeping the louder one
deduped = []
for trig in triggers:
    if deduped and trig[0] - deduped[-1][0] < 0.010:
        if trig[2] > deduped[-1][2]:
            deduped[-1] = trig
    else:
        deduped.append(trig)
triggers = deduped

print(f"  {len(note_ons)} drum hits -> {len(triggers)} bass triggers")

TOTAL_SAMPLES = int((triggers[-1][0] + TAIL_SECONDS) * SAMPLE_RATE)

# ==============================================================================
# 6. DSP HELPER FUNCTIONS
# ==============================================================================
def soft_clip(x, drive=4.5):
    """Digital overdrive saturation using hyperbolic tangent."""
    return math.tanh(drive * x)

# ==============================================================================
# 7. SYNTHESIS ENGINE
# ==============================================================================
print(f"Rendering {TOTAL_SAMPLES / SAMPLE_RATE:.2f}s of MIDI-locked industrial bass...")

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

# DC blocker (one-pole HPF ~10 Hz): tanh of the asymmetric mid/high band
# rectifies a signal-correlated DC offset that would waste headroom and thump
dc_in_prev = 0.0
dc_out_prev = 0.0
DC_R = 1.0 - (2.0 * math.pi * 10.0 / SAMPLE_RATE)

# Filter envelope settings
CUTOFF_MIN = 180.0    # Hz
CUTOFF_MAX = 4200.0   # Sharp industrial bite peak
DECAY_TIME = 0.25     # 250ms decay
SUSTAIN_LEVEL = 0.20  # 20% sustain
FILTER_Q = 3.8        # High resonance

# Active-voice state (monophonic, retriggered by each drum-mapped hit)
trigger_idx = 0
note_freq = 0.0
note_start = -1.0
gate_duration = 0.0
release_time = 0.05
vel_scale = 0.0

for sample_idx in range(TOTAL_SAMPLES):
    t = sample_idx / SAMPLE_RATE

    # Retrigger the voice on each mapped drum hit
    while trigger_idx < len(triggers) and t >= triggers[trigger_idx][0]:
        onset, freq, velocity = triggers[trigger_idx]
        note_start = onset
        note_freq = freq
        # Squared velocity curve keeps the drummer's dynamics audible
        vel_scale = 0.30 + 0.70 * (velocity / 127.0) ** 2
        if trigger_idx + 1 < len(triggers):
            gap = triggers[trigger_idx + 1][0] - onset
        else:
            gap = MAX_GATE_SECONDS
        gate_duration = min(gap, MAX_GATE_SECONDS) * GATE_RATIO
        release_time = max(0.015, min(gap, MAX_GATE_SECONDS) - gate_duration)
        trigger_idx += 1

    t_note = t - note_start

    if note_freq == 0.0 or note_start < 0.0:
        # Silence before the first trigger
        raw_sample = 0.0
        amp_env = 0.0
        cutoff = CUTOFF_MIN
    else:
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
        # Amp Envelope: 2ms Attack, tight release at gate off
        # ----------------------------------------------------------------------
        if t_note < 0.002:
            amp_env = t_note / 0.002
        elif t_note < gate_duration:
            amp_env = 1.0
        else:
            release_t = (t_note - gate_duration) / release_time
            amp_env = max(0.0, 1.0 - release_t)
        amp_env *= vel_scale

        # Filter Envelope: 0ms attack, 250ms decay down to 20% sustain
        if t_note < DECAY_TIME:
            filt_env = 1.0 - (1.0 - SUSTAIN_LEVEL) * (t_note / DECAY_TIME)
        else:
            filt_env = SUSTAIN_LEVEL

        cutoff = CUTOFF_MIN + (CUTOFF_MAX - CUTOFF_MIN) * filt_env

    # --------------------------------------------------------------------------
    # 3. Resonant State Variable Filter (SVF)
    # --------------------------------------------------------------------------
    f = 2.0 * math.sin(math.pi * min(cutoff, SAMPLE_RATE * 0.45) / SAMPLE_RATE)
    q = 1.0 / FILTER_Q

    svf_low = svf_low + f * svf_band
    svf_high = raw_sample - svf_low - q * svf_band
    svf_band = svf_band + f * svf_high

    filtered_sample = svf_low * amp_env

    # --------------------------------------------------------------------------
    # 4. Multiband Overdrive: Clean Sub + Distorted Mid/Highs
    # --------------------------------------------------------------------------
    # Extract low-end sub via 1-pole LPF
    sub_prev = (1.0 - sub_alpha) * filtered_sample + sub_alpha * sub_prev
    clean_sub = sub_prev

    # High-pass component (mids & highs)
    mid_high = filtered_sample - clean_sub

    # Saturated overdrive on mid/highs
    distorted_mid_high = soft_clip(mid_high, drive=5.0)

    # Sum back together: solid sub punch + aggressive buzzing top
    final_sample = (clean_sub * 1.15) + (distorted_mid_high * 0.85)

    # DC blocker on the summed output
    dc_out = final_sample - dc_in_prev + DC_R * dc_out_prev
    dc_in_prev = final_sample
    dc_out_prev = dc_out
    audio_buffer.append(dc_out)

# ==============================================================================
# 8. MASTERING & WAV EXPORT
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
