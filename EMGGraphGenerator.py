"""
EMG Signal Visualizer
=====================
Guided data collection from OpenBCI Ganglion board with sticky electrodes.
Walks the user through a series of muscle activation exercises, records all data,
then generates 3 diagnostic plots:
  1. Raw vs. Filtered signal comparison (per channel)
  2. Signal + threshold + command activation markers (per channel)
  3. Motion classification confusion matrix

Usage:
    python emg_visualizer.py

Requirements:
    pip install brainflow numpy scipy matplotlib seaborn
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy.signal import butter, lfilter, iirnotch
from collections import defaultdict
import seaborn as sns

try:
    from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    BRAINFLOW_AVAILABLE = True
except ImportError:
    BRAINFLOW_AVAILABLE = False
    print("[WARNING] brainflow not installed. Running in DEMO mode with synthetic data.")

# ─────────────────────────────────────────────────────────────────────────────
# DSP CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FS = 200.0
NYQ = 0.5 * FS

b_high, a_high = butter(4, 10.0 / NYQ, btype='high')
b_notch, a_notch = iirnotch(50.0 / NYQ, 30.0)
b_band, a_band = butter(4, [20.0 / NYQ, 80.0 / NYQ], btype='band')
b_low, a_low = butter(4, 5.0 / NYQ, btype='low')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SERIAL_PORT = "COM5"   # ← Change to your COM port on Windows, e.g. "COM3"
THRESHOLD = 100.0              # EMG envelope threshold for command activation

# Each exercise: (label, channel_index 0-3, description, duration_seconds)
EXERCISES = [
    ("DOWN",    0, "Flex your right lower forearm (channel 1) to trigger DOWN command",    5),
    ("UP",  1, "Flex your right upper forearm (channel 2) to trigger UP command", 5),
    ("LEFT",  2, "Flex your left lower forearm (channel 3) for LEFT command",       5),
    ("RIGHT", 3, "Flex your left upper forearm (channel 4) for RIGHT command",        5),
    ("REST",  -1, "Relax ALL muscles completely (REST / no command)",     4),
]

COMMAND_NAMES = ["DOWN", "UP", "LEFT", "RIGHT", "REST"]
CHANNEL_LABELS = ["CH1 (right lower forearm)", "CH2 (right upper forearm)", "CH3 (left lower forearm)", "CH4 (left upper forearm)"]

COLORS = {
    "raw":       "#4a9eff",
    "filtered":  "#ff6b35",
    "envelope":  "#00e5a0",
    "threshold": "#ff3366",
    "DOWN":      "#ff6b35",
    "UP":        "#00e5a0",
    "LEFT":      "#a78bfa",
    "RIGHT":     "#fbbf24",
    "REST":      "#6b7280",
}

# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def process_emg(raw_chunk):
    """Returns (filtered_bandpass, smoothed_envelope) for a raw EMG chunk."""
    hp   = lfilter(b_high, a_high, raw_chunk)
    notc = lfilter(b_notch, a_notch, hp)
    bp   = lfilter(b_band, a_band, notc)
    rect = np.abs(bp)
    env  = lfilter(b_low, a_low, rect)
    return bp, env

def rms_strength(envelope_chunk, n=50):
    return float(np.sqrt(np.mean(envelope_chunk[-n:] ** 2)))

# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATA (demo / testing without hardware)
# ─────────────────────────────────────────────────────────────────────────────

def _synthetic_burst(n, amplitude=1.0, noise=0.3):
    """Simulate a muscle burst with random noise + a sinusoidal carrier."""
    t = np.linspace(0, n / FS, n)
    carrier = amplitude * np.sin(2 * np.pi * 40 * t) * np.random.uniform(0.8, 1.2, n)
    noise_sig = noise * np.random.randn(n)
    envelope_shape = np.hanning(n) ** 0.5 * 2
    return (carrier * envelope_shape + noise_sig).astype(np.float32)

def generate_synthetic_session():
    """
    Build a synthetic recording session so the script runs end-to-end
    without real hardware.  Returns data in the same format as live recording.
    """
    print("\n[DEMO] Generating synthetic EMG data …")
    all_raw      = {i: [] for i in range(4)}
    all_filtered = {i: [] for i in range(4)}
    all_envelope = {i: [] for i in range(4)}
    all_times    = {i: [] for i in range(4)}
    events       = []          # list of (time_s, command_label)
    predicted_commands = []    # what the threshold rule predicts each 200 ms tick
    true_commands      = []    # ground truth label for that tick

    t_cursor = 0.0

    for label, ch_idx, _, duration in EXERCISES:
        n_samples = int(duration * FS)
        t_vec = np.linspace(t_cursor, t_cursor + duration, n_samples)
        event_logged = False

        for ch in range(4):
            # Active channel gets a large burst; others get small noise
            if ch == ch_idx:
                raw_chunk = _synthetic_burst(n_samples, amplitude=350, noise=15)
            elif label == "REST":
                raw_chunk = 10 * np.random.randn(n_samples).astype(np.float32)
            else:
                raw_chunk = 25 * np.random.randn(n_samples).astype(np.float32)

            bp, env = process_emg(raw_chunk)
            all_raw[ch].extend(raw_chunk.tolist())
            all_filtered[ch].extend(bp.tolist())
            all_envelope[ch].extend(env.tolist())
            all_times[ch].extend(t_vec.tolist())

        # Simulate tick-level predictions
        tick_size = int(0.2 * FS)
        for tick_start in range(0, n_samples, tick_size):
            # Compute strength per channel for this tick
            strengths = []
            for ch in range(4):
                env_arr = np.array(all_envelope[ch])
                chunk = env_arr[-min(tick_size, len(env_arr)):]
                strengths.append(rms_strength(chunk))

            # Threshold rule: first channel above threshold wins
            predicted = "REST"
            for ci, s in enumerate(strengths):
                if s > THRESHOLD:
                    predicted = COMMAND_NAMES[ci]
                    if not event_logged:
                        events.append((t_cursor + tick_start / FS, predicted))
                        event_logged = True
                    break

            predicted_commands.append(predicted)
            true_commands.append(label)

        t_cursor += duration

    return all_raw, all_filtered, all_envelope, all_times, events, true_commands, predicted_commands


# ─────────────────────────────────────────────────────────────────────────────
# LIVE RECORDING
# ─────────────────────────────────────────────────────────────────────────────

def run_live_session():
    BoardShim.enable_dev_board_logger()
    params = BrainFlowInputParams()
    params.serial_port = SERIAL_PORT
    board_id = BoardIds.GANGLION_BOARD.value
    board = BoardShim(board_id, params)

    print("Connecting to Ganglion …")
    board.prepare_session()
    board.start_stream()
    print("Stream started. Buffer filling …")
    time.sleep(2)

    emg_channels = BoardShim.get_emg_channels(board_id)[:4]

    all_raw      = {i: [] for i in range(4)}
    all_filtered = {i: [] for i in range(4)}
    all_envelope = {i: [] for i in range(4)}
    all_times    = {i: [] for i in range(4)}
    events            = []
    predicted_commands = []
    true_commands      = []

    session_start = time.time()

    try:
        for label, ch_idx, description, duration in EXERCISES:
            print(f"\n{'─'*60}")
            print(f"  EXERCISE: {label}")
            print(f"  {description}")
            for countdown in range(5, 0, -1):
                print(f"  Starting in {countdown} …", end="\r")
                time.sleep(1)
            print(f"  ▶ GO! ({duration}s)           ")

            exercise_start = time.time()
            event_logged   = False

            while (time.time() - exercise_start) < duration:
                data = board.get_current_board_data(256)
                if data.shape[1] < 50:
                    time.sleep(0.05)
                    continue

                t_now = time.time() - session_start
                strengths = []

                for i, ch in enumerate(emg_channels):
                    raw_chunk = data[ch]
                    bp, env   = process_emg(raw_chunk)

                    n = len(raw_chunk)
                    t_vec = np.linspace(t_now - n/FS, t_now, n)

                    all_raw[i].extend(raw_chunk.tolist())
                    all_filtered[i].extend(bp.tolist())
                    all_envelope[i].extend(env.tolist())
                    all_times[i].extend(t_vec.tolist())

                    strengths.append(rms_strength(env))

                # Threshold classification
                predicted = "REST"
                for ci, s in enumerate(strengths):
                    if s > THRESHOLD:
                        predicted = COMMAND_NAMES[ci]
                        if not event_logged:
                            events.append((t_now, predicted))
                            event_logged = True
                        break

                predicted_commands.append(predicted)
                true_commands.append(label)

                status = " | ".join(f"CH{i+1}:{s:6.1f}" for i, s in enumerate(strengths))
                print(f"  [{predicted:5s}] {status}", end="\r")
                time.sleep(0.2)

            print()
            print(f"  ✓ Done.")

    except KeyboardInterrupt:
        print("\nRecording interrupted by user.")
    finally:
        board.stop_stream()
        board.release_session()
        print("\nBoard disconnected.")

    return all_raw, all_filtered, all_envelope, all_times, events, true_commands, predicted_commands


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — Raw vs Filtered comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_raw_vs_filtered(all_raw, all_filtered, all_envelope, all_times):
    fig = plt.figure(figsize=(18, 10), facecolor="#0d1117")
    fig.suptitle("Plot 1 — Raw EMG vs Filtered Signal", fontsize=16,
                 color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(4, 1, hspace=0.55, left=0.07, right=0.97,
                           top=0.93, bottom=0.06)

    for ch in range(4):
        ax = fig.add_subplot(gs[ch])
        ax.set_facecolor("#161b22")

        t  = np.array(all_times[ch])
        raw = np.array(all_raw[ch])
        filt = np.array(all_filtered[ch])
        env  = np.array(all_envelope[ch])

        # Downsample for speed if very long
        step = max(1, len(t) // 4000)
        t_d, raw_d, filt_d, env_d = t[::step], raw[::step], filt[::step], env[::step]

        ax.plot(t_d, raw_d,  color=COLORS["raw"],      lw=0.6, alpha=0.55, label="Raw")
        ax.plot(t_d, filt_d, color=COLORS["filtered"], lw=0.8, alpha=0.85, label="Bandpass filtered")
        ax.plot(t_d, env_d,  color=COLORS["envelope"], lw=1.4, alpha=0.95, label="Smoothed envelope")

        # Exercise region shading
        t_cursor = 0.0
        for label, ci, _, dur in EXERCISES:
            color = COLORS.get(label, "#ffffff")
            ax.axvspan(t_cursor, t_cursor + dur, alpha=0.06, color=color)
            if ch == 0:
                ax.text(t_cursor + dur / 2, ax.get_ylim()[1] * 0.85, label,
                        ha="center", va="top", fontsize=7, color=color, alpha=0.8)
            t_cursor += dur

        ax.set_ylabel(CHANNEL_LABELS[ch], color="#8b949e", fontsize=9)
        ax.tick_params(colors="#8b949e", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        if ch == 0:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.3,
                      facecolor="#161b22", edgecolor="#30363d",
                      labelcolor="white")

        if ch == 3:
            ax.set_xlabel("Time (s)", color="#8b949e", fontsize=9)

    plt.savefig("plot1_raw_vs_filtered.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("  → Saved plot1_raw_vs_filtered.png")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — Signal + threshold + activation events
# ─────────────────────────────────────────────────────────────────────────────

def plot_threshold_events(all_envelope, all_times, events):
    fig = plt.figure(figsize=(18, 10), facecolor="#0d1117")
    fig.suptitle("Plot 2 — EMG Envelope, Threshold & Command Activations",
                 fontsize=16, color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(4, 1, hspace=0.55, left=0.07, right=0.97,
                           top=0.93, bottom=0.06)

    # Group events by channel
    event_map = defaultdict(list)   # ch_idx → [(time, label), …]
    for (t_ev, label) in events:
        ci = COMMAND_NAMES.index(label) if label in COMMAND_NAMES else -1
        if 0 <= ci < 4:
            event_map[ci].append((t_ev, label))

    for ch in range(4):
        ax = fig.add_subplot(gs[ch])
        ax.set_facecolor("#161b22")

        t   = np.array(all_times[ch])
        env = np.array(all_envelope[ch])
        step = max(1, len(t) // 4000)
        t_d, env_d = t[::step], env[::step]

        ax.plot(t_d, env_d, color=COLORS["envelope"], lw=1.1, alpha=0.9,
                label="Envelope")
        ax.axhline(THRESHOLD, color=COLORS["threshold"], lw=1.2,
                   linestyle="--", alpha=0.85, label=f"Threshold ({THRESHOLD})")

        # Mark above-threshold regions
        above = env >= THRESHOLD
        in_region = False
        region_start = 0
        for i, flag in enumerate(above):
            if flag and not in_region:
                region_start = i
                in_region = True
            elif not flag and in_region:
                ax.axvspan(t[region_start], t[i],
                           alpha=0.18, color=COLORS[CHANNEL_LABELS[ch].split()[0]]
                           if False else COLORS["threshold"])
                in_region = False
        if in_region:
            ax.axvspan(t[region_start], t[-1], alpha=0.18, color=COLORS["threshold"])

        # Command activation markers
        for (t_ev, label) in event_map[ch]:
            ax.axvline(t_ev, color=COLORS.get(label, "white"),
                       lw=1.8, linestyle=":", alpha=0.9)
            y_pos = THRESHOLD * 1.15
            ax.annotate(f"▲ {label}", xy=(t_ev, THRESHOLD),
                        xytext=(t_ev, y_pos),
                        fontsize=7, color=COLORS.get(label, "white"),
                        ha="center",
                        arrowprops=dict(arrowstyle="-", color=COLORS.get(label, "white"),
                                        lw=0.8, alpha=0.7))

        # Exercise shading
        t_cursor = 0.0
        for label, ci, _, dur in EXERCISES:
            color = COLORS.get(label, "#ffffff")
            ax.axvspan(t_cursor, t_cursor + dur, alpha=0.05, color=color)
            t_cursor += dur

        ax.set_ylabel(CHANNEL_LABELS[ch], color="#8b949e", fontsize=9)
        ax.tick_params(colors="#8b949e", labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        if ch == 0:
            ax.legend(loc="upper right", fontsize=7, framealpha=0.3,
                      facecolor="#161b22", edgecolor="#30363d", labelcolor="white")
        if ch == 3:
            ax.set_xlabel("Time (s)", color="#8b949e", fontsize=9)

    plt.savefig("plot2_threshold_events.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("  → Saved plot2_threshold_events.png")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(true_commands, predicted_commands):
    labels = COMMAND_NAMES  # ["UP", "DOWN", "LEFT", "RIGHT", "REST"]
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    label_to_idx = {l: i for i, l in enumerate(labels)}

    for true, pred in zip(true_commands, predicted_commands):
        ti = label_to_idx.get(true, -1)
        pi = label_to_idx.get(pred, -1)
        if ti >= 0 and pi >= 0:
            cm[ti][pi] += 1

    # Normalise rows to percentages
    row_sums = cm.sum(axis=1, keepdims=True).astype(float)
    row_sums[row_sums == 0] = 1
    cm_norm = cm / row_sums * 100

    # Accuracy
    correct = int(np.trace(cm))
    total   = int(cm.sum())
    accuracy = correct / total * 100 if total > 0 else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0d1117")
    fig.suptitle(f"Plot 3 — Motion Classification Confusion Matrix  "
                 f"(Overall accuracy: {accuracy:.1f}%)",
                 fontsize=14, color="white", fontweight="bold", y=1.02)

    # ── Left: raw counts ──────────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#161b22")
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, color="white", fontsize=10)
    ax.set_yticklabels(labels, color="white", fontsize=10)
    ax.set_xlabel("Predicted", color="#8b949e", fontsize=11)
    ax.set_ylabel("True", color="#8b949e", fontsize=11)
    ax.set_title("Raw Counts", color="white", fontsize=11, pad=8)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            txt_color = "white" if val < cm.max() * 0.6 else "#0d1117"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=11, color=txt_color, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color="white")

    # ── Right: normalised % ───────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#161b22")
    im2 = ax2.imshow(cm_norm, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(n)); ax2.set_yticks(range(n))
    ax2.set_xticklabels(labels, color="white", fontsize=10)
    ax2.set_yticklabels(labels, color="white", fontsize=10)
    ax2.set_xlabel("Predicted", color="#8b949e", fontsize=11)
    ax2.set_ylabel("True", color="#8b949e", fontsize=11)
    ax2.set_title("Row-Normalised (%)", color="white", fontsize=11, pad=8)
    ax2.tick_params(colors="#8b949e")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")

    for i in range(n):
        for j in range(n):
            pct = cm_norm[i, j]
            txt_color = "#0d1117" if 30 < pct < 80 else "white"
            ax2.text(j, i, f"{pct:.0f}%", ha="center", va="center",
                     fontsize=10, color=txt_color, fontweight="bold")

    cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.ax.yaxis.set_tick_params(color="white")
    cbar2.set_label("Recall %", color="white", fontsize=9)
    cbar2.ax.yaxis.set_tick_params(labelcolor="white")

    plt.tight_layout()
    plt.savefig("plot3_confusion_matrix.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("  → Saved plot3_confusion_matrix.png")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def print_banner():
    print("\n" + "═"*60)
    print("  EMG Signal Visualizer — OpenBCI Ganglion Edition")
    print("═"*60)
    print("""
  Electrode placement guide (recommended):
  ┌────────────────────────────────────────────┐
  │  CH1 (+/-) → Right lower forearm           │
  │  CH2 (+/-) → Right upper forearm           │
  │  CH3 (+/-) → Left lower forearm            │
  │  CH4 (+/-) → Left upper forearm            │
  │  GND       → Bony prominence (elbow tip)   │
  └────────────────────────────────────────────┘

  Each electrode pair: + over muscle belly, - ~2 cm away.
  Keep skin clean and dry. Press firmly to ensure contact.
""")

def main():
    print_banner()

    use_demo = not BRAINFLOW_AVAILABLE

    if not use_demo:
        ans = input("  Hardware connected and ready? [y/N] ").strip().lower()
        use_demo = ans not in ("y", "yes")

    if use_demo:
        print("\n  Running in DEMO mode (synthetic data).")
        result = generate_synthetic_session()
    else:
        print(f"\n  Serial port: {SERIAL_PORT}")
        print("  Press Ctrl+C at any time to abort and still generate plots.\n")
        result = run_live_session()

    all_raw, all_filtered, all_envelope, all_times, events, true_commands, predicted_commands = result

    print("\n" + "─"*60)
    print("  Generating plots …\n")

    fig1 = plot_raw_vs_filtered(all_raw, all_filtered, all_envelope, all_times)
    fig2 = plot_threshold_events(all_envelope, all_times, events)
    fig3 = plot_confusion_matrix(true_commands, predicted_commands)

    print("\n  All plots saved:")
    print("    • plot1_raw_vs_filtered.png")
    print("    • plot2_threshold_events.png")
    print("    • plot3_confusion_matrix.png")
    print("\n  Displaying plots … (close windows to exit)")

    plt.show()


if __name__ == "__main__":
    main()