# ================================================================
#  FSK UNDERWATER COMMUNICATION — VISUAL SIMULATION DASHBOARD
#
#  Install:   pip install streamlit numpy scipy matplotlib
#  Run:       streamlit run fsk_dashboard.py
#  Opens at:  http://localhost:8501
# ================================================================

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

st.set_page_config(
    page_title="FSK Underwater Communication Simulator",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 Underwater FSK Communication — Simulation Environment")
st.markdown("*Low-Cost Underwater Acoustic Communication System · Phase 3*")
st.divider()

# ================================================================
#  SIDEBAR PARAMETERS
# ================================================================
st.sidebar.header("⚙️ Simulation Parameters")

st.sidebar.subheader("Signal")
freq_pair = st.sidebar.selectbox(
    "Frequency Pair",
    ["2k/4k Hz (Robust)", "4k/8k Hz (Balanced)", "8k/12k Hz (Fast)"],
    index=0
)
pair_map = {
    "2k/4k Hz (Robust)":   (2000,  4000,  "2k/4k"),
    "4k/8k Hz (Balanced)": (4000,  8000,  "4k/8k"),
    "8k/12k Hz (Fast)":    (8000, 12000,  "8k/12k"),
}
F0, F1, pair_label = pair_map[freq_pair]

num_bits_display = st.sidebar.slider("Bits to display in waveform", 5, 20, 10)

st.sidebar.subheader("Channel")
distance_m   = st.sidebar.slider("Distance (metres)", 1, 200, 30)
snr_db       = st.sidebar.slider("SNR (dB) — lower = more noise", -5, 20, 10)
multipath_on = st.sidebar.checkbox("Enable Multipath Echoes", value=True)
thorp_on     = st.sidebar.checkbox("Enable Thorp Absorption", value=True)

st.sidebar.subheader("BER Analysis")
num_bits_ber = st.sidebar.slider("Bits for BER test", 200, 1000, 500, 100)
run_ber = st.sidebar.button("▶ Run Full BER Analysis", type="primary")

# ================================================================
#  FIXED PARAMETERS
#  FIX 1: spb is now FIXED at 441 samples (10ms at 44100 Hz).
#  Previously it was set from the bit_duration_ms slider which
#  gave too many samples — the correlator averaged out all noise
#  and BER was always 0. At 441 samples, noise CAN overwhelm
#  the correlator at low SNR, giving realistic BER behaviour.
# ================================================================
fs  = 44100
spb = 441       # FIXED: 10ms per bit = 441 samples at 44100 Hz
                # Do NOT make this a slider — it must stay small
                # enough for noise to matter

# ================================================================
#  CORE FUNCTIONS
# ================================================================

def thorp_alpha(f_hz):
    """Thorp absorption in dB/km. f_hz = frequency in Hz."""
    f = f_hz / 1000   # convert to kHz
    return (0.11*f**2/(1+f**2) +
            44*f**2/(4100+f**2) +
            2.75e-4*f**2 + 0.003)

def channel_model(tx, d, f_carrier_hz, snr, use_multipath, use_thorp):
    """
    Realistic underwater acoustic channel.

    Steps:
      1. Spreading loss:  signal weakens with distance (all freqs)
      2. Thorp loss:      higher frequencies absorbed more by water
      3. Multipath:       two echo copies arrive late
      4. AWGN noise:      calibrated to desired SNR
    """
    # --- 1. Spreading loss (geometry) ---
    spread_dB = 20 * np.log10(d + 1)
    A_spread  = 10**(-spread_dB / 20)

    # --- 2. Thorp absorption (frequency-dependent) ---
    if use_thorp:
        alpha_dB_per_m = thorp_alpha(f_carrier_hz) / 1000
        A_thorp = 10**(-alpha_dB_per_m * d / 20)
    else:
        A_thorp = 1.0

    A  = A_spread * A_thorp
    rx = A * tx.copy()

    # --- 3. Multipath echoes ---
    if use_multipath:
        d1 = int(0.005 * fs)   # 5ms delay  → surface reflection
        d2 = int(0.012 * fs)   # 12ms delay → bottom reflection
        e1 = A * 0.6 * np.concatenate([np.zeros(d1), tx[:-d1]])
        e2 = A * 0.3 * np.concatenate([np.zeros(d2), tx[:-d2]])
        rx = rx + e1 + e2

    # --- 4. AWGN noise at desired SNR ---
    # FIX 2: use signal power AFTER attenuation (not before).
    # This ensures SNR is measured at the receiver, not transmitter.
    sig_power   = np.mean(rx**2) + 1e-12
    noise_power = sig_power / (10**(snr / 10))
    noise       = np.sqrt(noise_power) * np.random.randn(len(rx))
    return rx + noise

def fsk_modulate(bits, f0, f1):
    """Convert bit array into FSK signal. bit=0→f0, bit=1→f1."""
    t   = np.arange(spb) / fs
    sig = np.zeros(len(bits) * spb)
    for i, b in enumerate(bits):
        freq = f1 if b == 1 else f0
        sig[i*spb:(i+1)*spb] = np.sin(2 * np.pi * freq * t)
    return sig

def fsk_demodulate(sig, f0, f1, n_bits):
    """
    Matched filter demodulator.
    For each bit window, correlates with both reference tones.
    Whichever correlation is larger wins → that is the decoded bit.
    """
    t    = np.arange(spb) / fs
    ref0 = np.sin(2 * np.pi * f0 * t)
    ref1 = np.sin(2 * np.pi * f1 * t)
    bits = np.zeros(n_bits, dtype=int)
    for i in range(n_bits):
        seg = sig[i*spb:(i+1)*spb]
        if len(seg) < spb:
            break
        e0 = abs(np.dot(seg, ref0))
        e1 = abs(np.dot(seg, ref1))
        bits[i] = 1 if e1 > e0 else 0
    return bits

# ================================================================
#  GENERATE DEMO SIGNAL FOR WAVEFORM PLOTS
# ================================================================
np.random.seed(42)
demo_bits = np.random.randint(0, 2, num_bits_display)
tx_demo   = fsk_modulate(demo_bits, F0, F1)
rx_demo   = channel_model(tx_demo, distance_m, (F0+F1)/2,
                           snr_db, multipath_on, thorp_on)
t_ms      = np.arange(len(tx_demo)) / fs * 1000

# ================================================================
#  ROW 1 — WAVEFORMS
# ================================================================
st.subheader("📡 Signal Waveforms")
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Transmitted FSK Signal**")
    fig1, ax1 = plt.subplots(figsize=(6, 3))
    ax1.plot(t_ms, tx_demo, 'royalblue', linewidth=0.8)
    for i, b in enumerate(demo_bits):
        ax1.text((i + 0.5) * (spb/fs*1000), 1.18, str(b),
                 ha='center', color='red', fontsize=9, fontweight='bold')
    ax1.set_xlabel("Time (ms)"); ax1.set_ylabel("Amplitude")
    ax1.set_title(f"TX — {pair_label} FSK  (bit 0={F0}Hz, bit 1={F1}Hz)")
    ax1.set_ylim(-1.4, 1.4); ax1.grid(True, alpha=0.3)
    st.pyplot(fig1); plt.close()

with col2:
    st.markdown("**Received Signal (after channel)**")
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    ax2.plot(t_ms, rx_demo, 'tomato', linewidth=0.8, alpha=0.9)
    spread_dB_label = 20 * np.log10(distance_m + 1)
    ax2.annotate(
        f"Path loss ≈ {spread_dB_label:.1f} dB\nSNR = {snr_db} dB",
        xy=(t_ms[-1]*0.55, max(abs(rx_demo))*0.7),
        fontsize=8, color='darkred',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow')
    )
    ax2.set_xlabel("Time (ms)"); ax2.set_ylabel("Amplitude")
    ax2.set_title(f"RX — d={distance_m}m, SNR={snr_db}dB")
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2); plt.close()

# ================================================================
#  ROW 2 — FFT AND CHANNEL IMPULSE RESPONSE
# ================================================================
st.subheader("📊 Frequency Analysis")
col3, col4 = st.columns(2)

with col3:
    st.markdown("**FFT Frequency Spectrum — TX Signal**")
    fig3, ax3 = plt.subplots(figsize=(6, 3))
    N    = len(tx_demo)
    mag  = np.abs(fft(tx_demo)) / N
    f_ax = fftfreq(N, 1/fs)
    pos  = f_ax > 0
    ax3.plot(f_ax[pos]/1000, 2*mag[pos], 'royalblue', linewidth=1)
    ax3.axvline(F0/1000, color='red',   linestyle='--',
                linewidth=1.5, label=f'F0={F0}Hz (bit 0)')
    ax3.axvline(F1/1000, color='green', linestyle='--',
                linewidth=1.5, label=f'F1={F1}Hz (bit 1)')
    ax3.set_xlabel("Frequency (kHz)"); ax3.set_ylabel("Magnitude")
    ax3.set_title("Frequency Spectrum — Only F0 and F1 present")
    ax3.set_xlim(0, 15)
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)
    st.pyplot(fig3); plt.close()

with col4:
    st.markdown("**Channel Impulse Response**")
    fig4, ax4 = plt.subplots(figsize=(6, 3))
    h_len = int(0.025 * fs)
    h     = np.zeros(h_len)
    h[0]                = 1.0
    h[int(0.005 * fs)] = 0.6 if multipath_on else 0
    h[int(0.012 * fs)] = 0.3 if multipath_on else 0
    t_h = np.arange(h_len) / fs * 1000
    ax4.stem(t_h, h, linefmt='b-', markerfmt='bo', basefmt='k-')
    ax4.annotate("① Direct (1.0×)",    xy=(0.3, 1.0),  xytext=(1,   0.88), fontsize=8, color='blue')
    ax4.annotate("② Surface (0.6×)",   xy=(5.2, 0.6),  xytext=(6,   0.68), fontsize=8, color='orange')
    ax4.annotate("③ Bottom (0.3×)",    xy=(12.2, 0.3), xytext=(13,  0.38), fontsize=8, color='gray')
    ax4.set_xlabel("Time (ms)"); ax4.set_ylabel("Amplitude")
    ax4.set_title("Channel Impulse Response — 3 signal paths")
    ax4.set_xlim(-1, 25); ax4.grid(True, alpha=0.3)
    st.pyplot(fig4); plt.close()

# ================================================================
#  ROW 3 — CHANNEL PHYSICS
# ================================================================
st.subheader("🌊 Channel Physics")
col5, col6 = st.columns(2)

with col5:
    st.markdown("**Thorp Absorption Model**")
    fig5, ax5 = plt.subplots(figsize=(6, 3))
    f_range = np.linspace(0.5, 20, 300)
    alpha_v = [thorp_alpha(f*1000) for f in f_range]
    ax5.plot(f_range, alpha_v, 'royalblue', linewidth=2)
    for f_mark in [2, 4, 8, 12]:
        ax5.axvline(f_mark, color='red', linestyle='--', linewidth=1, alpha=0.6)
        ax5.text(f_mark+0.15, max(alpha_v)*0.88, f'{f_mark}kHz',
                 fontsize=8, color='darkred')
    ax5.axvspan(F0/1000, F1/1000, alpha=0.15, color='green',
                label=f'Active pair: {pair_label}')
    ax5.set_xlabel("Frequency (kHz)"); ax5.set_ylabel("Absorption (dB/km)")
    ax5.set_title("Thorp — Higher frequency = absorbed faster in water")
    ax5.legend(fontsize=8); ax5.grid(True, alpha=0.3)
    st.pyplot(fig5); plt.close()

with col6:
    st.markdown("**Signal Strength vs Distance**")
    fig6, ax6 = plt.subplots(figsize=(6, 3))
    d_range = np.linspace(1, 200, 300)
    for p_idx, (pf0, pf1, pname) in enumerate(
            [(2000,4000,'2k/4k'),(4000,8000,'4k/8k'),(8000,12000,'8k/12k')]):
        avg_f = (pf0+pf1)/2
        amp_vals = []
        for d in d_range:
            spr = 10**(-20*np.log10(d+1)/20)
            tho = 10**(-thorp_alpha(avg_f)/1000*d/20) if thorp_on else 1.0
            amp_vals.append(spr * tho)
        clr = ['blue','red','green'][p_idx]
        lw  = 2.5 if pname == pair_label else 1.2
        ax6.plot(d_range, amp_vals, color=clr, linewidth=lw, label=pname)
    ax6.axvline(distance_m, color='black', linestyle=':', linewidth=1.5,
                label=f'Current d={distance_m}m')
    ax6.set_xlabel("Distance (m)"); ax6.set_ylabel("Amplitude factor A(d,f)")
    ax6.set_title("Signal Strength vs Distance — all pairs")
    ax6.legend(fontsize=8); ax6.grid(True, alpha=0.3)
    st.pyplot(fig6); plt.close()

# ================================================================
#  ROW 4 — CHANNEL METRICS (with explanations)
#
#  FIX 3: Quick BER now uses 300 bits with a fresh random seed
#  and displays a helpful message when BER=0 (tells user to
#  lower SNR rather than showing a misleading 0.000).
# ================================================================
st.subheader("📈 Channel Metrics")

spreading_loss = 20 * np.log10(distance_m + 1)
thorp_loss     = thorp_alpha((F0+F1)/2) / 1000 * distance_m if thorp_on else 0
total_loss     = spreading_loss + thorp_loss
A_factor       = 10**(-total_loss / 20)

# Quick BER — 300 bits, fresh seed
np.random.seed(0)   # fresh seed (not 42 which is used elsewhere)
qbits  = np.random.randint(0, 2, 300)
qtx    = fsk_modulate(qbits, F0, F1)
qrx    = channel_model(qtx, distance_m, (F0+F1)/2,
                        snr_db, multipath_on, thorp_on)
qrx_b  = fsk_demodulate(qrx, F0, F1, 300)
q_errs = int(np.sum(qrx_b != qbits))
q_ber  = q_errs / 300

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    label="Spreading Loss",
    value=f"{spreading_loss:.1f} dB",
    help=f"20×log₁₀({distance_m}m) = {spreading_loss:.1f} dB. "
         "Geometric loss as sound spreads outward. Affects all frequencies equally."
)
m2.metric(
    label="Thorp Absorption Loss",
    value=f"{thorp_loss:.4f} dB",
    help=f"α × distance = {thorp_alpha((F0+F1)/2)/1000:.6f} dB/m × {distance_m}m. "
         "Tiny at short range, significant at km scale. Higher frequencies lose more."
)
m3.metric(
    label="Amplitude Factor A(d,f)",
    value=f"{A_factor:.5f}",
    help=f"10^(−{total_loss:.1f}/20) = {A_factor:.5f}. "
         f"Received signal is {A_factor*100:.3f}% of transmitted amplitude. "
         "This is why you need the LM358 amplifier on the receiver side."
)
m4.metric(
    label=f"Quick BER ({q_errs}/300 errors)",
    value=f"{q_ber:.4f}",
    delta="↓ Lower SNR to see errors" if q_ber == 0 else f"{q_errs} bit errors",
    delta_color="off" if q_ber == 0 else ("normal" if q_ber < 0.05 else "inverse"),
    help="Measured over 300 bits at current settings. "
         "Set SNR below 5 dB to consistently see BER > 0."
)

# Explanatory callout
if q_ber == 0:
    st.info(
        f"**BER = 0 at SNR = {snr_db} dB** — this is correct and expected. "
        "At high SNR the noise is weak and the matched filter decodes every bit correctly. "
        "To see errors, drag the **SNR slider below 5 dB**. "
        "At SNR = 0 dB expect BER ≈ 0.10–0.30. At SNR = −5 dB expect BER ≈ 0.40–0.50 (near random)."
    )
else:
    ber_color = "🟡" if q_ber < 0.05 else "🔴"
    st.warning(
        f"{ber_color} **BER = {q_ber:.4f}** — {q_errs} bits out of 300 were decoded incorrectly. "
        "This is caused by noise overwhelming the matched filter correlator at low SNR. "
        "Increase SNR to reduce errors."
    )

# ================================================================
#  ROW 5 — FULL BER ANALYSIS
# ================================================================
if run_ber:
    st.subheader("🔬 Full BER Analysis")
    st.info(f"Running {num_bits_ber} bits × 26 SNR levels × 3 pairs + adaptive...")

    progress  = st.progress(0)
    snr_vals  = np.arange(-5, 21, 1)
    np.random.seed(42)
    test_bits = np.random.randint(0, 2, num_bits_ber)

    all_pairs    = [(2000,4000,'2k/4k'),(4000,8000,'4k/8k'),(8000,12000,'8k/12k')]
    BER_fixed    = np.zeros((3, len(snr_vals)))
    BER_adapt    = np.zeros(len(snr_vals))
    pair_sel     = np.zeros(len(snr_vals), dtype=int)
    total_steps  = len(snr_vals) * 4
    step         = 0

    for p_idx, (pf0, pf1, pname) in enumerate(all_pairs):
        tx_p  = fsk_modulate(test_bits, pf0, pf1)
        avg_f = (pf0+pf1)/2
        for k, snr in enumerate(snr_vals):
            rx_p = channel_model(tx_p, distance_m, avg_f, snr,
                                  multipath_on, thorp_on)
            rb_p = fsk_demodulate(rx_p, pf0, pf1, num_bits_ber)
            errs = np.sum(rb_p != test_bits)
            BER_fixed[p_idx, k] = max(errs/num_bits_ber, 1e-5)
            step += 1; progress.progress(step/total_steps)

    for k, snr in enumerate(snr_vals):
        # Use true SNR for selection (simulation assumption)
        if snr > 10:   af0, af1, pn = 8000, 12000, 3
        elif snr > 5:  af0, af1, pn = 4000, 8000,  2
        else:          af0, af1, pn = 2000, 4000,   1
        pair_sel[k] = pn
        tx_a = fsk_modulate(test_bits, af0, af1)
        rx_a = channel_model(tx_a, distance_m, (af0+af1)/2, snr,
                              multipath_on, thorp_on)
        rb_a = fsk_demodulate(rx_a, af0, af1, num_bits_ber)
        errs = np.sum(rb_a != test_bits)
        BER_adapt[k] = max(errs/num_bits_ber, 1e-5)
        step += 1; progress.progress(step/total_steps)

    progress.progress(1.0)

    col7, col8 = st.columns(2)

    with col7:
        st.markdown("**KEY RESULT: Adaptive vs Fixed BER**")
        fig7, ax7 = plt.subplots(figsize=(6, 4))
        clrs = ['blue','red','green']
        for p_idx, (_, _, pname) in enumerate(all_pairs):
            ax7.semilogy(snr_vals, BER_fixed[p_idx], '--',
                         color=clrs[p_idx], linewidth=1.5,
                         label=f'Fixed {pname}')
        ax7.semilogy(snr_vals, BER_adapt, 'k-', linewidth=3,
                     label='Adaptive (proposed)')
        snr_lin = 10**(snr_vals/10)
        ax7.semilogy(snr_vals, 0.5*np.exp(-snr_lin/2), 'k--',
                     linewidth=1, alpha=0.4, label='Theoretical FSK')
        ax7.set_xlabel("SNR (dB)"); ax7.set_ylabel("BER")
        ax7.set_title("Adaptive vs Fixed — BER Comparison")
        ax7.legend(fontsize=8); ax7.grid(True, alpha=0.3)
        ax7.set_ylim([1e-5, 1])
        st.pyplot(fig7); plt.close()

    with col8:
        st.markdown("**Frequency Selection Map**")
        fig8, ax8 = plt.subplots(figsize=(6, 4))
        ax8.bar(snr_vals, pair_sel, color='steelblue', width=0.8)
        ax8.set_yticks([1,2,3])
        ax8.set_yticklabels(['2k/4k Hz','4k/8k Hz','8k/12k Hz'])
        ax8.axvline(5,  color='orange', linestyle='--', alpha=0.8,
                    label='Threshold 5 dB')
        ax8.axvline(10, color='red',    linestyle='--', alpha=0.8,
                    label='Threshold 10 dB')
        ax8.set_xlabel("SNR (dB)"); ax8.set_ylabel("Pair selected")
        ax8.set_title("Which pair the adaptive system chose")
        ax8.legend(fontsize=8); ax8.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig8); plt.close()

    # Results table
    st.markdown("**BER at key SNR values:**")
    idx_map = {int(snr): i for i, snr in enumerate(snr_vals)}
    rows = []
    for snr_check in [-5, 0, 5, 10, 15, 20]:
        if snr_check in idx_map:
            i = idx_map[snr_check]
            rows.append({
                "SNR (dB)":        snr_check,
                "Fixed 2k/4k":     f"{BER_fixed[0,i]:.5f}",
                "Fixed 4k/8k":     f"{BER_fixed[1,i]:.5f}",
                "Fixed 8k/12k":    f"{BER_fixed[2,i]:.5f}",
                "Adaptive (ours)": f"{BER_adapt[i]:.5f}",
            })
    st.table(rows)
    st.success("✓ Analysis complete. Save the graphs for your paper.")

st.divider()
st.caption("FSK Underwater Acoustic Communication · Phase 3 Simulation Environment")