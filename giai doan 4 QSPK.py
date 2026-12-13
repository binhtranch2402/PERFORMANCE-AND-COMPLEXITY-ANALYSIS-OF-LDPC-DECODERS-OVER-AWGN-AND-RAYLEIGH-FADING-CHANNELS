import csv
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erfc
from pyldpc import make_ldpc

from decoders import prepare_edge_data, decode_bp_log, decode_min_sum

# Cấu hình setup
SEED = 42
N_CODE, D_V, D_C, MAX_ITER = 120, 3, 6, 50
EB_N0_DB_LIST = np.arange(0.0, 13.0, 1.0) 
TARGET_FRAME_ERRORS, TARGET_BIT_ERRORS_BP, MAX_FRAMES = 100, 200, 500000  

# Chỉ test BP, MS và NMS với alpha tối ưu nhất (0.8) để tiết kiệm thời gian
CONFIGS = [("bp_log", None), ("min_sum", None), ("nms", 0.8)]

# Đường dẫn tuyệt đối
BASE_DIR = Path(r"B:\VSC\Microsoft VS Code\outputs")
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def create_ldpc_code():
    H, G = make_ldpc(N_CODE, D_V, D_C, systematic=True, sparse=True, seed=SEED)
    n, k = G.shape
    return H, G, n, k, k / n


def qpsk_modulate(bits):
    """Ánh xạ bit sang symbol QPSK (Gray mapping). E_s = 1."""
    # bits: 0 -> +1, 1 -> -1
    s_I = 1.0 - 2.0 * bits[0::2]
    s_Q = 1.0 - 2.0 * bits[1::2]
    return (s_I + 1j * s_Q) / np.sqrt(2.0)


def qpsk_demodulate_llr(y, sigma2_real, alpha_fading=None):
    """
    Tính LLR cho QPSK.
    y: Tín hiệu thu phức.
    sigma2_real: Phương sai nhiễu trên 1 chiều (I hoặc Q).
    alpha_fading: Biên độ fading (None nếu AWGN).
    """
    n = len(y) * 2
    llr = np.empty(n, dtype=float)
    
    alpha = 1.0 if alpha_fading is None else alpha_fading
    
    # Hệ số sqrt(2) bù cho việc chuẩn hóa năng lượng symbol
    factor = np.sqrt(2.0) / sigma2_real
    L_I = factor * alpha * y.real
    L_Q = factor * alpha * y.imag
    
    # Đan xen LLR
    llr[0::2] = L_I
    llr[1::2] = L_Q
    return llr


def save_csv(rows, filename):
    if not rows: return
    path = DATA_DIR / filename
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved: {path.resolve()}")


def simulate_qpsk(H, G, rate, decoder_name, alpha_param, edge_data, channel_type):
    n, k = G.shape
    rows = []
    
    label = decoder_name if alpha_param is None else f"{decoder_name}(alpha={alpha_param})"
    print(f"\n[{label}] - QPSK trên kênh {channel_type}")
    
    for snr_index, eb_n0_db in enumerate(EB_N0_DB_LIST):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, snr_index, 4 if channel_type=='AWGN' else 5]))
        eb = 10.0 ** (float(eb_n0_db) / 10.0)
        
        # QPSK: 2 bit/symbol. Es = 1 => Es = 2 * R * Eb.
        # sigma2_complex = N0 = 1 / (2 * R * Eb). Do đó sigma2_real = N0 / 2 = 1 / (4 * R * Eb)
        sigma2_real = 1.0 / (4.0 * rate * eb)
        sigma = np.sqrt(sigma2_real)

        bit_errors = 0
        cw_frame_errors = 0
        frames = 0
        iter_sum = 0.0
        decode_time = 0.0

        while ((bit_errors < TARGET_BIT_ERRORS_BP or cw_frame_errors < TARGET_FRAME_ERRORS) 
               and frames < MAX_FRAMES):
            
            msg = rng.integers(0, 2, size=k, dtype=np.int8)
            cw = (np.asarray(G @ msg).reshape(-1).astype(np.int64) % 2).astype(np.int8)
            
            # 1. Điều chế QPSK
            tx_symbols = qpsk_modulate(cw)
            
            # 2. Kênh truyền
            if channel_type == "AWGN":
                noise = sigma * (rng.standard_normal(len(tx_symbols)) + 1j * rng.standard_normal(len(tx_symbols)))
                rx_symbols = tx_symbols + noise
                alpha_fading = None
            else: # Rayleigh
                h = (rng.standard_normal(len(tx_symbols)) + 1j * rng.standard_normal(len(tx_symbols))) / np.sqrt(2.0)
                alpha_fading = np.abs(h)
                noise = sigma * (rng.standard_normal(len(tx_symbols)) + 1j * rng.standard_normal(len(tx_symbols)))
                # Coherent detection với perfect CSI
                rx_symbols = alpha_fading * tx_symbols + noise

            # 3. Tính LLR
            llr = qpsk_demodulate_llr(rx_symbols, sigma2_real, alpha_fading)

            # 4. Giải mã LDPC
            t0 = time.perf_counter()
            if decoder_name == "bp_log":
                dec, act_iter, conv = decode_bp_log(H, llr, MAX_ITER, edge_data=edge_data)
            elif decoder_name == "min_sum":
                dec, act_iter, conv = decode_min_sum(H, llr, MAX_ITER, alpha=1.0, edge_data=edge_data)
            elif decoder_name == "nms":
                dec, act_iter, conv = decode_min_sum(H, llr, MAX_ITER, alpha=alpha_param, edge_data=edge_data)
            decode_time += time.perf_counter() - t0

            # 5. Thống kê
            if act_iter: iter_sum += act_iter
            info_errs = int(np.count_nonzero(dec[:k] != msg))
            bit_errors += info_errs
            cw_frame_errors += int(np.any(dec != cw))
            frames += 1

        total_info = frames * k
        ber = bit_errors / total_info if total_info else 0.0
        fer_cw = cw_frame_errors / frames if frames else 0.0
        avg_iter = iter_sum / frames if frames else 0.0
        ms_per_frame = decode_time / frames * 1000.0 if frames else 0.0

        print(f"  Eb/N0={eb_n0_db:4.1f} dB: BER={ber:.3e}, FER={fer_cw:.3e}, frames={frames}, avg_iter={avg_iter:.1f}")

        rows.append({
            "channel": channel_type, "decoder": decoder_name, "alpha": alpha_param,
            "eb_n0_db": float(eb_n0_db), "ber": float(ber), "fer_codeword": float(fer_cw),
            "frames_run": frames, "avg_actual_iter": float(avg_iter), "runtime_ms_per_frame": float(ms_per_frame)
        })
    return rows


def plot_qpsk(all_rows):
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))
    colors = {'bp_log': 'r', 'min_sum': 'g', 'nms': '#4292c6'}
    labels = {'bp_log': 'BP', 'min_sum': 'Min-Sum', 'nms': 'NMS (alpha=0.8)'}

    for idx, channel in enumerate(["AWGN", "Rayleigh"]):
        ax = axs[idx]
        ch_rows = [r for r in all_rows if r["channel"] == channel]
        
        groups = {}
        for r in ch_rows:
            key = r["decoder"] if r["alpha"] is None else f"{r['decoder']}_{r['alpha']}"
            groups.setdefault(key, []).append(r)
            
        for key, rows in groups.items():
            x = [r["eb_n0_db"] for r in rows]
            y = [r["ber"] for r in rows if r["ber"] > 0]
            x_valid = [r["eb_n0_db"] for r in rows if r["ber"] > 0]
            
            dec_type = key.split("_")[0]
            ax.semilogy(x_valid, y, color=colors.get(dec_type, 'k'), marker='o', label=labels.get(dec_type, dec_type))
                
        ax.set_title(f"QPSK - Kênh {channel}")
        ax.set_xlabel(r"\(E_b/N_0\) (dB)")
        ax.set_ylabel("BER")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.set_ylim([1e-6, 1])
        ax.legend()
        
    plt.tight_layout()
    p = FIGURE_DIR / "stage4_qpsk_comparison.png"
    plt.savefig(p, dpi=250)
    plt.close()
    print(f"\nĐã lưu đồ thị QPSK tại: {p.resolve()}")


if __name__ == "__main__":
    print("PHẦN MỞ RỘNG — HỆ THỐNG QPSK TRÊN AWGN VÀ RAYLEIGH")
    H, G, n, k, rate = create_ldpc_code()
    edge_data = prepare_edge_data(H)

    # Warmup JIT
    dummy_llr = np.zeros(n, dtype=float)
    decode_bp_log(H, dummy_llr, MAX_ITER, edge_data=edge_data)
    decode_min_sum(H, dummy_llr, MAX_ITER, alpha=0.8, edge_data=edge_data)

    all_rows = []
    for channel in ["AWGN", "Rayleigh"]:
        for dec_name, alpha in CONFIGS:
            rows = simulate_qpsk(H, G, rate, dec_name, alpha, edge_data, channel)
            all_rows.extend(rows)

    save_csv(all_rows, "stage4_qpsk_results.csv")
    plot_qpsk(all_rows)
    print("\nHOÀN THÀNH PHẦN MỞ RỘNG QPSK.")