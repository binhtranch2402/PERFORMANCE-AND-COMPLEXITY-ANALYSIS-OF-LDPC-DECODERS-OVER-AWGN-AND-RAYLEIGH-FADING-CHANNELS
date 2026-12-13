import csv
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.special import erfc
from pyldpc import make_ldpc

from decoders import prepare_edge_data, decode_bp_log, decode_min_sum

warnings.filterwarnings('ignore', category=UserWarning)

# Cấu hình setup
SEED = 42
N_CODE, D_V, D_C, MAX_ITER = 120, 3, 6, 50
EB_N0_DB_LIST = np.arange(0.0, 13.0, 1.0) 
TARGET_FRAME_ERRORS, TARGET_BIT_ERRORS_BP, MAX_FRAMES = 100, 200, 500000  

NMS_ALPHA_LIST = (0.6, 0.75, 0.8, 0.9)

# Chọn thư mục lưu hình ảnh 
DATA_DIR = Path("outputs/data")
FIGURE_DIR = Path("outputs/figures")
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def theoretical_rayleigh_ber(eb_n0_db):
    eb_n0 = 10.0 ** (np.asarray(eb_n0_db, dtype=float) / 10.0)
    return 0.5 * (1.0 - np.sqrt(eb_n0 / (1.0 + eb_n0)))


def save_csv(rows, filename):
    if not rows:
        return
    path = DATA_DIR / filename
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved: {path.resolve()}")


def create_ldpc_code():
    H, G = make_ldpc(N_CODE, D_V, D_C, systematic=True, sparse=True, seed=SEED)
    n, k = G.shape
    rate = k / n
    print(f"LDPC: H={H.shape}, G={G.shape}, n={n}, k={k}, R={rate:.4f}, MAX_ITER={MAX_ITER}")
    return H, G, n, k, rate

def simulate_rayleigh(H, G, rate, decoder_name, alpha_param, edge_data):
    n, k = G.shape
    rows = []

    label = decoder_name if alpha_param is None else f"{decoder_name}(α={alpha_param})"
    print(f"\n[{label}] trên kênh Rayleigh")
    
    for snr_index, eb_n0_db in enumerate(EB_N0_DB_LIST):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, snr_index]))
        eb = 10.0 ** (float(eb_n0_db) / 10.0)
        
        sigma2 = 1.0 / (2.0 * rate * eb)
        sigma = np.sqrt(sigma2)

        bit_errors = 0
        info_frame_errors = 0
        cw_frame_errors = 0
        nonconv = 0
        miscorrect = 0
        frames = 0
        iter_sum = 0.0
        iter_count = 0
        decode_time = 0.0
        sim_t0 = time.perf_counter()

        while ((bit_errors < TARGET_BIT_ERRORS_BP
                or cw_frame_errors < TARGET_FRAME_ERRORS)
               and frames < MAX_FRAMES):
            
            msg = rng.integers(0, 2, size=k, dtype=np.int8)
            cw = (np.asarray(G @ msg).reshape(-1).astype(np.int64) % 2).astype(np.int8)
            
            x = 1.0 - 2.0 * cw.astype(float)
            
            h = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
            alpha_fading = np.abs(h) 
            
            noise = sigma * rng.standard_normal(n)
            y = alpha_fading * x + noise
            
            llr = 2.0 * alpha_fading * y / sigma2

            t0 = time.perf_counter()
            if decoder_name == "bp_log":
                dec, act_iter, conv = decode_bp_log(H, llr, MAX_ITER, edge_data=edge_data)
            elif decoder_name == "min_sum":
                dec, act_iter, conv = decode_min_sum(H, llr, MAX_ITER, alpha=1.0, edge_data=edge_data)
            elif decoder_name == "nms":
                dec, act_iter, conv = decode_min_sum(H, llr, MAX_ITER, alpha=alpha_param, edge_data=edge_data)
            else:
                raise ValueError(decoder_name)
            decode_time += time.perf_counter() - t0

            if act_iter is not None:
                iter_sum += act_iter
                iter_count += 1
            if not conv:
                nonconv += 1

            info_errs = int(np.count_nonzero(dec[:k] != msg))
            bit_errors += info_errs
            info_frame_errors += int(info_errs > 0)
            cw_wrong = int(np.any(dec != cw))
            cw_frame_errors += cw_wrong
            if conv and cw_wrong:
                miscorrect += 1
            frames += 1

        sim_time = time.perf_counter() - sim_t0
        total_info = frames * k
        ber = bit_errors / total_info if total_info else 0.0
        fer_info = info_frame_errors / frames if frames else 0.0
        fer_cw = cw_frame_errors / frames if frames else 0.0
        conv_rate = (frames - nonconv) / frames if frames else None
        avg_iter = iter_sum / iter_count if iter_count else None
        ms_per_frame = decode_time / frames * 1000.0 if frames else 0.0
        throughput = total_info / decode_time if decode_time > 0 else 0.0

        reached = (bit_errors >= TARGET_BIT_ERRORS_BP and cw_frame_errors >= TARGET_FRAME_ERRORS)

        iter_str = f"{avg_iter:.1f}" if avg_iter else "N/A"
        print(f"  Eb/N0={eb_n0_db:4.1f} dB: BER={ber:.3e}, "
              f"FER_cw={fer_cw:.3e}, frames={frames}, "
              f"avg_iter={iter_str}, conv={conv_rate:.2%}, "
              f"{ms_per_frame:.2f} ms/frame")

        rows.append({
            "decoder": decoder_name,
            "alpha": alpha_param,
            "eb_n0_db": float(eb_n0_db),
            "sigma2": float(sigma2),
            "ber": float(ber),
            "fer_information": float(fer_info),
            "fer_codeword": float(fer_cw),
            "frames_run": frames,
            "bit_errors": bit_errors,
            "total_info_bits": total_info,
            "codeword_frame_errors": cw_frame_errors,
            "target_reached": bool(reached),
            "nonconverged_frames": nonconv,
            "miscorrection_frames": miscorrect,
            "syndrome_convergence_rate": float(conv_rate) if conv_rate is not None else None,
            "avg_actual_iter": float(avg_iter) if avg_iter else None,
            "decode_runtime_s": float(decode_time),
            "simulation_runtime_s": float(sim_time),
            "runtime_ms_per_frame": float(ms_per_frame),
            "information_throughput_bit_s": float(throughput),
            "uncoded_rayleigh_theory_ber": float(theoretical_rayleigh_ber(eb_n0_db)),
        })
    return rows

def main():
    print("GIAI ĐOẠN 3 — KÊNH RAYLEIGH FADING ")
    H, G, n, k, rate = create_ldpc_code()
    edge_data = prepare_edge_data(H)

    configs = [("bp_log", None), ("min_sum", None)] + [("nms", a) for a in NMS_ALPHA_LIST]

    all_rows = []
    for decoder_name, alpha in configs:
        rows = simulate_rayleigh(H, G, rate, decoder_name, alpha, edge_data)
        all_rows.extend(rows)

    save_csv(all_rows, "stage3_decoders_rayleigh.csv")
    print("\nHOÀN THÀNH GIAI ĐOẠN 3.")

if __name__ == "__main__":
    main()