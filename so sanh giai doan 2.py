import csv
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.special import erfc
from pyldpc import make_ldpc, decode as pyldpc_decode

from decoders import prepare_edge_data, decode_bp_log, decode_min_sum

warnings.filterwarnings('ignore', category=UserWarning)

#CAU HINH
SEED = 42
N_CODE, D_V, D_C, MAX_ITER = 120, 3, 6, 50
EB_N0_DB_LIST = np.arange(0.0, 11.0, 1.0)
TARGET_BIT_ERRORS = 200
TARGET_FRAME_ERRORS = 100      # đồng bộ GĐ1
MAX_FRAMES = 30000             # đủ để chạm target tại 4 dB
NMS_ALPHA_LIST = (0.6, 0.75, 0.8, 0.9)
DATA_DIR = Path("outputs/data")
FIGURE_DIR = Path("outputs/figures")
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def theoretical_bpsk_ber(eb_n0_db):
    eb = 10.0 ** (np.asarray(eb_n0_db, dtype=float) / 10.0)
    return 0.5 * erfc(np.sqrt(eb))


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
    """Tạo và verify ma trận LDPC (H@G=0, G systematic)."""
    H, G = make_ldpc(N_CODE, D_V, D_C, systematic=True, sparse=True, seed=SEED)
    n, k = G.shape
    hg = H @ G
    hg = hg.toarray() if hasattr(hg, "toarray") else np.asarray(hg)
    g0 = G[:k, :]
    g0 = g0.toarray() if hasattr(g0, "toarray") else np.asarray(g0)
    if np.any(np.asarray(hg, dtype=np.int64) % 2):
        raise RuntimeError("Mã LDPC không hợp lệ: H @ G != 0 (mod 2).")
    if not np.array_equal(g0.astype(int) % 2, np.eye(k, dtype=int)):
        raise RuntimeError("G không systematic tại k bit đầu; dec[:k] không hợp lệ.")
    return H, G, n, k, k / n


def decode_bp_pyldpc(H, y, sigma2, max_iter):
    """pyldpc wrapper — chỉ dùng làm baseline verification BER."""
    snr_db = 10.0 * np.log10(1.0 / sigma2)
    dec = np.asarray(pyldpc_decode(H, y, snr=snr_db,
                                   maxiter=max_iter)).reshape(-1).astype(np.int8)
    syndrome = np.asarray(H @ dec).reshape(-1)
    converged = not np.any(syndrome % 2)
    return dec, None, converged  # pyldpc không trả actual_iter

def simulate_one_config(H, G, rate, decoder_name, alpha, edge_data):
    """Chạy 1 config (decoder + alpha) trên toàn SNR range."""
    n, k = G.shape
    rows = []

    label = decoder_name if alpha is None else f"{decoder_name}(α={alpha})"
    print(f"\n[{label}]")
    for snr_index, eb_n0_db in enumerate(EB_N0_DB_LIST):
        # Cùng seed cho mọi config tại cùng SNR → fair comparison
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

        # while logic: (A or B) and C (đồng bộ GĐ1)
        while ((bit_errors < TARGET_BIT_ERRORS
                or cw_frame_errors < TARGET_FRAME_ERRORS)
               and frames < MAX_FRAMES):
            msg = rng.integers(0, 2, size=k, dtype=np.int8)
            cw = (np.asarray(G @ msg).reshape(-1).astype(np.int64)
                  % 2).astype(np.int8)
            rx = 1.0 - 2.0 * cw.astype(float) + sigma * rng.standard_normal(n)

            t0 = time.perf_counter()
            if decoder_name == "bp_pyldpc":
                dec, act_iter, conv = decode_bp_pyldpc(
                    H, rx, sigma2, MAX_ITER)
            else:
                llr = 2.0 * rx / sigma2
                if decoder_name == "bp_log":
                    dec, act_iter, conv = decode_bp_log(
                        H, llr, MAX_ITER, edge_data=edge_data)
                elif decoder_name == "min_sum":
                    dec, act_iter, conv = decode_min_sum(
                        H, llr, MAX_ITER, alpha=1.0, edge_data=edge_data)
                elif decoder_name == "nms":
                    dec, act_iter, conv = decode_min_sum(
                        H, llr, MAX_ITER, alpha=alpha, edge_data=edge_data)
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

        reached = (bit_errors >= TARGET_BIT_ERRORS
                   and cw_frame_errors >= TARGET_FRAME_ERRORS)

        iter_str = f"{avg_iter:.1f}" if avg_iter else "N/A"
        status = "target reached" if reached else f"cw errs {cw_frame_errors}/{TARGET_FRAME_ERRORS}"
        print(f"  Eb/N0={eb_n0_db:4.1f} dB: BER={ber:.3e}, "
              f"FER_cw={fer_cw:.3e}, frames={frames}, "
              f"avg_iter={iter_str}, conv={conv_rate:.2%}, "
              f"miscorr={miscorrect}, "
              f"{ms_per_frame:.2f} ms/frame, {status}")

        rows.append({
            "decoder": decoder_name,
            "alpha": alpha,
            "eb_n0_db": float(eb_n0_db),
            "sigma2": float(sigma2),
            "ber": float(ber),
            "fer_information": float(fer_info),
            "fer_codeword": float(fer_cw),
            "frames_run": frames,
            "information_frame_errors": info_frame_errors,
            "codeword_frame_errors": cw_frame_errors,
            "bit_errors": bit_errors,
            "total_info_bits": total_info,
            "target_reached": bool(reached),
            "nonconverged_frames": nonconv,
            "miscorrection_frames": miscorrect,
            "syndrome_convergence_rate": float(conv_rate) if conv_rate is not None else None,
            "avg_actual_iter": float(avg_iter) if avg_iter else None,
            "decode_runtime_s": float(decode_time),
            "simulation_runtime_s": float(sim_time),
            "runtime_ms_per_frame": float(ms_per_frame),
            "information_throughput_bit_s": float(throughput),
            "uncoded_bpsk_theory_ber": float(theoretical_bpsk_ber(eb_n0_db)),
        })
    return rows

def _group(rows, key_fn):
    out = {}
    for r in rows:
        out.setdefault(key_fn(r), []).append(r)
    return out


def plot_all(all_rows):
    eb = EB_N0_DB_LIST
    th = theoretical_bpsk_ber(eb)

    def key(r):
        if r["alpha"] is None:
            return r["decoder"]
        return f'{r["decoder"]}(α={r["alpha"]})'

    grouped = _group(all_rows, key)

    nms_colors = {
        0.6: "#08306b", 0.75: "#2171b5",
        0.8: "#4292c6", 0.9: "#6baed6",
    }

    def style(name):
        if name == "bp_pyldpc":
            return ("k--", "BP (pyldpc baseline)", 2.0)
        if name == "bp_log":
            return ("r-", "BP (own Log-BP)", 2.0)
        if name == "min_sum":
            return ("g-", "Min-Sum", 2.0)
        alpha = float(name.split("α=")[1].rstrip(")"))
        return (nms_colors.get(alpha, "b"), f"NMS α={alpha}", 1.6)

    # ----- BER -----
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.semilogy(eb, th, "k:", lw=1.2, label="Uncoded BPSK (theory)")
    for name, rows in grouped.items():
        c, lab, lw = style(name)
        x = np.array([r["eb_n0_db"] for r in rows])
        y = np.array([r["ber"] for r in rows])
        ax.semilogy(x, np.where(y > 0, y, np.nan), c, lw=lw,
                    marker="o" if name == "bp_pyldpc" else None, ms=4,
                    label=lab)
    ax.axhline(1e-3, color="gray", ls=":", lw=1, alpha=0.7)
    ax.set_xlabel(r"$E_b/N_0$ (dB)")
    ax.set_ylabel("BER (information bits)")
    ax.set_title("Giai đoạn 2 — BER trên AWGN (BP, MS, NMS α-sweep)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=9, ncol=2)
    ax.set_ylim([1e-6, 1])
    fig.tight_layout()
    p = FIGURE_DIR / "stage2_ber_comparison.png"
    fig.savefig(p, dpi=250); plt.close(fig)
    print(f"Figure: {p.resolve()}")

    # ----- FER (codeword) -----
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for name, rows in grouped.items():
        c, lab, lw = style(name)
        x = np.array([r["eb_n0_db"] for r in rows])
        y = np.array([r["fer_codeword"] for r in rows])
        ax.semilogy(x, np.where(y > 0, y, np.nan), c, lw=lw,
                    marker="o" if name == "bp_pyldpc" else None, ms=4,
                    label=lab)
    ax.set_xlabel(r"$E_b/N_0$ (dB)")
    ax.set_ylabel("FER (codeword)")
    ax.set_title("Giai đoạn 2 — FER codeword trên AWGN")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    p = FIGURE_DIR / "stage2_fer_comparison.png"
    fig.savefig(p, dpi=250); plt.close(fig)
    print(f"Figure: {p.resolve()}")

    # ----- Avg actual iterations -----
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, rows in grouped.items():
        if name == "bp_pyldpc":
            continue  # không có actual_iter
        c, lab, lw = style(name)
        x = np.array([r["eb_n0_db"] for r in rows])
        y = np.array([r["avg_actual_iter"] if r["avg_actual_iter"]
                      else np.nan for r in rows])
        ax.plot(x, y, c, lw=lw, marker="s", ms=4, label=lab)
    ax.set_xlabel(r"$E_b/N_0$ (dB)")
    ax.set_ylabel("Average actual iterations")
    ax.set_title("Giai đoạn 2 — Avg actual iterations (syndrome-based stopping)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    p = FIGURE_DIR / "stage2_avg_iter.png"
    fig.savefig(p, dpi=250); plt.close(fig)
    print(f"Figure: {p.resolve()}")

    #  Runtime 
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, rows in grouped.items():
        if name == "bp_pyldpc":
            continue  # pyldpc Python thuần, không fair
        c, lab, lw = style(name)
        x = np.array([r["eb_n0_db"] for r in rows])
        y = np.array([r["runtime_ms_per_frame"] for r in rows])
        ax.plot(x, y, c, lw=lw, marker="^", ms=4, label=lab)
    ax.set_xlabel(r"$E_b/N_0$ (dB)")
    ax.set_ylabel("Runtime (ms/frame)")
    ax.set_title("Giai đoạn 2 — Runtime (own decoders, đã cache edge_data)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    p = FIGURE_DIR / "stage2_runtime.png"
    fig.savefig(p, dpi=250); plt.close(fig)
    print(f"Figure: {p.resolve()}")

def main():
    print("GIAI ĐOẠN 2 v2 — MS / NMS / BP (own) trên AWGN")
    H, G, n, k, rate = create_ldpc_code()
    print(f"LDPC OK: n={n}, k={k}, R={rate:.4f}, MAX_ITER={MAX_ITER}")

    edge_data = prepare_edge_data(H)
    print(f"edge_data: {edge_data['n_edges']} edges, "
          f"m={edge_data['m']}, n={edge_data['n']}")

    print(f"NMS alphas: {NMS_ALPHA_LIST}")
    print(f"Targets: bit_errors={TARGET_BIT_ERRORS}, "
          f"frame_errors(cw)={TARGET_FRAME_ERRORS}, max_frames={MAX_FRAMES}")

    # Warmup JIT
    print("\nWarmup JIT...")
    dummy_llr = np.zeros(n, dtype=float)
    decode_bp_log(H, dummy_llr, MAX_ITER, edge_data=edge_data)
    decode_min_sum(H, dummy_llr, MAX_ITER, alpha=1.0, edge_data=edge_data)
    decode_min_sum(H, dummy_llr, MAX_ITER, alpha=0.8, edge_data=edge_data)
    decode_bp_pyldpc(H, np.ones(n), sigma2=1.0, max_iter=MAX_ITER)
    print("Warmup xong.\n")

    configs = [("bp_pyldpc", None), ("bp_log", None), ("min_sum", None)]
    configs += [("nms", a) for a in NMS_ALPHA_LIST]

    t_start = time.perf_counter()
    all_rows = []
    for decoder_name, alpha in configs:
        rows = simulate_one_config(H, G, rate, decoder_name, alpha, edge_data)
        all_rows.extend(rows)

    t_total = time.perf_counter() - t_start
    print(f"\nTổng thời gian mô phỏng: {t_total:.1f}s")

    save_csv(all_rows, "stage2_decoders_awgn.csv")
    plot_all(all_rows)

    # Cross-check own Log-BP vs pyldpc
    print("CROSS-CHECK: own Log-BP vs pyldpc (BER info)")
    by_key = _group(all_rows, lambda r: (
        r["decoder"] if r["alpha"] is None else f'{r["decoder"]}(α={r["alpha"]})'))
    if "bp_pyldpc" in by_key and "bp_log" in by_key:
        print(f"{'Eb/N0':>6} | {'pyldpc':>12} | {'own BP':>12} | {'rel diff':>9}")
        print("-" * 50)
        for i, eb in enumerate(EB_N0_DB_LIST):
            bp_py = by_key["bp_pyldpc"][i]["ber"]
            bp_own = by_key["bp_log"][i]["ber"]
            if bp_py > 0:
                diff = abs(bp_own - bp_py) / bp_py * 100
                flag = "OK" if diff < 20 else "CHECK"
                print(f"{eb:6.1f} | {bp_py:12.3e} | {bp_own:12.3e} | "
                      f"{diff:8.2f}% {flag}")
            else:
                print(f"{eb:6.1f} | {bp_py:12.3e} | {bp_own:12.3e} | N/A")

    print("HOÀN THÀNH GIAI ĐOẠN 2 v2")
    print("\nGiả thuyết để đối chiếu:")
    print("- Own BP ≈ pyldpc (rel diff < 20% ở vùng đủ mẫu)")
    print("- MS kém own BP ~0.1-0.5 dB tại BER=1e-3 (tùy d_c)")
    print("- NMS α~0.75-0.8 gần own BP nhất")
    print("- Avg iter: cao ở SNR thấp → giảm về ~1 ở SNR cao")
    print("- pyldpc KHÔNG trả actual_iter → avg_actual_iter=None")


if __name__ == "__main__":
    main()