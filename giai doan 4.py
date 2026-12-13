import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.special import erfcinv

# CẤU HÌNH ĐƯỜNG DẪN TUYỆT ĐỐI
# Trỏ thẳng đến thư mục gốc chứa outputs 
BASE_DIR = Path(r"B:\VSC\Microsoft VS Code\outputs")
DATA_DIR = BASE_DIR / "data"
FIGURE_DIR = BASE_DIR / "figures"
TABLE_DIR = BASE_DIR / "tables"

# Tạo thư mục nếu chưa có
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_BER = 1e-3  # BER mục tiêu để tính Coding Gain
FILE_AWGN = DATA_DIR / "stage2_decoders_awgn.csv"
FILE_RAYLEIGH = DATA_DIR / "stage3_decoders_rayleigh.csv"

if not FILE_AWGN.exists() or not FILE_RAYLEIGH.exists():
    raise FileNotFoundError(
        f"LỖI: Không tìm thấy file CSV!\n"
        f"File AWGN: {FILE_AWGN} (Tồn tại: {FILE_AWGN.exists()})\n"
        f"File Rayleigh: {FILE_RAYLEIGH} (Tồn tại: {FILE_RAYLEIGH.exists()})\n"
        f"-> Hãy chắc chắn bạn đã chạy thành công Giai đoạn 2 và Giai đoạn 3."
    )

# CÁC HÀM TÍNH TOÁN LÝ THUYẾT
def calc_uncoded_awgn_snr(target_ber):
    """Tính Eb/N0 (dB) lý thuyết của BPSK uncoded trên AWGN."""
    return 10 * np.log10(erfcinv(2 * target_ber)**2)

def calc_uncoded_rayleigh_snr(target_ber):
    """Tính Eb/N0 (dB) lý thuyết của BPSK uncoded trên Rayleigh."""
    gamma = ((1 - 2 * target_ber)**2) / (1 - (1 - 2 * target_ber)**2)
    return 10 * np.log10(gamma)

def interpolate_snr_at_target(df, target_ber):
    """Nội suy Eb/N0 (dB) tại BER mục tiêu."""
    valid = df[df['ber'] > 0]
    if len(valid) < 2:
        return np.nan
    x = valid['eb_n0_db'].values
    y = np.log10(valid['ber'].values)
    f = interp1d(y, x, kind='linear', bounds_error=False, fill_value="extrapolate")
    return float(f(np.log10(target_ber)))

# 1. TÍNH CODING GAIN VÀ BẢNG TRADE-OFF
def analyze_coding_gain():
    print(f"Đang xử lý dữ liệu và tính Coding Gain tại BER = {TARGET_BER}...")
    df_awgn = pd.read_csv(FILE_AWGN)
    df_ray = pd.read_csv(FILE_RAYLEIGH)
    
    def get_label(row):
        if row['decoder'] == 'bp_log': return 'BP'
        if row['decoder'] == 'min_sum': return 'Min-Sum'
        if row['decoder'] == 'nms': return f"NMS (alpha={row['alpha']})"
        return row['decoder']

    df_awgn['Label'] = df_awgn.apply(get_label, axis=1)
    df_ray['Label'] = df_ray.apply(get_label, axis=1)

    snr_uncoded_awgn = calc_uncoded_awgn_snr(TARGET_BER)
    snr_uncoded_ray = calc_uncoded_rayleigh_snr(TARGET_BER)

    results = []
    for label in df_awgn['Label'].unique():
        if 'pyldpc' in label: continue
        
        # Kênh AWGN
        d_awgn = df_awgn[df_awgn['Label'] == label].sort_values('eb_n0_db')
        snr_awgn = interpolate_snr_at_target(d_awgn, TARGET_BER)
        gain_awgn = snr_uncoded_awgn - snr_awgn if not np.isnan(snr_awgn) else np.nan
        
        # Lấy thông số tại điểm gần SNR mục tiêu nhất
        idx_awgn = (d_awgn['eb_n0_db'] - snr_awgn).abs().idxmin() if not np.isnan(snr_awgn) else d_awgn.index[-1]
        results.append({
            "Channel": "AWGN", "Decoder": label, 
            "SNR_target_dB": round(snr_awgn, 2) if not np.isnan(snr_awgn) else np.nan, 
            "Coding_Gain_dB": round(gain_awgn, 2) if not np.isnan(gain_awgn) else np.nan,
            "Avg_Iterations": round(d_awgn.loc[idx_awgn, 'avg_actual_iter'], 2), 
            "Runtime_ms_frame": round(d_awgn.loc[idx_awgn, 'runtime_ms_per_frame'], 3), 
            "Throughput_kbps": round(d_awgn.loc[idx_awgn, 'information_throughput_bit_s'] / 1000, 2)
        })

        # Kênh Rayleigh 
        d_ray = df_ray[df_ray['Label'] == label].sort_values('eb_n0_db')
        snr_ray = interpolate_snr_at_target(d_ray, TARGET_BER)
        gain_ray = snr_uncoded_ray - snr_ray if not np.isnan(snr_ray) else np.nan
        
        idx_ray = (d_ray['eb_n0_db'] - snr_ray).abs().idxmin() if not np.isnan(snr_ray) else d_ray.index[-1]
        results.append({
            "Channel": "Rayleigh", "Decoder": label, 
            "SNR_target_dB": round(snr_ray, 2) if not np.isnan(snr_ray) else np.nan, 
            "Coding_Gain_dB": round(gain_ray, 2) if not np.isnan(gain_ray) else np.nan,
            "Avg_Iterations": round(d_ray.loc[idx_ray, 'avg_actual_iter'], 2), 
            "Runtime_ms_frame": round(d_ray.loc[idx_ray, 'runtime_ms_per_frame'], 3), 
            "Throughput_kbps": round(d_ray.loc[idx_ray, 'information_throughput_bit_s'] / 1000, 2)
        })
        
    df_tradeoff = pd.DataFrame(results)
    df_tradeoff.to_csv(TABLE_DIR / "performance_complexity_tradeoff.csv", index=False, encoding="utf-8-sig")
    
    print(f"BẢNG PERFORMANCE-COMPLEXITY TRADE-OFF (Tại BER = {TARGET_BER})")
    print(f"SNR lý thuyết Uncoded AWGN: {snr_uncoded_awgn:.2f} dB")
    print(f"SNR lý thuyết Uncoded Rayleigh: {snr_uncoded_ray:.2f} dB\n")
    print(df_tradeoff.to_string(index=False))
    print(f"Đã lưu bảng Trade-off tại: {TABLE_DIR / 'performance_complexity_tradeoff.csv'}")

# 2. VẼ ĐỒ THỊ BER SO SÁNH (KHOẢNG TIN CẬY 95%)
def plot_comparison():
    df_awgn = pd.read_csv(FILE_AWGN)
    df_ray = pd.read_csv(FILE_RAYLEIGH)

    def get_label(row):
        if row['decoder'] == 'bp_log': return 'BP'
        if row['decoder'] == 'min_sum': return 'Min-Sum'
        if row['decoder'] == 'nms': return f"NMS (alpha={row['alpha']})"
        return row['decoder']
    
    df_awgn['Label'] = df_awgn.apply(get_label, axis=1)
    df_ray['Label'] = df_ray.apply(get_label, axis=1)

    # Tính CI 95%
    for df in [df_awgn, df_ray]:
        df['ci_ber'] = 1.96 * np.sqrt(df['ber'] * (1 - df['ber']) / df['total_info_bits'])
        df['ci_ber'] = df['ci_ber'].replace(0, np.nan)

    fig, axs = plt.subplots(1, 2, figsize=(16, 6))
    colors = {'BP': 'r', 'Min-Sum': 'g', 'NMS (alpha=0.6)': '#08306b', 'NMS (alpha=0.75)': '#2171b5', 
              'NMS (alpha=0.8)': '#4292c6', 'NMS (alpha=0.9)': '#6baed6'}

    for ax, df, title in [(axs[0], df_awgn, "AWGN"), (axs[1], df_ray, "Rayleigh")]:
        for label in df['Label'].unique():
            if 'pyldpc' in label: continue
            d = df[df['Label'] == label].sort_values('eb_n0_db')
            mask = d['ber'] > 0
            ax.errorbar(d[mask]['eb_n0_db'], d[mask]['ber'], yerr=d[mask]['ci_ber'], 
                        label=label, color=colors.get(label, 'k'), fmt='-o', capsize=3, markersize=4)
        
        ax.set_title(f"So sánh BER trên kênh {title} (với 95% CI)")
        ax.set_xlabel(r"\(E_b/N_0\) (dB)")
        ax.set_ylabel("BER")
        ax.set_yscale('log')
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.set_ylim([1e-6, 1])
        ax.axhline(TARGET_BER, color='gray', ls=':', label=f'Target {TARGET_BER}')
        ax.legend()

    plt.tight_layout()
    p = FIGURE_DIR / "stage4_ber_comparison_ci.png"
    plt.savefig(p, dpi=250)
    plt.close()
    print(f"Đã lưu đồ thị BER so sánh tại: {p}")

# 3. VẼ ĐỒ THỊ COMPLEXITY (AVG ITER & RUNTIME)
def plot_complexity():
    df_awgn = pd.read_csv(FILE_AWGN)
    
    def get_label(row):
        if row['decoder'] == 'bp_log': return 'BP'
        if row['decoder'] == 'min_sum': return 'Min-Sum'
        if row['decoder'] == 'nms': return f"NMS (alpha={row['alpha']})"
        return row['decoder']
    
    df_awgn['Label'] = df_awgn.apply(get_label, axis=1)
    
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    colors = {'BP': 'r', 'Min-Sum': 'g', 'NMS (alpha=0.6)': '#08306b', 'NMS (alpha=0.75)': '#2171b5', 
              'NMS (alpha=0.8)': '#4292c6', 'NMS (alpha=0.9)': '#6baed6'}

    # Avg Iterations
    ax = axs[0]
    for label in df_awgn['Label'].unique():
        if 'pyldpc' in label: continue
        d = df_awgn[df_awgn['Label'] == label].sort_values('eb_n0_db')
        ax.plot(d['eb_n0_db'], d['avg_actual_iter'], '-s', label=label, color=colors.get(label, 'k'))
    ax.set_title("Average Actual Iterations (AWGN)")
    ax.set_xlabel(r"\(E_b/N_0\) (dB)")
    ax.set_ylabel("Số vòng lặp trung bình")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    # Runtime
    ax = axs[1]
    for label in df_awgn['Label'].unique():
        if 'pyldpc' in label: continue
        d = df_awgn[df_awgn['Label'] == label].sort_values('eb_n0_db')
        ax.plot(d['eb_n0_db'], d['runtime_ms_per_frame'], '-^', label=label, color=colors.get(label, 'k'))
    ax.set_title("Decoding Runtime (AWGN)")
    ax.set_xlabel(r"\(E_b/N_0\) (dB)")
    ax.set_ylabel("Runtime (ms/frame)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    p = FIGURE_DIR / "stage4_complexity_comparison.png"
    plt.savefig(p, dpi=250)
    plt.close()
    print(f"Đã lưu đồ thị Complexity tại: {p}")

if __name__ == "__main__":
    print("GIAI ĐOẠN 4 — TỔNG HỢP VÀ ĐÁNH GIÁ TRADE-OFF")
    analyze_coding_gain()
    plot_comparison()
    plot_complexity()
    print("\nHOÀN THÀNH GIAI ĐOẠN 4.")