"""
run_pipeline.py
================
Gán tham số per-HRU -> chạy SWAT -> align obs<->sim theo ngày -> tính thống kê -> xuất CSV.

Ba chế độ (bật/tắt ở CONFIG):
    DO_ASSIGN = True   -> gán tham số dự báo vào TxtInOut
    RUN_SWAT  = True   -> chạy SWAT
    (cả hai = False)   -> CHỈ hậu xử lý: đọc output.rch ĐÃ CÓ + obs -> tính chỉ số

Vì SWAT đã chạy và có output, muốn TÍNH LẠI chỉ số từ output có sẵn:
    đặt DO_ASSIGN=False, RUN_SWAT=False  ->  chạy rất nhanh, không đụng TxtInOut.

Chạy (Windows, đã bọc __main__ để tránh lỗi spawn):
    python run_pipeline.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

from spyswat import SWATProject
from spyswat.swat_calib.io.writers import HRUWriter


# ============================ CẤU HÌNH — SỬA Ở ĐÂY ============================
PRED_CSV   = "stream_HRU_pred.csv"
OUT_DIR    = Path("results")
PARAM_FILE = r"D:\SWAT-model\SWAT_Regression\swatParam.txt"   # BẮT BUỘC (file định nghĩa tham số)

MODELS = {
    "ht_Chu":     dict(txinout=r"E:\naf\ht_Chu\Scenarios\Default\TxtInOut",       swat_exe=r"D:\RSWAT\_SWAT_RUN\SWAT_637.exe", obs=r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_HT_0006.csv", reach_id=19),
    "ma_CamThuy": dict(txinout=r"E:\naf\ma_CamThuy\ma_CamThuy\TxtInOut",          swat_exe=r"D:\RSWAT\_SWAT_RUN\SWAT_637.exe", obs=r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_MA_0001.csv", reach_id=20),
    "sk_AnHoa":   dict(txinout=r"E:\naf\sk_AnHoa\Scenarios\Default\TxtInOut",     swat_exe=r"D:\RSWAT\_SWAT_RUN\SWAT_637.exe", obs=r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_SK_0002.csv", reach_id=17),
    "sd_TaLai":   dict(txinout=r"E:\naf\sd_TaLai\sd_TaLai\TxtInOut",              swat_exe=r"D:\RSWAT\_SWAT_RUN\SWAT_637.exe", obs=r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_SD_0006.csv", reach_id=9),
    "ba_CungSon": dict(txinout=r"E:\naf\sBa_rivBasin\Scenarios\Default\TxtInOut", swat_exe=r"D:\RSWAT\_SWAT_RUN\swat_695.exe", obs=r"D:\DATA_STORAGE\_data\_DataReview\dailyStreamflow_end2019\Q_BA_0003.csv", reach_id=8),
}

BASINS      = list(MODELS)         # chạy lần lượt tất cả lưu vực
DO_ASSIGN   = True                 # False = bỏ qua gán tham số (dùng TxtInOut hiện tại)
RUN_SWAT    = True                 # False = không chạy lại SWAT, đọc output.rch có sẵn
ASSIGN_SOIL = False                # True = gán thêm SOL_BD/SOL_AWC/SOL_K theo lớp đất
OUTPUT_VAR  = "FLOW_OUTcms"        # biến output.rch cần trích xuất

EVAL_START  = None                 # lọc ngày tính chỉ số: "YYYY-MM-DD" hoặc None
EVAL_END    = None                 # "YYYY-MM-DD" hoặc None
# =============================================================================


SINGLE = {
    "CN2":       "CN2.mgt",
    "ALPHA_BF":  "ALPHA_BF.gw",  "GW_DELAY": "GW_DELAY.gw", "GWQMN": "GWQMN.gw",
    "RCHRG_DP":  "RCHRG_DP.gw",  "GW_REVAP": "GW_REVAP.gw",
    "LAT_TTIME": "LAT_TTIME.hru","OV_N": "OV_N.hru", "ESCO": "ESCO.hru",
    "SLSUBBSN":  "SLSUBBSN.hru", "HRU_SLP": "HRU_SLP.hru",
}
SOIL = {
    "Bulk Density Moist [g/cc]_1": ("SOL_BD.sol",  0),
    "Bulk Density Moist [g/cc]_2": ("SOL_BD.sol",  1),
    "Ave. AW Incl. Rock Frag_1":   ("SOL_AWC.sol", 0),
    "Ave. AW Incl. Rock Frag_2":   ("SOL_AWC.sol", 1),
    "Ksat. (est.)      [mm/hr]_1": ("SOL_K.sol",   0),
    "Ksat. (est.)      [mm/hr]_2": ("SOL_K.sol",   1),
}


# ---------------------------------------------------------------- gán tham số
def assign_single(project, df):
    sp, tx = project.HRU.swat_param, project.HRU.txinout
    clamped = []
    for ext in (".mgt", ".gw", ".hru"):
        cols = {c: k for c, k in SINGLE.items() if k.endswith(ext)}
        for f in tx.get_hru_file(ext):
            code = int(f.stem)
            if code not in df.index:
                continue
            w = HRUWriter(f)
            for csv_col, key in cols.items():
                if csv_col not in df.columns:
                    continue
                try:
                    par = sp.get(key)
                except KeyError:
                    continue
                val = float(df.at[code, csv_col])
                if val < par.vmin or val > par.vmax:
                    clamped.append((code, key, round(val, 4), par.vmin, par.vmax))
                w.update_param([par], {par.name: val}, method="replace")
            w.save()
    return clamped


def assign_soil(project, df):
    sp, tx = project.HRU.swat_param, project.HRU.txinout
    for f in tx.get_hru_file(".sol"):
        code = int(f.stem)
        if code not in df.index:
            continue
        w = HRUWriter(f)
        for csv_col, (key, layer) in SOIL.items():
            if csv_col not in df.columns:
                continue
            try:
                par = sp.get(key)
            except KeyError:
                continue
            par.layer = layer
            w.update_param([par], {par.name: float(df.at[code, csv_col])}, method="replace")
        w.save()


# ---------------------------------------------------------------- đọc obs
def read_obs(path):
    """Đọc file quan trắc bền vững với định dạng: cột đầu = ngày, cột số đầu tiên = lưu lượng."""
    raw = pd.read_csv(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    dcol = raw.columns[0]
    idx = pd.to_datetime(raw[dcol], errors="coerce", dayfirst=True)   # hỗ trợ dd/mm/yyyy lẫn ISO
    vcol, vals = None, None
    for c in raw.columns[1:]:
        s = pd.to_numeric(raw[c], errors="coerce")
        if s.notna().any():
            vcol, vals = c, s
            break
    if vcol is None:
        raise ValueError(f"Không tìm thấy cột lưu lượng số trong {path}")
    obs = pd.Series(vals.values, index=idx).dropna()
    obs = obs[~obs.index.isna()].sort_index()
    return obs


# ---------------------------------------------------------------- align theo ngày
def align_series(project, obs, sim):
    """
    Gán chỉ mục ngày cho sim (read_rch trả chuỗi KHÔNG có ngày), rồi lấy giao ngày với obs.
    Bền vững: nếu độ dài lệch, trải ngày từ NGÀY BẮT ĐẦU mô phỏng theo đúng số phần tử của sim.
    """
    inferred = pd.infer_freq(obs.index)
    freq = "MS" if (inferred and inferred.upper().startswith(("M", "Q", "A", "Y"))) else "D"
    sim = sim.reset_index(drop=True)
    n = len(sim)

    try:
        date_range = project.get_date_range(freq=freq)
    except Exception as e:
        print(f"    [!] get_date_range lỗi ({e}); trải ngày từ obs.index[0].")
        date_range = pd.date_range(start=obs.index.min(), periods=n, freq=freq)

    if len(date_range) == n:
        sim.index = pd.DatetimeIndex(date_range)
    else:
        start = pd.Timestamp(date_range[0]) if len(date_range) else obs.index.min()
        sim.index = pd.date_range(start=start, periods=n, freq=freq)
        print(f"    [i] len(sim)={n} != len(date_range)={len(date_range)}; "
              f"đã trải ngày từ {pd.Timestamp(sim.index[0]).date()} (freq={freq}).")

    # Khử ngày trùng (nguyên nhân gây lệch độ dài -> broadcast error) rồi ghép inner-join.
    obs = obs[~obs.index.duplicated(keep="first")]
    sim = sim[~sim.index.duplicated(keep="first")]
    joined = pd.concat([obs.rename("obs"), sim.rename("sim")],
                       axis=1, join="inner").dropna().sort_index()
    return joined["obs"].astype(float), joined["sim"].astype(float)


# ---------------------------------------------------------------- tính từng chỉ số
def compute_metrics(obs, sim):
    """NSE, KGE, R2, RMSE, PBIAS, RSR (Moriasi et al., 2007; Gupta et al., 2009)."""
    o = obs.values.astype(float)
    s = sim.values.astype(float)
    n = len(o)
    mo, ms = o.mean(), s.mean()
    sd_o = o.std(ddof=0)

    rmse  = float(np.sqrt(np.mean((o - s) ** 2)))
    nse   = float(1 - np.sum((o - s) ** 2) / np.sum((o - mo) ** 2)) if np.sum((o - mo) ** 2) > 0 else np.nan
    rsr   = float(rmse / sd_o) if sd_o > 0 else np.nan
    pbias = float(100.0 * np.sum(o - s) / np.sum(o)) if np.sum(o) != 0 else np.nan
    r     = float(np.corrcoef(o, s)[0, 1]) if n > 1 and sd_o > 0 and s.std() > 0 else np.nan
    r2    = float(r ** 2) if r == r else np.nan
    if r == r and sd_o > 0 and mo != 0:
        alpha = s.std(ddof=0) / sd_o
        beta  = ms / mo
        kge   = float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))
    else:
        kge = np.nan

    return dict(n=n, nse=round(nse, 4), kge=round(kge, 4), r2=round(r2, 4),
                rmse=round(rmse, 4), pbias=round(pbias, 4), rsr=round(rsr, 4),
                rating=rate_nse(nse))


def rate_nse(nse):
    if not (nse == nse):   # NaN
        return "NA"
    if nse > 0.75:  return "Very Good"
    if nse > 0.65:  return "Good"
    if nse > 0.50:  return "Satisfactory"
    if nse > 0.40:  return "Acceptable"
    return "Unsatisfactory"


# ---------------------------------------------------------------- 1 lưu vực
def process_basin(basin, cfg, df, out_dir):
    project = SWATProject(
        txinout_dir=cfg["txinout"],
        working_dir=cfg.get("working_dir", f"./_work_{basin}"),
        swat_exe=cfg["swat_exe"],
        param_file=PARAM_FILE,
    )

    if DO_ASSIGN and df is not None:
        clamped = assign_single(project, df)
        if ASSIGN_SOIL:
            assign_soil(project, df)
        if clamped:
            print(f"[{basin}] CẢNH BÁO: {len(clamped)} giá trị bị clamp về vmin/vmax:")
            for c in clamped[:10]:
                print("   ", c)
            if len(clamped) > 10:
                print(f"    ... và {len(clamped) - 10} giá trị khác")

    if RUN_SWAT:
        project.run()

    # --- đọc sim từ output.rch (đã có sẵn nếu RUN_SWAT=False) ---
    sim = project.Output.read_rch(
        columns=["RCH", "MON", OUTPUT_VAR], reach_id=cfg["reach_id"]
    )[OUTPUT_VAR]

    obs_path = cfg.get("obs")
    if not (obs_path and Path(obs_path).exists()):
        print(f"[{basin}] Không thấy file quan trắc: {obs_path}")
        return None

    obs = read_obs(obs_path)
    obs_a, sim_a = align_series(project, obs, sim)

    if EVAL_START or EVAL_END:
        obs_a, sim_a = obs_a.loc[EVAL_START:EVAL_END], sim_a.loc[EVAL_START:EVAL_END]

    if len(obs_a) == 0:
        print(f"[{basin}] Không có ngày chung obs∩sim — kiểm tra định dạng ngày của obs / reach_id.")
        return None

    pd.DataFrame({"obs": obs_a, "sim": sim_a}).to_csv(out_dir / f"{basin}_obs_vs_sim.csv")

    m = compute_metrics(obs_a, sim_a)
    row = {"basin": basin,
           "start": str(obs_a.index.min().date()), "end": str(obs_a.index.max().date()),
           **m}
    pd.DataFrame([row]).to_csv(out_dir / f"{basin}_performance.csv", index=False)
    print(f"[{basin}] {row}")
    return row


# ---------------------------------------------------------------- main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_all = None
    if DO_ASSIGN:
        df_all = pd.read_csv(PRED_CSV)
        df_all.columns = df_all.columns.str.strip()

    summary, perf_rows = [], []
    for basin in BASINS:
        if basin not in MODELS:
            print(f"[!] Bỏ qua '{basin}' — chưa cấu hình trong MODELS.")
            continue
        cfg = MODELS[basin]
        try:
            df = None
            if DO_ASSIGN:
                df = df_all[df_all["basin"] == basin].copy()
                if df.empty:
                    print(f"[!] {basin}: không có HRU trong CSV.")
                    summary.append((basin, "NO_DATA"))
                    continue
                df["hru_code"] = df["hru_code"].astype(float).astype(int)
                df = df.set_index("hru_code")
            print(f"\n=== {basin} ===")

            row = process_basin(basin, cfg, df, OUT_DIR)
            if row:
                perf_rows.append(row)
                summary.append((basin, f"OK  NSE={row['nse']}  KGE={row['kge']}"))
            else:
                summary.append((basin, "OK (không tính được chỉ số)"))

        except Exception as e:
            print(f"[X] {basin}: LỖI — {type(e).__name__}: {e}")
            summary.append((basin, f"FAIL: {type(e).__name__}"))

    # bảng tổng hợp mọi lưu vực
    if perf_rows:
        pd.DataFrame(perf_rows).to_csv(OUT_DIR / "all_performance.csv", index=False)

    print("\n===== TÓM TẮT =====")
    for basin, status in summary:
        print(f"   {basin:<12} {status}")
    print(f"Kết quả tại: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
