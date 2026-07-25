"""
run_loo.py
==========
Chạy Leave-One-Out theo lưu vực: DÒ thư mục TxtInOut của từng lưu vực trong _per,
mỗi lưu vực chạy SWAT MỘT LẦN, rồi thu output.rch về thư mục kết quả.

Tuỳ chọn: gán tham số dự báo per-HRU (từ PRED_CSV, lọc theo cột 'basin') trước khi chạy.
KHÔNG align obs, KHÔNG tính metric (làm ở bước sau nếu cần).

Chạy:  python run_loo.py       (Windows: đã bọc __main__)
"""

import shutil
from pathlib import Path
import pandas as pd

from run_pipeline import (
    SWATProject, PARAM_FILE, OUTPUT_VAR, ASSIGN_SOIL,
    assign_single, assign_soil,
)
from name_match import discover_basins


# ============================ CẤU HÌNH — SỬA Ở ĐÂY ============================
PER_DIR   = r"D:\Project\2025_NAFOSTED\SWAT\_per"   # thư mục chứa các dự án SWAT theo lưu vực
SWAT_EXE  = r"D:\RSWAT\_SWAT_RUN\SWAT_637.exe"      # 1 executable dùng chung
OUT_DIR   = Path("results_loo")
MARKER    = "file.cio"            # dấu hiệu nhận diện TxtInOut thật; None = nhận mọi thư mục TxtInOut

DO_ASSIGN = True                 # True = gán tham số dự báo trước khi chạy (cần PRED_CSV)
PRED_CSV  = "stream_HRU_pred.csv" # file dự báo per-HRU (phải có cột 'basin' + 'hru_code')

ONLY_BASINS = None                # None = chạy TẤT CẢ lưu vực tìm được; hoặc list, vd ["ht_Chu","ca_QuyChau"]
REACH_MAP   = {}                  # tuỳ chọn: {basin: reach_id} để trích riêng chuỗi FLOW; để trống thì chỉ copy output.rch
# =============================================================================


def load_pred_all():
    """Đọc PRED_CSV (nếu bật gán tham số). Trả về DataFrame đã strip cột, hoặc None."""
    if not DO_ASSIGN:
        return None
    df = pd.read_csv(PRED_CSV)
    df.columns = df.columns.str.strip()
    return df


def assign_for_basin(project, df_all, basin):
    """Lọc PRED_CSV theo basin rồi gán per-HRU. Trả về số HRU đã gán (0 nếu không có)."""
    if df_all is None or "basin" not in df_all.columns:
        return 0
    df = df_all[df_all["basin"] == basin].copy()
    if df.empty:
        return 0
    df["hru_code"] = df["hru_code"].astype(float).astype(int)
    df = df.set_index("hru_code")
    clamped = assign_single(project, df)
    if ASSIGN_SOIL:
        assign_soil(project, df)
    if clamped:
        print(f"    [clamp] {len(clamped)} giá trị bị cắt về vmin/vmax")
    return len(df)


def collect_output(project, txinout: Path, basin: str):
    """Thu output.rch về OUT_DIR; nếu có REACH_MAP thì trích thêm chuỗi FLOW của reach đó."""
    src = txinout / "watout.dat"
    if src.exists():
        shutil.copyfile(src, OUT_DIR / f"{basin}_watout.rch")

    sim = project.Output.read_watout[basin]()[OUTPUT_VAR].reset_index(drop=True)
    date_range = project.get_date_range(year_start_non_skip=True)
    sim.index = date_range
    sim.to_csv(OUT_DIR / f"{basin}_sim_{OUTPUT_VAR}.csv", header=[OUTPUT_VAR])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    basins = discover_basins(PER_DIR, marker=MARKER)
    if ONLY_BASINS:
        basins = {b: t for b, t in basins.items() if b in ONLY_BASINS}

    if not basins:
        print(f"[!] Không tìm thấy TxtInOut nào trong {PER_DIR} "
              f"(marker={MARKER!r}). Thử đặt MARKER=None.")
        return

    print(f"Tìm thấy {len(basins)} lưu vực có TxtInOut.")
    df_all = load_pred_all()

    summary = []
    for basin, txinout in basins.items():
        try:
            print(f"\n=== {basin} ===\n    TxtInOut: {txinout}")

            project = SWATProject(
                txinout_dir=str(txinout),
                working_dir=f"./_work_loo_{basin}",
                swat_exe=SWAT_EXE,
                param_file=PARAM_FILE,
            )

            n = assign_for_basin(project, df_all, basin) if DO_ASSIGN else 0
            if DO_ASSIGN:
                print(f"    gán tham số: {n} HRU" if n else "    (không có trong PRED_CSV — chạy nguyên trạng)")

            project.run()                         # mỗi lưu vực chạy 1 lần
            collect_output(project, txinout, basin)

            summary.append((basin, "OK"))

        except Exception as e:
            print(f"[X] {basin}: LỖI — {type(e).__name__}: {e}")
            summary.append((basin, f"FAIL: {type(e).__name__}"))

    print("\n===== TÓM TẮT LEAVE-ONE-OUT =====")
    for basin, status in summary:
        print(f"   {basin:<14} {status}")
    print(f"Kết quả tại: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
