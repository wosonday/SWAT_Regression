"""
make_loo_predict.py
===================
Sinh file dự báo tham số per-HRU theo LEAVE-ONE-OUT lưu vực (bước "predict" thượng nguồn).

Với mỗi lưu vực b:
    - Tập huấn luyện = HRU của TẤT CẢ lưu vực KHÁC b.
    - Huấn luyện hồi quy: FEATURES (thuộc tính HRU) -> TARGETS (tham số hiệu chỉnh).
    - Dự báo cho HRU của b (lưu vực bị bỏ ra) -> giá trị per-HRU.
Gộp mọi lưu vực -> 1 file  stream_HRU_pred_loo.csv  (cột 'basin','hru_code' + tham số dự báo).

File này KHÔNG rò rỉ dữ liệu của lưu vực đang xét, nên áp vào run_loo mới là LOO thật.

SETUP (cột train/test, feature-engineering, model, phân tầng, chặn biên) đồng bộ với `main.py`:
    - filt_basin        : làm sạch hru_code (bỏ HRU tổng, ép kiểu int).
    - đổi hậu tố `_x`   : cột đặc trưng bỏ hậu tố '_x' về tên gốc.
    - target lấy động   : mọi cột kết thúc '_y' (bỏ cột toàn NaN).
    - build_features    : one-hot cho biến phân loại + số thực cho biến liên tục.
    - LinearRegression  : hồi quy đa đầu ra.
    - split_tiers       : target R²(LOO) < ngưỡng -> điền bằng trung bình tập train.
    - BOUNDS            : chặn biên vật lý cho các tham số.

Điểm KHÁC main.py: thay GroupKFold(5) bằng LEAVE-ONE-BASIN-OUT (mỗi lưu vực 1 fold).

Yêu cầu: pip install scikit-learn pandas numpy
Chạy:    python make_loo_predict.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

# Cho phép import evaluate_regression từ thư mục gốc repo (…/SWAT_Regression).
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_regression import compute_metrics, split_tiers


# ============================ CẤU HÌNH — SỬA Ở ĐÂY ============================
DATA_CSV = ROOT / "data" / "raster_processing" / "final" / "HRU_swat_optimize.csv"
OUT_CSV  = ROOT / "stream_HRU_pred_loo.csv"     # file dự báo LOO xuất ra

GROUP_COL = "basin"                             # cột phân nhóm lưu vực (mỗi lưu vực = 1 fold)
ID_COL    = "hru_code"                           # cột định danh HRU

# Đặc trưng đầu vào — PHẢI biết được cho lưu vực chưa hiệu chỉnh (không rò rỉ). Giống main.py.
CAT_FEATURES = ['Luse_code', 'soil_code', 'slope_code',
                'Soil Hydrologic Group_code', 'Texture_code']
NUM_FEATURES = ['Maximum rooting depth(mm)']

TIER_THRESH = 0.5                                # target có R²(LOO) < ngưỡng -> điền trung bình train

# Chặn biên vật lý cho tham số (giống main.py).
BOUNDS = {
    'CN2': (35, 98), 'ESCO': (0, 1), 'GW_REVAP': (0.02, 0.20),
    'ALPHA_BF': (0, 1), 'GW_DELAY': (0, 500), 'RCHRG_DP': (0, 1),
}

KEEP_TRUTH = True                                # True = giữ thêm cột {T}_y để so sánh dự báo vs sự thật
ROUND_DEC  = 3
# =============================================================================


def filt_basin(df):
    """Làm sạch hru_code: ép số, bỏ NaN, bỏ HRU 'tổng' (chia hết 10000), bỏ cột toàn NaN."""
    df['hru_code'] = pd.to_numeric(df['hru_code'], errors='coerce')
    df = df.dropna(subset=['hru_code'])
    df['hru_code'] = df['hru_code'].astype(int)
    df = df[df['hru_code'] % 10000 != 0]
    return df.dropna(axis=1, how='all')


def build_features(df, cat_cols, num_cols, fit_cols=None):
    """One-hot biến phân loại + biến số thực. fit_cols để căn schema khi predict."""
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype('Int64').astype('category')
    X = pd.concat([pd.get_dummies(df[cat_cols], drop_first=True),
                   df[num_cols].astype(float)], axis=1)
    if fit_cols is not None:
        unseen = [c for c in X.columns if c not in fit_cols]
        if unseen:
            print("[WARN] drop the unseen:", unseen)
        X = X.reindex(columns=fit_cols, fill_value=0)
    return X.astype(float)


def main():
    # ------------------------- Nạp & làm sạch (giống main.py) -------------------------
    df = filt_basin(pd.read_csv(DATA_CSV))
    df.columns = [c[:-2] if c.endswith('_x') else c for c in df.columns]

    if GROUP_COL not in df.columns:
        raise KeyError(f"Thiếu cột nhóm lưu vực '{GROUP_COL}' trong {DATA_CSV}")

    # Target lấy động: mọi cột '_y', bỏ cột toàn NaN.
    y_cols = [c for c in df.columns if c.endswith('_y')]
    y = df[y_cols].copy()
    y.columns = [c[:-2] for c in y_cols]
    y = y.drop(columns=y.columns[y.isna().all()])

    # Chỉ giữ HRU có đủ target (giống main.py).
    keep = y.notna().all(axis=1)
    df = df[keep].reset_index(drop=True)
    y  = y[keep].reset_index(drop=True)

    X = build_features(df, CAT_FEATURES, NUM_FEATURES)
    groups = df[GROUP_COL].values
    n_basin = df[GROUP_COL].nunique()
    print(f"y: {y.shape} | X: {X.shape} | Số lưu vực (fold LOO): {n_basin} | Số HRU: {len(df)}")

    # ------------------------- LEAVE-ONE-BASIN-OUT (OOF) -------------------------
    model = LinearRegression()
    yoof = pd.DataFrame(
        cross_val_predict(model, X, y, groups=groups, cv=LeaveOneGroupOut()),
        columns=y.columns, index=y.index,
    )   # yoof[b] = dự báo cho HRU lưu vực b khi train trên mọi lưu vực khác -> chính là LOO.

    metrics = compute_metrics(y, yoof)
    print(metrics.to_string(index=False))

    high, low = split_tiers(metrics, thresh=TIER_THRESH)
    print("high (dự báo được):", high)
    print("low  (điền trung bình train):", low)

    # ------------------------- Điền trung bình train cho tier thấp -------------------------
    # Với target R²(LOO) thấp: mỗi lưu vực b thay dự báo bằng trung bình y của CÁC lưu vực KHÁC b.
    out = yoof.copy()
    for t in low:
        for b in df[GROUP_COL].unique():
            mask = df[GROUP_COL].values == b
            out.loc[mask, t] = y.loc[df[GROUP_COL].values != b, t].mean()

    # ------------------------- Chặn biên vật lý -------------------------
    for c, (lo, hi) in BOUNDS.items():
        if c in out.columns:
            out[c] = out[c].clip(lo, hi)

    out = out.round(ROUND_DEC)

    # ------------------------- Xuất file -------------------------
    result = pd.DataFrame({GROUP_COL: df[GROUP_COL].values, ID_COL: df[ID_COL].values})
    result = pd.concat([result, out.reset_index(drop=True)], axis=1)
    if KEEP_TRUTH:
        for t in y.columns:
            result[f"{t}_y"] = y[t].values          # giữ sự thật để so sánh

    result.to_csv(OUT_CSV, index=False)
    print(f"\nĐã ghi {len(result)} dòng -> {Path(OUT_CSV).resolve()}")
    print(f"Cột dự báo (không hậu tố): {list(out.columns)}")
    print("Dùng file này làm PRED_CSV trong run_loo.py (DO_ASSIGN=True).")


if __name__ == "__main__":
    main()
