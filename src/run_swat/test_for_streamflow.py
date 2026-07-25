import pandas as pd
import numpy as np

from evaluate_regression import (
    compute_metrics, split_tiers,
    plot_overview, plot_pred_vs_actual, plot_residuals,
    plot_target_detail, plot_export_distribution, plot_pred_vs_actual_layers,
)
from sklearn.linear_model import LinearRegression

CAT_FEATURES = ['Luse_code', 'soil_code', 'slope_code',
                'Soil Hydrologic Group_code', 'Texture_code']
NUM_FEATURES = ['Maximum rooting depth(mm)']

LOCC = ['cungson', 'chu', 'quychau','talai', 'banyen']

BOUNDS = {
    'CN2': (35, 98), 'ESCO': (0, 1), 'GW_REVAP': (0.02, 0.20),
    'ALPHA_BF': (0, 1), 'GW_DELAY': (0, 500), 'RCHRG_DP': (0, 1),
}


def load_and_filter(path):
    df = pd.read_csv(path)
    df['basin_clean'] = (
        df['basin'].str.replace(r'^[a-z]{2}_', '', regex=True).str.lower()
    )
    df['hru_code'] = pd.to_numeric(df['hru_code'], errors='coerce')
    df = df.dropna(subset=['hru_code'])
    df['hru_code'] = df['hru_code'].astype(int)
    df = df[df['hru_code'] % 10000 != 0]
    df = df.dropna(axis=1, how='all')
    return df


def extract_target(df):
    df = df.copy()
    x_full = [c for c in df.columns if c.endswith("_x")]
    y_full = [c for c in df.columns if c.endswith("_y")]
    meta_cols = [c for c in df.columns if c not in x_full + y_full]

    X = df[x_full].copy()
    X.columns = [c[:-2] for c in x_full]

    y = df[y_full].copy()
    y.columns = [c[:-2] for c in y_full]
    meta = df[meta_cols].copy()
    return X, y, meta

def build_features(df, cat_cols, num_cols, fit_cols=None):
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype('Int64').astype('category')
    X = pd.concat([pd.get_dummies(df[cat_cols], drop_first=True),
                   df[num_cols].astype(float)], axis=1)
    if fit_cols is not None:                       # can schema khi predict
        unseen = [c for c in X.columns if c not in fit_cols]
        if unseen:
            print("[WARN] drop unseen columns:", unseen)
        X = X.reindex(columns=fit_cols, fill_value=0)
    return X.astype(float)


def main():
    raw = load_and_filter('data/raster_processing/final/HRU_swat_optimize.csv')

    df_train = raw[~raw['basin_clean'].isin(LOCC)].reset_index(drop=True)
    df_test = raw[raw['basin_clean'].isin(LOCC)].reset_index(drop=True)

    df_train, y_train, meta_train = extract_target(df_train)
    df_test, y_test, meta_test = extract_target(df_test)
    print("123123123123123123",df_train)
    print("365416+8549843651986",df_test)

    # chi giu target co du lieu huan luyen
    valid_cols = y_train.columns[~y_train.isna().all()]
    y_train = y_train[valid_cols]
    y_test = y_test[valid_cols]

    keep_train = y_train.notna().all(axis=1)
    df_train, y_train = (df_train[keep_train].reset_index(drop=True),
                          y_train[keep_train].reset_index(drop=True))

    keep_test = y_test.notna().all(axis=1)
    if keep_test.sum() == 0:
        raise ValueError(
            "Khong con dong test nao du nhan o tat ca target — "
            "kiem tra lai du lieu target tai cac basin trong LOCC."
        )
    df_test, y_test, meta_test = (
        df_test[keep_test].reset_index(drop=True),
        y_test[keep_test].reset_index(drop=True),
        meta_test[keep_test].reset_index(drop=True),
        )

    print("y_train:", y_train.shape, "| y_test:", y_test.shape)

    X_train = build_features(df_train, CAT_FEATURES, NUM_FEATURES)
    X_test = build_features(df_test, CAT_FEATURES, NUM_FEATURES, fit_cols=X_train.columns)
    print("X_train:", X_train.shape, "| X_test:", X_test.shape)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_test = pd.DataFrame(
        model.predict(X_test), columns=y_train.columns, index=y_test.index
    )

    metrics = compute_metrics(y_test, y_pred_test)
    print(metrics.to_string(index=False))

    high, low = split_tiers(metrics, thresh=0.5)
    print("high:", high)
    print("low:", low)

    out = y_pred_test.copy()
    for t in low:
        out[t] = y_train[t].mean()          # target du bao kem -> dung trung binh tap train

    for c, (lo, hi) in BOUNDS.items():
        if c in out.columns:
            out[c] = out[c].clip(lo, hi)

    df_export = pd.concat([meta_test, df_test], axis=1)
    df_export[list(out.columns)] = np.round(out.values, 3)
    df_export.to_csv('stream_HRU_pred.csv', index=False)
    print("export:", df_export.shape)

    # plot — dung y_test/y_pred_test (thay cho y/yoof cua CV)
    # plot_target_detail(y_test, y_pred_test, high)
    # plot_export_distribution(y_test, out, high)
    # plot_overview(metrics)
    # plot_pred_vs_actual(y_test, y_pred_test, high)
    # plot_residuals(y_test, y_pred_test, high)
    # plot_pred_vs_actual_layers(y_test, y_pred_test, high)


if __name__ == "__main__":
    main()