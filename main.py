import pandas as pd
import numpy as np

from evaluate_regression import (compute_metrics, split_tiers,
                                 plot_overview, plot_pred_vs_actual, plot_residuals,
                                 plot_target_detail, plot_export_distribution, plot_pred_vs_actual_layers)

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error



CAT_FEATURES = ['Luse_code', 'soil_code', 'slope_code',
                'Soil Hydrologic Group_code', 'Texture_code']

NUM_FEATURES = ['Maximum rooting depth(mm)']


LOCC = ['cungson', 'chu', 'camthuy', 'giangson', 'anhoa', 'talai']

def filt_basin(df):
    df['hru_code'] = pd.to_numeric(df['hru_code'], errors='coerce')
    df = df.dropna(subset=['hru_code'])
    df['hru_code'] = df['hru_code'].astype(int)
    df = df[df['hru_code'] % 10000 != 0]
    return df.dropna(axis=1, how='all')


def build_features(df, cat_cols, num_cols, fit_cols=None):
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].astype('Int64').astype('category')
    X = pd.concat([pd.get_dummies(df[cat_cols], drop_first=True),
                   df[num_cols].astype(float)], axis=1)
    if fit_cols is not None:                       # căn schema khi predict
        unseen = [c for c in X.columns if c not in fit_cols]
        if unseen: print("[WARN] drop the unseen:", unseen)
        X = X.reindex(columns=fit_cols, fill_value=0)
    return X.astype(float)


def main():
    df = filt_basin(pd.read_csv('data/raster_processing/final/HRU_swat_optimize.csv'))
    df.columns = [c[:-2] if c.endswith('_x') else c for c in df.columns]

    y_cols = [c for c in df.columns if c.endswith('_y')]
    y = df[y_cols].copy()
    y.columns = [c[:-2] for c in y_cols]
    y = y.drop(columns=y.columns[y.isna().all()])

    keep = y.notna().all(axis=1)
    df, y = df[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    print("y:", y.shape)

    X = build_features(df, CAT_FEATURES, NUM_FEATURES)
    print("X:", X.shape)

    gid = X.astype(str).agg('|'.join, axis=1).factorize()[0]
    print("Len number unique CV:", len(np.unique(gid)))

    model = LinearRegression()
    yoof  = pd.DataFrame(
        cross_val_predict(model, X, y, groups=gid, cv=GroupKFold(5)),
        columns=y.columns, index=y.index
        )

    metrics = compute_metrics(y, yoof)
    print(metrics.to_string(index=False))

    #set threshold
    high, low = split_tiers(metrics, thresh=0.5)
    print("high:", high)
    print("low:", low)




    model.fit(X, y)
    df_pred = pd.read_csv('data/raster_processing/final/HRU_index_lookup.csv')
    Xp = build_features(df_pred, CAT_FEATURES, NUM_FEATURES, fit_cols=X.columns)
    out = pd.DataFrame(model.predict(Xp), columns=y.columns)

    for t in low:
        out[t] = y[t].mean()

    BOUNDS = {
        'CN2': (35, 98), 'ESCO': (0, 1), 'GW_REVAP': (0.02, 0.20),
        'ALPHA_BF': (0, 1), 'GW_DELAY': (0, 500), 'RCHRG_DP': (0, 1),
        }
    for c, (lo, hi) in BOUNDS.items():
        if c in out.columns:
            out[c] = out[c].clip(lo, hi)

    df_pred[list(out.columns)] = np.round(out.values, 3)
    df_pred.to_csv('VN_HRU_index_pred.csv', index=False)
    print("export:", df_pred.shape)

    #plot
    plot_target_detail(y, yoof, high)
    plot_export_distribution(y, out, high)
    plot_overview(metrics)
    plot_pred_vs_actual(y, yoof, high)
    plot_residuals(y, yoof, high)
    plot_pred_vs_actual_layers(y, yoof, high)

if __name__ == "__main__":
    main()
