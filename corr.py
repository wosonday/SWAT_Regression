import pandas as pd
import numpy as np
from MAP import MappingFuture

def filter_by_correlation(
        x: pd.DataFrame,
        y: pd.DataFrame,
        threshold_with_y: float = 0.1,  # |r(Xi, Y)| tối thiểu
        threshold_between_x: float = 0.85,  # |r(Xi, Xj)| tối đa
        verbose: bool = True
        ) -> tuple[pd.DataFrame, list]:
    """
    Lọc feature dựa trên tương quan Pearson.
    - Bước 1: Loại feature không tương quan với bất kỳ target nào
    - Bước 2: Loại feature đa cộng tuyến (giữ cái tương quan với Y cao hơn)
    """

    # --- Bước 1: Tương quan với Y ---
    # Chỉ dùng cột numeric để tính corr
    x_numeric = x.select_dtypes(include=[np.number])

    # Tính |r| trung bình với tất cả target
    corr_xy = x_numeric.apply(
        lambda col: y.corrwith(col).abs().mean()
        )

    weak_features = corr_xy[corr_xy < threshold_with_y].index.tolist()

    if verbose:
        print(f"[Step 1] Loại {len(weak_features)} feature yếu với Y: {weak_features}")

    x_filtered = x_numeric.drop(columns=weak_features)
    corr_xy = corr_xy.drop(index=weak_features)

    # --- Bước 2: Đa cộng tuyến giữa các Xi ---
    corr_xx = x_filtered.corr().abs()
    upper_tri = corr_xx.where(
        np.triu(np.ones(corr_xx.shape), k=1).astype(bool)
        )

    to_drop = set()
    for col in upper_tri.columns:
        high_corr_partners = upper_tri.index[upper_tri[col] > threshold_between_x].tolist()
        for partner in high_corr_partners:
            # Giữ biến tương quan Y cao hơn
            drop_candidate = col if corr_xy[col] < corr_xy[partner] else partner
            to_drop.add(drop_candidate)

    if verbose:
        print(f"[Step 2] Loại {len(to_drop)} feature đa cộng tuyến: {to_drop}")

    final_features = [c for c in x_filtered.columns if c not in to_drop]

    # Giữ lại cả cột categorical gốc (không numeric) — get_dummies sẽ xử lý sau
    cat_cols = x.select_dtypes(exclude=[np.number]).columns.tolist()
    final_cols = cat_cols + final_features

    if verbose:
        print(f"[Result] Giữ lại {len(final_cols)} features: {final_cols}")

    return x[final_cols], final_cols

import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation(x: pd.DataFrame, y: pd.DataFrame, figsize=(20, 16), threshold: float = 0.2):
    x_num = x.apply(lambda col: pd.to_numeric(col, errors='coerce'))
    y_num = y.apply(lambda col: pd.to_numeric(col, errors='coerce'))

    df_all = pd.concat([x_num, y_num], axis=1)
    corr_all = df_all.corr()
    n_feat = x_num.shape[1]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr_all,
        cmap='coolwarm', center=0,
        annot=True, fmt='.2f', annot_kws={'size': 7},
        linewidths=0.4, ax=ax,
        vmin=-1, vmax=1
        )

    # Đánh dấu ô |r| > threshold
    n_feat = x_num.shape[1]
    for i in range(corr_all.shape[0]):
        for j in range(corr_all.shape[1]):
            if i != j and abs(corr_all.iloc[i, j]) >= threshold:
                ax.add_patch(plt.Rectangle(
                    (j, i), 1, 1,
                    fill=False, edgecolor='black', lw=1.5
                    ))

    # Vẽ đường phân cách X | Y
    ax.axhline(y=n_feat, color='blue', linewidth=2.5, linestyle='--')
    ax.axvline(x=n_feat, color='blue', linewidth=2.5, linestyle='--')

    ax.set_title(f'Full Correlation Matrix — Features & SWAT Parameters  (|r|≥{threshold} outlined)',
                 fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig('corr_full.png', dpi=150)
    plt.show()

soil_map = {
    1:1,2:1,3:1,4:1,5:1,6:1,
    7:2,8:2,9:2,
    10:3,
    11:4,12:4,
    13:5,14:5,
    15:6,
    16:7,
    17:8,
    18:9,
    19:10,
    20:11,
    21:12,
    22:13,23:13,24:13,
    25:14,
    26:15
}

slope_map = {
    1:1,2:1,
    3:2,
    4:3,5:3,6:3,7:3,
    8:2,9:2
}


def preprocess(df, soil = 'soil_code_x', slope = 'slope_code_x'):
    df = df.copy()
    df[soil]  = df[soil].map(soil_map)
    df[slope] = df[slope].map(slope_map)

    for c in df.columns:
        df[c] = df[c].astype("category")
    return df


def filt_basin(df):
    df['hru_code'] = pd.to_numeric(df['hru_code'], errors='coerce')
    df = df.dropna(subset=['hru_code'])
    df['hru_code'] = df['hru_code'].astype(int)
    df = df[df['hru_code'] % 10000 != 0]
    df = df.dropna(axis=1, how='all')
    return df



df_train = pd.read_csv('data/HRU_update.csv')
df_train = filt_basin(df_train)

feature_col = df_train.columns[df_train.columns.str.endswith('_x')]
target_col = df_train.columns[df_train.columns.str.endswith('_y')]
feature = feature_col.str.replace('_x', '', regex=False)
target = target_col.str.replace('_y', '', regex=False)

df_processed = preprocess(df_train)
x_train = df_processed[feature_col].copy()
y_train = df_processed[target_col].copy()

# x_train.columns = feature
# y_train.columns = target
plot_correlation(x_train, y_train)
x_train = pd.get_dummies(x_train, columns=feature, drop_first=True)