import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from MAP import MappingFuture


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

def main():
    df_train = pd.read_csv('data/HRU_update.csv')
    df_train = filt_basin(df_train)
    df_train = df_train[df_train['basin'] != 'sd_DaiNga']
    df_pred = pd.read_csv('data/sd_dainga_HRU_test.csv')
    print(df_pred.columns.tolist())
    df_pred['soil_code'] = MappingFuture('soil').encode_series(df_pred['soil_code'])
    df_pred['Luse_code'] = MappingFuture('landuse').encode_series(df_pred['Luse_code'])
    df_pred['Texture_code'] = MappingFuture('soil_texture').encode_series(df_pred['Texture_code'])
    df_pred['Soil Hydrologic Group_code'] = MappingFuture('hydrologic_group').encode_series(df_pred['Soil Hydrologic Group_code'])
    df_pred['slope_code'] = MappingFuture('slope').encode_series(df_pred['slope_code'])
    df_pred = filt_basin(df_pred)


    feature_col = df_train.columns[df_train.columns.str.endswith('_x')]
    target_col = df_train.columns[df_train.columns.str.endswith('_y')]
    feature = feature_col.str.replace('_x', '', regex=False)
    target = target_col.str.replace('_y', '', regex=False)

    df_processed = preprocess(df_train)
    x_train = df_processed[feature_col].copy()
    y_train = df_processed[target_col].copy()

    x_train.columns = feature
    y_train.columns = target

    # 5. one‑hot cho biến phân loại
    x_train = pd.get_dummies(x_train, columns=feature, drop_first=True)
    print(x_train)
    print(x_train.shape)
    # 6. fit Linear Regression
    lr = LinearRegression()
    lr.fit(x_train, y_train)



    X_pred = df_pred[feature].copy()
    X_pred = pd.get_dummies(X_pred, columns=feature, drop_first=True)
    print(1231231231, X_pred)
    # căn cột cho giống X_train
    X_pred = X_pred.reindex(columns=x_train.columns, fill_value=0)
    print('after', X_pred)
    # 8. predict
    y_hat = lr.predict(X_pred)
    print(y_hat)
    df_pred[target] = y_hat
    df_pred.to_csv("sd_daiNga_LR.csv", index=False)


if __name__ == "__main__":
    main()