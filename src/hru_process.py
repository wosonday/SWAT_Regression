import pandas as pd
from MAP import MappingFuture

hru = pd.read_csv('data/raster_processing/final/HRU_soil.csv')

train_df = pd.read_csv('data/HRU_update.csv')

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

df = preprocess(train_df, soil = 'soil_code_x', slope = 'slope_code_x')

df.to_csv('data/raster_processing/final/HRU_swat_optimize.csv', index = False)