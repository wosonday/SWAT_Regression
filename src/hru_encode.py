import pandas as pd
from MAP import MappingFuture
from . hru_process import preprocess

df = pd.read_csv('data/ba_hru.csv')

column_mapping = {
    "Luse_code_x": "landuse",
    "soil_code_x": "soil",
    "slope_code_x": "slope",
    "Soil Hydrologic Group_code_x": "hydrologic_group",
    "Texture_code_x": "soil_texture",
}

for col, mapping_name in column_mapping.items():
    mapper = MappingFuture(mapping_name)
    missing = mapper.check_missing(df[col])
    if not missing.empty:
        print(f"[{col}] giá trị không khớp mapping '{mapping_name}': {missing.unique()}")
    df[col] = mapper.encode_series(df[col])

# df = preprocess(df, soil = 'soil_code_x', slope = 'slope_code_x')

df.to_csv('data/ba_hru_encode.csv', index=False)