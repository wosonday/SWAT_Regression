import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


RASTER_IN   = 'data/raster_processing/final/HRU_encoded.tif'
RASTER_OUT   = 'data/raster_processing/final/HRU_PARAMS_BAND.tif'
CSV_PATH    = 'VN_HRU_pred_round.csv'

TARGET_BANDS = [
    "Bulk Density Moist [g/cc]_1",
    "Bulk Density Moist [g/cc]_2",
    "Ave. AW Incl. Rock Frag_1",
    "Ave. AW Incl. Rock Frag_2",
    "Ksat. (est.)      [mm/hr]_1",
    "Ksat. (est.)      [mm/hr]_2",
    "CN2", "ALPHA_BF", "GW_DELAY", "GWQMN",
    "RCHRG_DP", "GW_REVAP", "LAT_TTIME",
    "OV_N", "ESCO", "SLSUBBSN", "HRU_SLP"
]

TILE_SIZE = 1024

# --- BUILD LOOKUP TABLE ---
df = pd.read_csv(CSV_PATH)
lookup = df.set_index("code")[TARGET_BANDS]

# Tạo lookup array nhanh (vectorized)
def build_lut(series, max_code):
    lut = np.full(max_code + 1, np.nan, dtype=np.float32)
    for code, val in series.items():
        if 0 <= int(code) <= max_code:
            lut[int(code)] = float(val)
    return lut

# --- MỞ RASTER ĐẦU VÀO ĐỂ LẤY THÔNG SỐ ---
with rasterio.open(RASTER_IN) as src:
    profile = src.profile.copy()
    height, width = src.height, src.width
    nodata_in = src.nodata if src.nodata is not None else np.nan

    # Lấy max code để tạo LUT — đọc theo tile
    print("Scanning max code value...")
    global_max = 0
    for row_off in range(0, height, TILE_SIZE):
        for col_off in range(0, width, TILE_SIZE):
            win = Window(col_off, row_off,
                         min(TILE_SIZE, width - col_off),
                         min(TILE_SIZE, height - row_off))
            tile = src.read(1, window=win)
            valid = tile[tile != nodata_in]
            if valid.size > 0:
                global_max = max(global_max, int(valid.max()))
    print(f"  Max code: {global_max}")

# Pre-build tất cả LUT một lần
print("Building lookup tables...")
luts = {}
for band_name in TARGET_BANDS:
    luts[band_name] = build_lut(lookup[band_name], global_max)

# --- GHI RASTER ĐẦU RA (tạo file trống trước) ---
profile.update(
    dtype=rasterio.float32,
    count=len(TARGET_BANDS) + 1,
    nodata=np.nan,
    compress="lzw",
    tiled=True,
    blockxsize=256,
    blockysize=256,
)

print(f"Writing output: {RASTER_OUT}")
with rasterio.open(RASTER_OUT, "w", **profile) as dst:
    total_tiles = ((height + TILE_SIZE - 1) // TILE_SIZE) * \
                  ((width  + TILE_SIZE - 1) // TILE_SIZE)
    tile_idx = 0

    with rasterio.open(RASTER_IN) as src:
        for row_off in range(0, height, TILE_SIZE):
            for col_off in range(0, width, TILE_SIZE):
                win = Window(col_off, row_off,
                             min(TILE_SIZE, width - col_off),
                             min(TILE_SIZE, height - row_off))

                # Đọc tile HRU code
                hru_tile = src.read(1, window=win).astype(np.int64)
                nodata_mask = (hru_tile == nodata_in) | (hru_tile < 0) | \
                              (hru_tile > global_max)

                # Ghi band 1 = code (float32, nodata pixel = nan)
                code_tile = hru_tile.astype(np.float32)
                code_tile[nodata_mask] = np.nan
                dst.write(code_tile, 1, window=win)

                # Reclassify từng band
                for b_idx, band_name in enumerate(TARGET_BANDS, start=2):
                    lut = luts[band_name]
                    out_tile = lut[hru_tile.clip(0, global_max)]
                    out_tile[nodata_mask] = np.nan
                    dst.write(out_tile.astype(np.float32), b_idx, window=win)

                tile_idx += 1
                if tile_idx % 50 == 0 or tile_idx == total_tiles:
                    print(f"  Tile {tile_idx}/{total_tiles} "
                          f"({100*tile_idx/total_tiles:.1f}%)")

print("Done!")


print('\n ============================ Ket qua =====================')
print('=================================================')
with rasterio.open("data/raster_processing/final/HRU_PARAMS_BAND.tif") as src:
    print("Số band:", src.count)   # kỳ vọng: 18
    print("CRS:", src.crs)
    # Band 1: code
    arr = src.read(1)
    valid = arr[~np.isnan(arr)]
    print(f"  Band 1 [code]: min={valid.min():.0f}, max={valid.max():.0f}")
    # Band 2-18: params
    band_names = ["code"] + TARGET_BANDS
    for i in range(2, src.count + 1):
        arr = src.read(i)
        valid = arr[~np.isnan(arr)]
        print(f"  Band {i} [{band_names[i-1]}]: min={valid.min():.2f}, max={valid.max():.2f}")