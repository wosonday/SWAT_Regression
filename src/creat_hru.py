import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from pathlib import Path
import csv


INPUT_RASTER = {
    'landuse'   : 'data/raster_processing/VN_Landuse.tif',
    'slope'     : 'data/raster_processing/VN_slope_classify.tif',
    'soil'      : 'data/raster_processing/VN_Soil.tif'
    }

N_LAYERS = {
    'landuse': 6,
    'soil': 63,
    'slope': 3,
    }

REFERENCE_LAYER = 'slope'

TARGET_CELL_SIZE = None

OUTPUT_NODATA = 0

OUTPUT_DIR = Path('data/raster_processing/final')


def load_all_rasters(input_raster: dict) -> dict:
    loaded = {}
    for name, path in input_raster.items():
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.int32)
            nodata = src.nodata
            if nodata is not None:
                arr[arr == int(nodata)] = OUTPUT_NODATA

            loaded[name] = {
                "array"    : arr,
                "crs"      : src.crs,
                "transform": src.transform,
                "res"      : src.res,
                "nodata"   : OUTPUT_NODATA,
                "dtype"    : src.dtypes,
                "width"    : src.width,
                "height"   : src.height,
                "bounds"   : src.bounds
            }
    return loaded

def inspect_loaded(loaded: dict) -> None:
    print("=" * 60)
    print("THÔNG TIN 3 RASTER ĐẦU VÀO")
    print("=" * 60)
    for name, r in loaded.items():
        nodata = r["nodata"]
        arr    = r["array"]
        valid  = arr[arr != nodata] if nodata is not None else arr.flatten()
        unique = np.unique(valid)
        print(f"\n[{name.upper()}]")
        print(f"  CRS        : {r['crs']}")
        print(f"  Cell size  : {r['res'][0]:.4f} x {r['res'][1]:.4f} m")
        print(f"  Kích thước : {r['width']} x {r['height']} px")
        print(f"  Dtype      : {r['dtype']}")
        print(f"  NoData     : {nodata}")
        print(f"  Unique ({len(unique)}): {unique}")
    print("=" * 60)

def detect_finest_cells(loaded: dict)-> tuple[str, float]:
    sizes = {name: r['res'][0] for name, r in loaded.items()}
    finest_name = min(sizes, key=sizes.get)
    finest_size = sizes[finest_name]

    print(f"\n {finest_name} is finest cell size: ", finest_size)
    return finest_name, finest_size

def build_reference_profile(loaded: dict, ref_name: str, cell_size: float) -> dict:
    ref     = loaded[ref_name]
    b       = ref["bounds"]

    if ref["crs"] is None:
        raise ValueError(f"CRS của '{ref_name}' là None — kiểm tra lại file raster")

    width   = int(round((b.right - b.left) / cell_size))
    height  = int(round((b.top - b.bottom) / cell_size))
    transform = from_bounds(b.left, b.top, b.right, b.bottom, width, height)
    print(f"  Extent từ : {ref_name}")
    print(f"  CRS       : {ref['crs']}")
    print(f"  Cell size : {cell_size} m")
    print(f"  Grid      : {width} x {height} px")

    return {
        "crs": ref["crs"],
        "transform": transform,
        "width": width,
        "height": height,
        }

def align_all(loaded: dict, ref_profile: dict) -> dict:
    aligned = {}
    for name, r in loaded.items():
        dst = np.full((ref_profile["height"], ref_profile["width"]), fill_value=OUTPUT_NODATA, dtype=np.int32)
        nodata_in = r['nodata'] if r['nodata'] is not None else OUTPUT_NODATA

        reproject(
            source        = r["array"].astype(np.int32),
            destination   = dst,
            src_transform = r["transform"],
            src_crs       = r["crs"],
            dst_transform = ref_profile["transform"],
            dst_crs       = ref_profile["crs"],
            resampling    = Resampling.nearest,
            src_nodata    = nodata_in,
            dst_nodata    = OUTPUT_NODATA,
        )
        if nodata_in != OUTPUT_NODATA:
            dst[dst == OUTPUT_NODATA] = nodata_in

        aligned[name] = dst
        print(f"  [{name}] aligned → {dst.shape}")
    return aligned

def weighted_encode_map(align: dict, nodata: int) -> tuple[np.ndarray, dict]:
    soil = align["soil"].astype(np.int32)
    landuse = align["landuse"].astype(np.int32)
    slope = align["slope"].astype(np.int32)

    valid = (soil != nodata) & (landuse != nodata) & (slope != nodata)

    encode = np.where(valid, soil *10000 + landuse * 100 + slope, nodata)

    decode_dict = {}
    for code in np.unique(encode):
        c = int(code)
        decode_dict[c] = {
            "soil":    c // 10000,
            "landuse": (c % 10000) // 100,
            "slope":   c % 100,
        }

    return encode, decode_dict


# ========================
# OUTPUT
# ========================
def write_align_raster(aligned: dict, ref_profile: dict) -> None:
    base_metadata = {
        'drivers': 'GTiff', 'dtype': 'int32', 'count': 1,
        'crs': ref_profile['crs'], 'transform': ref_profile['transform'],
        'width': ref_profile['width'], 'height': ref_profile['height'],
        'nodata': OUTPUT_NODATA, 'compress': 'lzw',
        }
    for name, arr in aligned.items():
        path = OUTPUT_DIR / f"aligned_{name}.tif"
        with rasterio.open(path, 'w', **base_metadata) as dst:
            dst.write(arr[np.newaxis, :, :])
            print(f'    Write aligned_{name}.tif')


def write_encoded_raster(encoded: np.ndarray,
                         ref_profile: dict,
                         out_path: Path) -> None:
    meta = {
        "driver": "GTiff", "dtype": "int32", "count": 1,
        "crs": ref_profile["crs"], "transform": ref_profile["transform"],
        "width": ref_profile["width"], "height": ref_profile["height"],
        "nodata": OUTPUT_NODATA, "compress": "lzw",
        "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(encoded[np.newaxis, :, :])
    print(f"  Ghi {out_path.name}")

def write_lookup_table(decode_lut: dict, out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "slope", "soil", "landuse"])
        for code, vals in sorted(decode_lut.items()):
            writer.writerow([code, vals["slope"], vals["soil"], vals["landuse"]])
    print(f"  Write {out_path.name}")

def reindex_1_to_n(encoded: np.ndarray, decode_dict: dict, nodata: int):
    """Nén mã vị trí thưa -> dãy liên tục 1..n. Trả raster mới, map code->id, và LUT."""
    mask = encoded != nodata
    uniq, inv = np.unique(encoded[mask], return_inverse=True)   # inv: 0..n-1

    reindexed = np.full(encoded.shape, nodata, dtype=np.int32)
    reindexed[mask] = inv + 1                                   # 1..n (0 để dành cho nodata)

    code_to_id, lut = {}, []
    for i, code in enumerate(uniq, start=1):
        code = int(code); d = decode_dict[code]
        code_to_id[code] = i
        lut.append({"id": i, "code": code,
                    "soil": d["soil"], "landuse": d["landuse"], "slope": d["slope"]})
    return reindexed, code_to_id, lut

def write_index_lookup(lut: list, out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "code", "soil", "landuse", "slope"])
        for row in lut:
            writer.writerow([row["id"], row["code"], row["soil"], row["landuse"], row["slope"]])
    print(f"  Write {out_path.name}")

def main():
    loaded = load_all_rasters(INPUT_RASTER)
    inspect_loaded(loaded)
    print("=" * 60)


    name , cell_size = detect_finest_cells(loaded)
    print(f'detect_finest_cells: {name}, cell size: {cell_size}')
    ref_profile = build_reference_profile(loaded, name, cell_size)
    aligned = align_all(loaded, ref_profile)

    print('========== ENCODE')
    encode_map, encode_dict = weighted_encode_map(aligned, OUTPUT_NODATA)

    print('========== Writing aligned raster and encoded raster ')
    write_align_raster(aligned, ref_profile)

    write_encoded_raster(encode_map, ref_profile, OUTPUT_DIR / "HRU_encoded.tif")
    write_lookup_table(encode_dict, OUTPUT_DIR / "HRU_lookup.csv")

    print('========== RE-ENCODE 1..n')
    reindexed, code_to_id, index_lut = reindex_1_to_n(encode_map, encode_dict, OUTPUT_NODATA)
    print(f"  So HRU duy nhat: {len(code_to_id)}")

    write_encoded_raster(reindexed, ref_profile, OUTPUT_DIR / "HRU_index.tif")
    write_index_lookup(index_lut, OUTPUT_DIR / "HRU_index_lookup.csv")

if __name__ == '__main__':
    main()