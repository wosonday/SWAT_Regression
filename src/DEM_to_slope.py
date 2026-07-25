from osgeo import gdal
import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────
CREATION_OPTIONS = [
    "COMPRESS=LZW",
    "TILED=YES",
    "BLOCKXSIZE=512",
    "BLOCKYSIZE=512",
    "BIGTIFF=YES",
]

SLOPE_CLASSES = [
    (1, "Low",    "0 – 10 %",  (0,  10),  (144, 238, 144, 255)),
    (2, "Medium", "10 – 20 %", (10, 20),  (255, 165,   0, 255)),
    (3, "High",   "≥ 20 %",    (20, None),(220,  20,  60, 255)),
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def _open_raster(path: str) -> gdal.Dataset:
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(f"Cannot open raster: {path}")
    return ds


def _build_nodata_mask(arr: np.ndarray, nodata_val: float | None) -> np.ndarray:
    if nodata_val is not None:
        return arr == nodata_val
    return np.isnan(arr)


# ── Core functions ────────────────────────────────────────────────────────────
def dem_to_slope(input_dem_path: str, output_slope_path: str) -> None:
    gdal.UseExceptions()

    options = gdal.DEMProcessingOptions(
        slopeFormat="percent",
        alg="Horn",
        computeEdges=True,
        format="GTiff",
        creationOptions=CREATION_OPTIONS,
    )

    print(f"[INFO] Processing DEM : {input_dem_path}")
    result = gdal.DEMProcessing(
        destName=output_slope_path,
        srcDS=input_dem_path,
        processing="slope",
        options=options,
    )

    if result is None:
        raise RuntimeError("gdal.DEMProcessing failed — check input path/format.")

    result.FlushCache()
    result = None
    print(f"[DONE] Slope saved    → {output_slope_path}")


def classify_slope(input_slope_path: str, output_classified_path: str) -> None:
    gdal.UseExceptions()

    # 1. Read
    ds          = _open_raster(input_slope_path)
    band        = ds.GetRasterBand(1)
    slope_arr   = band.ReadAsArray().astype(np.float32)
    nodata_mask = _build_nodata_mask(slope_arr, band.GetNoDataValue())
    geo, prj    = ds.GetGeoTransform(), ds.GetProjection()
    rows, cols  = slope_arr.shape
    ds          = None

    # 2. Classify
    classified = np.full((rows, cols), 255, dtype=np.uint8)
    for val, (lo, hi) in [(1, (0, 10)), (2, (10, 20)), (3, (20, None))]:
        classified[(slope_arr >= lo) & (slope_arr < hi if hi else True)] = val
    classified[nodata_mask] = 255

    # 3. Write
    out_ds   = gdal.GetDriverByName("GTiff").Create(
        output_classified_path, cols, rows, 1, gdal.GDT_Byte, options=CREATION_OPTIONS
    )
    out_ds.SetGeoTransform(geo)
    out_ds.SetProjection(prj)
    out_band = out_ds.GetRasterBand(1)
    out_band.WriteArray(classified)
    out_band.SetNoDataValue(255)
    out_band.FlushCache()
    out_ds.FlushCache()
    out_ds = None

    print(f"[DONE] Classified → {output_classified_path}")

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SLOPE_PATH      = "../data/DEM/VN_slope_gdal_percent1.tif"
    CLASSIFIED_PATH = "../data/DEM/VN_slope_classified.tif"

    # dem_to_slope("data/DEM/VN_DEM.tif", SLOPE_PATH)
    classify_slope(SLOPE_PATH, CLASSIFIED_PATH)