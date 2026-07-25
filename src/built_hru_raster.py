
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window
import csv
from collections import defaultdict
import os

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
SLOPE_PATH    = "data/DEM/VN_slope_gdal.tif"
SOIL_PATH     = "data/DEM/VN_SOIL.tif"
LANDUSE_PATH  = "data/DEM/VN_LUC2000.tif"
OUTPUT_HRU   = "data/output/VN_HRU.tif"
OUTPUT_CSV   = "data/usersoil.csv"

NODATA_OUT = 0
STRIP_HEIGHT = 512

SLOPE_BREAKS = [0,   10,         20,    np.inf]
SLOPE_IDS    = [     1,       2,           3]
SLOPE_NAMES  = {1: "1", 2: "2", 3: "3"}



# ══════════════════════════════════════════════════════════════════════════════
# UTILITY — Read one strip from a raster, reprojecting to reference grid strip
# ══════════════════════════════════════════════════════════════════════════════
def read_strip_aligned(src_path: str,
                       ref_profile: dict,
                       row_start: int,
                       strip_rows: int) -> np.ndarray:
    """
    Read a horizontal strip [row_start : row_start+strip_rows] from src_path,
    reprojecting on-the-fly to match the reference grid strip geometry.

    Uses nearest-neighbour resampling — mandatory for categorical rasters.
    """
    ref_transform = ref_profile["transform"]
    ref_crs       = ref_profile["crs"]
    ref_cols      = ref_profile["width"]

    # Build the affine transform for this strip's origin
    strip_transform = ref_transform * rasterio.transform.Affine.translation(
        0, row_start
    )

    dst = np.zeros((strip_rows, ref_cols), dtype=np.float32)

    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=strip_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest,
            dst_nodata=0
        )
    return dst


# ══════════════════════════════════════════════════════════════════════════════
# UTILITY — Classify slope strip
# ══════════════════════════════════════════════════════════════════════════════
def classify_slope_strip(slope: np.ndarray, nodata: float) -> np.ndarray:
    cls = np.zeros(slope.shape, dtype=np.int16)
    for i, sid in enumerate(SLOPE_IDS):
        lo, hi = SLOPE_BREAKS[i], SLOPE_BREAKS[i + 1]
        cls[(slope >= lo) & (slope < hi)] = sid
    cls[slope == nodata] = 0
    return cls


# ══════════════════════════════════════════════════════════════════════════════
# PASS 1 — Scan all strips to collect global unique (soil, lu, slope) combos
#          and accumulate per-combo slope sum + pixel count
# ══════════════════════════════════════════════════════════════════════════════
def pass1_collect_combos(ref_profile: dict,
                         slope_nodata: float) -> dict:
    """
    Returns combo_stats: { packed_key → [slope_sum, pixel_count] }
    Uses int32 packed key: soil*100_000 + landuse*10 + slope_class
    Safe for codes < 10,000 without int64 allocation.
    """
    total_rows = ref_profile["height"]
    combo_stats = defaultdict(lambda: [0.0, 0])  # key → [slope_sum, count]
    row_start = 0
    strip_idx = 0

    while row_start < total_rows:
        row_end   = min(row_start + STRIP_HEIGHT, total_rows)
        actual_h  = row_end - row_start

        # Read slope strip directly from file
        window = Window(0, row_start, ref_profile["width"], actual_h)
        with rasterio.open(SLOPE_PATH) as src:
            slope_strip = src.read(1, window=window).astype(np.float32)

        soil_strip    = read_strip_aligned(SOIL_PATH,    ref_profile,
                                           row_start, actual_h).astype(np.int32)
        landuse_strip = read_strip_aligned(LANDUSE_PATH, ref_profile,
                                           row_start, actual_h).astype(np.int32)
        slope_cls     = classify_slope_strip(slope_strip, slope_nodata)

        # Valid mask — int32 arithmetic, no int64 needed here
        valid = (soil_strip > 0) & (landuse_strip > 0) & (slope_cls > 0)

        if np.any(valid):
            # Pack key as int32: safe because soil<10000, lu<10000, cls<10
            key = (soil_strip[valid].astype(np.int32) * 100_000
                   + landuse_strip[valid].astype(np.int32) * 10
                   + slope_cls[valid].astype(np.int32))

            slopes_valid = slope_strip[valid]

            # Accumulate stats per unique key in this strip
            unique_keys, inverse = np.unique(key, return_inverse=True)
            for idx, k in enumerate(unique_keys):
                mask_idx = (inverse == idx)
                combo_stats[int(k)][0] += float(np.sum(slopes_valid[mask_idx]))
                combo_stats[int(k)][1] += int(np.sum(mask_idx))

        strip_idx += 1
        print(f"  [Pass 1] Strip {strip_idx:>4}: "
              f"rows {row_start:>6}–{row_end:>6} / {total_rows} "
              f"({100*row_end/total_rows:.1f}%) | "
              f"combos so far: {len(combo_stats):,}")

        row_start = row_end

    return combo_stats


# ══════════════════════════════════════════════════════════════════════════════
# BUILD HRU ID LOOKUP from combo_stats
# ══════════════════════════════════════════════════════════════════════════════
def build_lookup(combo_stats: dict) -> tuple[dict, list[dict]]:
    """
    Assign sequential HRU IDs (1…N) to each unique combo key.
    Returns:
      key_to_hru_id : { packed_key → hru_id }
      lookup_rows   : list of dicts for CSV export
    """
    key_to_hru_id = {}
    lookup_rows   = []

    for hru_id, (k, (slope_sum, count)) in enumerate(
            sorted(combo_stats.items()), start=1):

        soil_code = int(k // 100_000)
        lu_code   = int((k % 100_000) // 10)
        slp_class = int(k % 10)

        key_to_hru_id[k] = hru_id
        lookup_rows.append({
            "hru_id":         hru_id,
            "soil_code":      soil_code,
            "landuse_code":   lu_code,
            "slope_class":    slp_class,
            "slope_name":     SLOPE_NAMES.get(slp_class, "Unknown"),
            "mean_slope_deg": round(slope_sum / count, 4) if count > 0 else 0.0,
            "pixel_count":    count,
        })

    return key_to_hru_id, lookup_rows


# ══════════════════════════════════════════════════════════════════════════════
# PASS 2 — Re-read strips and write HRU ID raster
# ══════════════════════════════════════════════════════════════════════════════
def pass2_write_hru(ref_profile: dict,
                    slope_nodata: float,
                    key_to_hru_id: dict) -> None:

    total_rows = ref_profile["height"]
    out_profile = ref_profile.copy()
    out_profile.update(
        dtype=rasterio.int32, count=1, nodata=NODATA_OUT,
        compress="lzw", tiled=True,
        blockxsize=512, blockysize=512, bigtiff="YES"
    )

    # Vectorised lookup via numpy — convert dict to sorted arrays
    keys_arr = np.array(sorted(key_to_hru_id.keys()), dtype=np.int32)
    ids_arr  = np.array([key_to_hru_id[k] for k in keys_arr], dtype=np.int32)

    with rasterio.open(OUTPUT_HRU, "w", **out_profile) as dst:
        row_start = 0
        strip_idx = 0

        while row_start < total_rows:
            row_end  = min(row_start + STRIP_HEIGHT, total_rows)
            actual_h = row_end - row_start

            window = Window(0, row_start, ref_profile["width"], actual_h)
            with rasterio.open(SLOPE_PATH) as src:
                slope_strip = src.read(1, window=window).astype(np.float32)

            soil_strip    = read_strip_aligned(SOIL_PATH,    ref_profile,
                                               row_start, actual_h).astype(np.int32)
            landuse_strip = read_strip_aligned(LANDUSE_PATH, ref_profile,
                                               row_start, actual_h).astype(np.int32)
            slope_cls     = classify_slope_strip(slope_strip, slope_nodata)

            valid = (soil_strip > 0) & (landuse_strip > 0) & (slope_cls > 0)

            key_strip = np.where(
                valid,
                soil_strip.astype(np.int32) * 100_000
                + landuse_strip.astype(np.int32) * 10
                + slope_cls.astype(np.int32),
                -1
            )

            # Map keys → HRU IDs using searchsorted (O(log N), no int64)
            hru_strip = np.zeros(key_strip.shape, dtype=np.int32)
            flat_key  = key_strip[valid]
            idx       = np.searchsorted(keys_arr, flat_key)
            hru_strip[valid] = ids_arr[idx]

            dst.write(hru_strip.astype(np.int32), 1, window=window)

            strip_idx += 1
            print(f"  [Pass 2] Strip {strip_idx:>4}: "
                  f"rows {row_start:>6}–{row_end:>6} / {total_rows} "
                  f"({100*row_end/total_rows:.1f}%)")

            row_start = row_end


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def build_hru_raster():
    os.makedirs(os.path.dirname(OUTPUT_HRU),  exist_ok=True)
    os.makedirs(os.path.dirname(OUTPUT_CSV),  exist_ok=True)
    print("[INIT] Reading reference grid from slope raster...")
    with rasterio.open(SLOPE_PATH) as src:
        ref_profile  = src.profile.copy()
        slope_nodata = src.nodata or 0.0

    print(f"  Grid : {ref_profile['height']} × {ref_profile['width']}")
    print(f"  CRS  : {ref_profile['crs']}")
    print(f"  Res  : {abs(ref_profile['transform'].a):.2f} m\n")

    # ── Pass 1: collect all unique combos and their slope statistics ──────────
    print("[PASS 1] Scanning strips to collect HRU combinations...")
    combo_stats = pass1_collect_combos(ref_profile, slope_nodata)
    print(f"\n  → {len(combo_stats):,} unique (soil × landuse × slope) combinations found\n")

    # ── Build lookup table ────────────────────────────────────────────────────
    print("[LOOKUP] Assigning HRU IDs...")
    key_to_hru_id, lookup_rows = build_lookup(combo_stats)

    fields = ["hru_id", "soil_code", "landuse_code",
              "slope_class", "slope_name", "mean_slope_deg", "pixel_count"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(lookup_rows)
    print(f"  Lookup table → {OUTPUT_CSV}\n")

    # ── Pass 2: write HRU raster strip by strip ───────────────────────────────
    print("[PASS 2] Writing HRU raster strip by strip...")
    pass2_write_hru(ref_profile, slope_nodata, key_to_hru_id)

    print(f"\n[DONE] HRU raster   → {OUTPUT_HRU}")
    print(f"[DONE] Total HRUs   : {len(lookup_rows):,}")


if __name__ == "__main__":
    build_hru_raster()