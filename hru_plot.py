import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, xy as rio_xy
from rasterio.features import rasterize
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT


# ==================== CẤU HÌNH ====================
IDX    = 'data/raster_processing/final/HRU_index_wgs84_clip.tif'
LUT    = 'data/raster_processing/final/HRU_index_lookup.csv'
PRED   = 'VN_HRU_index_pred.csv'
SHP    = r"D:\DATA_STORAGE\_data\1_catchmentFiles\VN_HRU_region\VN.shp"
OUTDIR = 'figs'
SCALE  = 10
ORIGIN = 'upper'        # kết hợp với extent đã hoán đổi bottom<->top để lật toàn bộ 1 lần
CMAP   = 'viridis'
JOIN_ON = 'code'        # 'code' hoặc 'triple'

SENS = ['Ksat. (est.)      [mm/hr]_1', 'Bulk Density Moist [g/cc]_2',
        'Bulk Density Moist [g/cc]_1', 'Ksat. (est.)      [mm/hr]_2',
        'Ave. AW Incl. Rock Frag_1', 'Ave. AW Incl. Rock Frag_2',
        'CN2', 'SLSUBBSN', 'HRU_SLP']

os.makedirs(OUTDIR, exist_ok=True)
plt.rcParams['hatch.linewidth'] = 0.5

gdf = gpd.read_file(SHP)

TITLE_MAP = {
    'Ksat. (est.)      [mm/hr]_1':  'Ksat (SOL_K) – Layer 1',
    'Ksat. (est.)      [mm/hr]_2':  'Ksat (SOL_K) – Layer 2',
    'Bulk Density Moist [g/cc]_1':  'Bulk density (SOL_BD) – Layer 1',
    'Bulk Density Moist [g/cc]_2':  'Bulk density (SOL_BD)  – Layer 2',
    'Ave. AW Incl. Rock Frag_1':    'Available water (SOL_AWC) – Layer 1',
    'Ave. AW Incl. Rock Frag_2':    'Available water (SOL_AWC) – Layer 2',
    'CN2':                          'Curve number (CN2)',
    'SLSUBBSN':                     'Slope length (SLSUBBSN)',
    'HRU_SLP':                      'Average slope (HRU_SLP)',
}

def pretty(param: str) -> str:
    """Trả về title đẹp cho tham số; nếu chưa khai báo, trả về nguyên tên."""
    return TITLE_MAP.get(param, param)


# ==================== ĐỌC DỮ LIỆU ====================

def build_common_grid(gdf, base_res_x, base_res_y, scale=SCALE):
    """Tạo transform + kích thước lưới CHUẨN dựa trên extent của gdf."""
    minx, miny, maxx, maxy = gdf.total_bounds
    res_x, res_y = base_res_x * scale, base_res_y * scale
    width  = int(np.ceil((maxx - minx) / res_x))
    height = int(np.ceil((maxy - miny) / res_y))
    transform = from_origin(minx, maxy, res_x, res_y)
    return transform, width, height


def load_id_raster_matched(gdf, scale=SCALE):
    """Resample raster HRU lên đúng lưới chuẩn (theo extent của gdf)."""
    with rasterio.open(IDX) as src:
        transform, width, height = build_common_grid(
            gdf, src.res[0], src.res[1], scale)
        with WarpedVRT(src, crs=src.crs, transform=transform,
                        width=width, height=height,
                        resampling=Resampling.nearest, nodata=0) as vrt:
            ids = vrt.read(1)
        crs = src.crs

    extent = array_bounds(height, width, transform)  # left, bottom, right, top
    left, bottom, right, top = extent
    return ids, transform, (left, right, bottom, top), crs


def region_inside_mask_matched(gdf, ids, transform):
    """Rasterize gdf lên ĐÚNG lưới chuẩn (cùng transform/shape với ids)."""
    shapes = ((geom, 1) for geom in gdf.geometry if geom is not None)
    inside = rasterize(shapes, out_shape=ids.shape, transform=transform,
                       fill=0, dtype='uint8', all_touched=True)
    return inside.astype(bool)


def merge_find_invalid(ids, inside):
    """Merge hai lớp (ids raster + inside boundary) để tìm vùng invalid."""
    valid = ids > 0                      # pixel có dữ liệu HRU
    invalid = inside & (~valid)          # nằm trong ranh giới nhưng KHÔNG có dữ liệu
    return invalid

def load_regions(crs):
    gdf = gpd.read_file(SHP)
    if gdf.crs is not None and crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    return gdf


# ==================== ÁNH XẠ id -> giá trị ====================
def id_to_value(param, lut, pred):
    if JOIN_ON == 'triple':
        m = lut.merge(pred, how='left',
                      left_on=['soil', 'landuse', 'slope'],
                      right_on=['soil_code', 'Luse_code', 'slope_code'])
    else:
        m = lut.merge(pred[['code', param]], on='code', how='left')
    a = np.full(int(lut['id'].max()) + 1, np.nan, dtype='float32')
    a[m['id'].to_numpy()] = m[param].to_numpy()
    return a


def _img(ids, id2val):
    return np.ma.masked_invalid(id2val[ids])


# ==================== LỚP PHỦ: ranh giới + gạch vùng thiếu ====================
def add_overlay(ax, inside, valid, transform):
    ny, nx = inside.shape
    xs = np.asarray(rio_xy(transform, np.zeros(nx), np.arange(nx))[0])
    ys = np.asarray(rio_xy(transform, np.arange(ny), np.zeros(ny))[1])
    ax.contour(xs, ys, inside.astype(float), levels=[0.5],
               colors='black', linewidths=0.8, zorder=5)
    missing = inside & (~valid)
    if missing.any():
        ax.contourf(xs, ys, missing.astype(float), levels=[0.5, 1.5],
                    colors='none', hatches=['////'], zorder=3)

def add_shp_overlay(ax, gdf, edgecolor='black', lw=1.0, zorder=10):
    """Vẽ ranh giới shapefile lên trên tất cả các lớp raster."""
    gdf.boundary.plot(ax=ax, edgecolor=edgecolor, linewidth=lw, zorder=zorder)

# ==================== HÌNH ====================
def plot_id_map(ids, extent, transform, inside, path=f'{OUTDIR}/map_hru_id.png'):
    n = int(ids.max())
    cmap = ListedColormap(np.random.default_rng(0).random((n + 1, 3)))
    fig, ax = plt.subplots(figsize=(7, 8))

    ax.imshow(np.ma.masked_equal(ids, 0), cmap=cmap, extent=extent,
              origin=ORIGIN, interpolation='none')
    add_overlay(ax, inside, ids > 0, transform)
    add_shp_overlay(ax, gdf, lw=1.0, zorder=10)

    ax.set_title(f'HRU index mosaic (n={n})', fontsize=11, fontweight='bold')
    ax.set_xlabel('Easting'); ax.set_ylabel('Northing')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig); print('  ', path)


def plot_param_map(ids, extent, transform, inside, id2val, param, path):
    img = _img(ids, id2val)
    fig, ax = plt.subplots(figsize=(7, 8))

    im = ax.imshow(img, cmap=CMAP, extent=extent, origin=ORIGIN)
    add_overlay(ax, inside, ~img.mask, transform)
    add_shp_overlay(ax, gdf, lw=1.0, zorder=10)
    fig.colorbar(im, ax=ax, label=param, shrink=.7)
    ax.set_title(pretty(param), fontsize=11, fontweight='bold')
    ax.set_xlabel('Easting'); ax.set_ylabel('Northing')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig); print('  ', path)


def plot_param_grid(ids, extent, transform, inside, params, lut, pred, ncol=3,
                    path=f'{OUTDIR}/map_params_grid.png'):
    """
    Layout: HRU ID map chiếm toàn bộ cột trái (căn giữa theo chiều dọc),
    các tham số xếp thành lưới nrow x ncol ở cột phải.
    """
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    nrow = int(np.ceil(len(params) / ncol))

    # Figure: chiều rộng = 1 cột ID + ncol cột params; chiều cao theo nrow
    fig = plt.figure(figsize=(5 * (ncol + 1), 5 * nrow))

    # Cấp ngoài: 1 hàng x 2 cột. width_ratios cho cột trái rộng hơn 1 chút.
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.1, ncol], wspace=0.15)

    # --- Cột trái: HRU ID map (chiếm toàn bộ chiều cao, tự căn giữa) ---
    ax_id = fig.add_subplot(outer[0, 0])
    n = int(ids.max())
    id_cmap = ListedColormap(np.random.default_rng(0).random((n + 1, 3)))
    ax_id.imshow(np.ma.masked_equal(ids, 0), cmap=id_cmap, extent=extent,
                 origin=ORIGIN, interpolation='none')
    add_overlay(ax_id, inside, ids > 0, transform)
    add_shp_overlay(ax_id, gdf, lw=1.0, zorder=10)
    ax_id.set_title(f'Hydrologic Response Units', fontsize=13, fontweight='bold')
    ax_id.set_axis_off()

    # --- Cột phải: lưới nrow x ncol cho các tham số ---
    inner = GridSpecFromSubplotSpec(nrow, ncol, subplot_spec=outer[0, 1],
                                    wspace=0.25, hspace=0.20)
    for k, p in enumerate(params):
        ax = fig.add_subplot(inner[k // ncol, k % ncol])
        img = _img(ids, id_to_value(p, lut, pred))
        im = ax.imshow(img, cmap=CMAP, extent=extent, origin=ORIGIN)
        add_overlay(ax, inside, ~img.mask, transform)
        add_shp_overlay(ax, gdf, lw=1.0, zorder=10)
        fig.colorbar(im, ax=ax, shrink=.6)
        ax.set_title(pretty(p), fontsize=10, fontweight='bold')
        ax.set_axis_off()

    # Ẩn các ô thừa trong lưới phải (nếu len(params) < nrow*ncol)
    for k in range(len(params), nrow * ncol):
        ax = fig.add_subplot(inner[k // ncol, k % ncol])
        ax.axis('off')

    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig); print('  ', path)


# ==================== MAIN ====================
def main():
    lut, pred = pd.read_csv(LUT), pd.read_csv(PRED)
    gdf = load_regions(crs=None)
    ids, transform, extent, crs = load_id_raster_matched(gdf)
    gdf = load_regions(crs)
    inside = region_inside_mask_matched(gdf, ids, transform)
    invalid = merge_find_invalid(ids, inside)

    plot_id_map(ids, extent, transform, inside)
    for p in SENS:
        plot_param_map(ids, extent, transform, inside, id_to_value(p, lut, pred), p,
                       f"{OUTDIR}/map_{p[:8].strip().replace('.', '')}.png")
    plot_param_grid(ids, extent, transform, inside, SENS, lut, pred)


if __name__ == '__main__':
    main()