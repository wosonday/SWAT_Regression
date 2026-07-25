import numpy as np
import rasterio
from osgeo import gdal

INPUT = 'data/raster_processing/final/HRU_PARAMS_BAND.tif'

with rasterio.open(INPUT) as src:
    t = src.transform
    # xw, rotation, yw, rotation, xe, yn
    tfw_content = f"{t.a}\n{t.d}\n{t.b}\n{t.e}\n{t.c}\n{t.f}\n"
    print(tfw_content)
    with open("data/raster_processing/final/HRU_encoded.tfw", "w") as f:
        f.write(tfw_content)

ds = gdal.Open(INPUT)
for i in range(1, ds.RasterCount + 1):
    band = ds.GetRasterBand(i)
    band.ComputeStatistics(True)   # False = tính toàn bộ, không approximate
ds.FlushCache()

ds.BuildOverviews("NEAREST", [2, 4, 8, 16, 32])
ds = None

