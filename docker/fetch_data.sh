#!/usr/bin/env bash
# Four 0.5 x 0.5 degree elevation/bathymetry crops (500 x 500, 1 MB each) from the public
# NOAA NCEI DEM global mosaic. Stand-ins: the maps of the paper are not in the repository.
set -euo pipefail
out="${1:?usage: fetch_data.sh <output directory>}"
mkdir -p "$out"
url=https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_global_mosaic/ImageServer/exportImage
opts="bboxSR=4326&imageSR=4326&size=500,500&format=tiff&pixelType=F32&interpolation=RSP_BilinearInterpolation&f=image"
get() { curl -fsSL -m 120 "$url?bbox=$2&$opts" -o "$out/$1.tif"; }
get mississippi -89.20,30.00,-88.70,30.50
get nantucket -70.40,41.10,-69.90,41.60
get virgin_islands -65.10,18.10,-64.60,18.60
get wrangell -132.70,56.20,-132.20,56.70
sha256sum "$out"/*.tif
