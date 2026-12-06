"""Building centroids and areas derived from the pre-disaster footprints."""
import math
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from rasterio.features import shapes
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import transform as warp_transform, transform_geom, reproject, Resampling

CLASS_NAMES = ['background', 'no-damage', 'minor-damage', 'major-damage', 'destroyed']


def align_building_mask(building_mask, pre_transform, pre_crs, post_shape, post_transform, post_crs):
    if pre_crs is not None and post_crs is not None:
        aligned = np.zeros(post_shape, dtype=np.uint8)
        reproject(building_mask.astype(np.uint8), aligned,
                  src_transform=pre_transform, src_crs=pre_crs,
                  dst_transform=post_transform, dst_crs=post_crs,
                  resampling=Resampling.nearest)
        return aligned
    if building_mask.shape != post_shape:
        raise ValueError('Image dimensions differ; georeferenced images are required to align them.')
    return building_mask


def find_building_locations(damage_mask, transform, crs, building_mask, min_area=15):
    if crs is None or transform is None or transform.is_identity:
        return []
    binary = building_mask.astype(bool)
    footprints, _ = ndi.label(binary)
    locations = []
    for region in regionprops(footprints):
        if region.area < min_area:
            continue
        rows, cols = region.coords.T
        values = damage_mask[rows, cols]
        counts = np.bincount(values, minlength=5)
        if not counts[1:5].sum():
            continue  # no damage classification available for this footprint
        class_id = max(range(1, 5), key=lambda c: (counts[c], c))
        row, col = region.centroid
        # Region centroids index pixel centers; affine coordinates index corners.
        x, y = transform * (col + .5, row + .5)
        lon, lat = warp_transform(crs, CRS.from_epsg(4326), [x], [y])
        lon, lat = lon[0], lat[0]
        determinant = abs(transform.a * transform.e - transform.b * transform.d)
        if crs.is_projected:
            pixel_area = determinant * crs.linear_units_factor[1] ** 2
        else:
            # Transform local pixel edges to WGS84, including rotated grids.
            corners = [transform * (col + .5 + dc, row + .5 + dr)
                       for dc, dr in ((0, 0), (1, 0), (0, 1))]
            lons, lats = warp_transform(crs, 'EPSG:4326',
                                        [p[0] for p in corners], [p[1] for p in corners])
            mx = 111320 * math.cos(math.radians(lat))
            ax, ay = (lons[1]-lons[0])*mx, (lats[1]-lats[0])*111320
            bx, by = (lons[2]-lons[0])*mx, (lats[2]-lats[0])*111320
            pixel_area = abs(ax*by-ay*bx)
        area = float(region.area) * pixel_area
        damaged_pixels = int(counts[2:5].sum())
        damaged_area = damaged_pixels * pixel_area
        top, left, _, _ = region.bbox
        local_transform = transform * Affine.translation(left, top)
        geometry = next(shapes(region.image.astype(np.uint8), mask=region.image,
                               transform=local_transform))[0]
        geometry = transform_geom(crs, 'EPSG:4326', geometry)
        locations.append(dict(lat=lat, lon=lon, area_px=int(region.area),
                              footprint_geometry=geometry,
                              area_m2=round(area, 2), damaged_area_m2=round(damaged_area, 2),
                              damaged_percent=round(100*damaged_pixels/region.area, 2),
                              classified_percent=round(100*counts[1:5].sum()/region.area, 2),
                              footprint_radius_m=math.sqrt(area/math.pi),
                              radius_m=math.sqrt(damaged_area/math.pi),
                              class_id=class_id, class_name=CLASS_NAMES[class_id]))
    return sorted(locations, key=lambda p: (-p['class_id'], -p['area_m2']))
