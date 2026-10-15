"""
Batch rescue-map generator.

Scans a whole folder of post-disaster .tif images, runs the damage model on
each one, and plots EVERY detected building as a circle on a single combined
map — sized by how big the building blob is, colored by damage severity.

Usage:
    python batch_map.py

Edit the two paths below (MODEL_PATH, IMAGES_DIR) to match your setup, then
run it. It saves an HTML file you can open directly in any browser — no web
server needed for this one.
"""

import os
import math
import numpy as np
import torch
import segmentation_models_pytorch as smp
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.crs import CRS
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import ndimage as ndi
from scipy.ndimage import binary_opening
import folium
from folium.plugins import HeatMap

# ------------------------------------------------------------------
# CONFIG — edit these two lines
# ------------------------------------------------------------------
MODEL_PATH = "best_model_combined.pth"
IMAGES_DIR = r"D:\xview2_subset\hold_images"   # folder containing *_post_disaster.tif files
OUTPUT_HTML = "rescue_map.html"

# ------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

CLASS_NAMES = {1: "no-damage", 2: "minor-damage", 3: "major-damage", 4: "destroyed"}
CLASS_COLORS = {1: "green", 2: "#ccbb00", 3: "orange", 4: "red"}
MIN_AREA_PX = 15  # ignore tiny noise blobs smaller than this many pixels

model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=5)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()


def run_inference(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    tensor = torch.from_numpy(padded.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)
        pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy()
    return pred[:h, :w]


def process_image(path: str):
    with rasterio.open(path) as src:
        img = src.read()[:3]
        img = np.transpose(img, (1, 2, 0))
        transform = src.transform
        crs = src.crs

    if transform is None or transform.is_identity:
        return []  # no usable geo-data, skip this file

    mask = run_inference(img)

    locations = []
    for class_id in (1, 2, 3, 4):  # skip background (0)
        binary = (mask == class_id).astype(np.uint8)
        labeled = label(binary)
        for region in regionprops(labeled):
            if region.area < MIN_AREA_PX:
                continue
            row, col = region.centroid
            x, y = transform * (col, row)
            if crs is not None and crs.to_epsg() not in (4326, None):
                lons, lats = warp_transform(crs, CRS.from_epsg(4326), [x], [y])
                lon, lat = lons[0], lats[0]
            else:
                lon, lat = x, y
            locations.append({"lat": lat, "lon": lon, "area": region.area, "class": class_id})
    return locations


def cluster_damage_locations(locations, center_lat, cell_size_m=80):
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * math.cos(math.radians(center_lat))
    cell_deg_lat = cell_size_m / meters_per_deg_lat
    cell_deg_lon = cell_size_m / meters_per_deg_lon

    cells = {}
    for loc in locations:
        if loc["class"] not in (2, 3, 4):
            continue
        key = (round(loc["lat"] / cell_deg_lat), round(loc["lon"] / cell_deg_lon))
        cells.setdefault(key, []).append(loc)

    severity_rank = {4: 3, 3: 2, 2: 1}
    clusters = []
    for cell_locs in cells.values():
        lat = sum(l["lat"] for l in cell_locs) / len(cell_locs)
        lon = sum(l["lon"] for l in cell_locs) / len(cell_locs)
        counts = {2: 0, 3: 0, 4: 0}
        for l in cell_locs:
            counts[l["class"]] += 1
        dominant_class = max(counts, key=lambda c: (counts[c] > 0, severity_rank[c], counts[c]))
        total = sum(counts.values())
        clusters.append({
            "lat": lat, "lon": lon, "total": total,
            "minor": counts[2], "major": counts[3], "destroyed": counts[4],
            "dominant_class": dominant_class,
        })
    return clusters


def main():
    files = [f for f in os.listdir(IMAGES_DIR) if f.endswith("_post_disaster.tif")]
    print(f"Found {len(files)} post-disaster images in {IMAGES_DIR}")

    all_locations = []
    for i, fname in enumerate(files, 1):
        path = os.path.join(IMAGES_DIR, fname)
        locs = process_image(path)
        all_locations.extend(locs)
        print(f"[{i}/{len(files)}] {fname} — {len(locs)} buildings")

    print(f"\nTotal buildings plotted: {len(all_locations)}")

    if not all_locations:
        print("No buildings detected — nothing to map.")
        return

    center_lat = float(np.mean([l["lat"] for l in all_locations]))
    center_lon = float(np.mean([l["lon"] for l in all_locations]))

    m = folium.Map(location=[center_lat, center_lon], zoom_start=15, tiles=None)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, and the GIS community",
        name="Satellite",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street Map", overlay=False, control=True).add_to(m)

    clusters = cluster_damage_locations(all_locations, center_lat)
    cluster_layer = folium.FeatureGroup(name="Destruction Clusters", show=True)
    for c in clusters:
        ring_color = CLASS_COLORS[c["dominant_class"]]
        ring_radius_m = min(150, 12 + c["total"] * 9)
        folium.Circle(
            location=[c["lat"], c["lon"]],
            radius=ring_radius_m,
            color=ring_color,
            weight=3,
            fill=False,
            popup=(f"{c['total']} damaged buildings nearby<br>"
                   f"Destroyed: {c['destroyed']} | Major: {c['major']} | Minor: {c['minor']}<br>"
                   f"~{ring_radius_m:.0f} m radius"),
        ).add_to(cluster_layer)
        folium.Circle(
            location=[c["lat"], c["lon"]],
            radius=6,
            color=ring_color,
            fill=True,
            fill_color=ring_color,
            fill_opacity=0.9,
        ).add_to(cluster_layer)
    cluster_layer.add_to(m)

    markers_layer = folium.FeatureGroup(name="Buildings", show=False)
    for loc in all_locations:
        color = CLASS_COLORS[loc["class"]]
        radius = 3 + (loc["area"] ** 0.5) / 4  # bigger buildings -> bigger circles
        folium.CircleMarker(
            location=[loc["lat"], loc["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.55,
            popup=f"{CLASS_NAMES[loc['class']]}<br>{loc['lat']:.6f}, {loc['lon']:.6f}<br>area: {loc['area']}px",
        ).add_to(markers_layer)
    markers_layer.add_to(m)

    heat_data = [[loc["lat"], loc["lon"], loc["class"]] for loc in all_locations]
    heat_layer = folium.FeatureGroup(name="Damage Heatmap", show=False)
    HeatMap(heat_data, radius=20, blur=15, max_zoom=18,
            gradient={0.25: "green", 0.5: "yellow", 0.75: "orange", 1.0: "red"}).add_to(heat_layer)
    heat_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    m.save(OUTPUT_HTML)
    print(f"\nSaved map to {OUTPUT_HTML} — open it directly in your browser.")


if __name__ == "__main__":
    main()
