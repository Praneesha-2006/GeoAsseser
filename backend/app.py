import io
import os
import uuid
import base64
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import segmentation_models_pytorch as smp
from rasterio.io import MemoryFile
from rasterio.warp import transform as warp_transform
from rasterio.crs import CRS
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import ndimage as ndi
from scipy.ndimage import binary_opening
import folium
from folium.plugins import HeatMap
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import JSONResponse, Response, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import matplotlib
matplotlib.use("Agg")  # headless — no display available on the server
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, HRFlowable
)

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DAMAGE_MODEL_PATH = str(BASE_DIR / "models" / "damage_model.pth")           # Stage 2 — 5-class damage classification (post-disaster image)
LOCALIZATION_MODEL_PATH = str(BASE_DIR / "models" / "building_localization.pth")  # Stage 1 — binary building mask (pre-disaster image)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAPS_DIR = str(BASE_DIR.parent / "generated_maps")  # saved interactive folium maps, served back via /map/{id}
os.makedirs(MAPS_DIR, exist_ok=True)

CLASS_NAMES = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]
DAMAGE_COLORS = {
    0: (0, 0, 0),        # background(untouched overlay)
    1: (0, 200, 0),      # no-damage - green
    2: (255, 255, 0),    # minor-damage - yellow
    3: (255, 140, 0),    # major-damage - orange
    4: (255, 0, 0),      # destroyed - red
}

# ------------------------------------------------------------------
# Load both models once at startup
# ------------------------------------------------------------------
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,  # weights come from the checkpoint, not ImageNet, at inference time
    in_channels=3,
    classes=5,
)
model.load_state_dict(torch.load(DAMAGE_MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

localization_model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=2,  # background vs building
)
localization_model.load_state_dict(torch.load(LOCALIZATION_MODEL_PATH, map_location=DEVICE))
localization_model.to(DEVICE)
localization_model.eval()

def severity_status(pct: float) -> str:
    if pct < 1:
        return "Minimal"
    elif pct < 5:
        return "Low"
    elif pct < 15:
        return "Moderate"
    return "High"


def overall_severity(affected_pct: float):
    if affected_pct < 5:
        return "LOW", colors.HexColor("#2e8b3d")
    elif affected_pct < 15:
        return "MODERATE", colors.HexColor("#d97706")
    return "HIGH", colors.HexColor("#c0392b")


RECOMMENDED_ACTIONS = {
    "LOW": [
        "Deploy assessment teams to inspect minor damage",
        "Monitor affected areas for further deterioration",
        "Notify local authorities for documentation",
        "No immediate evacuation required",
    ],
    "MODERATE": [
        "Deploy rescue and inspection teams promptly",
        "Prioritize assessment of major-damage buildings for safety",
        "Coordinate with local emergency services",
        "Prepare temporary shelter resources on standby",
    ],
    "HIGH": [
        "Immediate deployment of search and rescue teams",
        "Prioritize destroyed-building locations for urgent response",
        "Coordinate evacuation support with local authorities",
        "Establish an incident command and staging area nearby",
    ],
}

GMAPS_LINK_COLOR = "#1a73e8"


def gmaps_url(lat: float, lon: float, zoom: int = 19) -> str:
    return f"https://www.google.com/maps/@?api=1&map_action=map&center={lat},{lon}&zoom={zoom}&basemap=satellite"


def np_to_rlimage(img: np.ndarray, side_in: float = 2.1) -> RLImage:
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=side_in * inch, height=side_in * inch)


TACTICAL_STATUS = {
    "background": ("\u2014", colors.HexColor("#777777")),
    "no-damage": ("Intact Safe", colors.HexColor("#2e8b3d")),
    "minor-damage": ("Moderate Assessment", colors.HexColor("#b8860b")),
    "major-damage": ("High Impact", colors.HexColor("#d97706")),
    "destroyed": ("CRITICAL Triage", colors.HexColor("#c0392b")),
}


def generate_damage_pie_chart(stats) -> io.BytesIO:
    """Donut chart of damage-class area percentages — quick visual summary
    to sit alongside the Damage Breakdown table."""
    class_order = ["no-damage", "minor-damage", "major-damage", "destroyed"]
    class_colors = {"no-damage": "#00a651", "minor-damage": "#d4a017",
                     "major-damage": "#ff8c00", "destroyed": "#e60000"}

    values, labels, wedge_colors = [], [], []
    for cls in class_order:
        pct = stats.get(cls, {}).get("percent", 0.0)
        if pct <= 0:
            continue
        values.append(pct)
        labels.append(f"{cls.replace('-', ' ').title()}\n{pct:.1f}%")
        wedge_colors.append(class_colors[cls])

    fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=150)
    if values:
        ax.pie(values, labels=labels, colors=wedge_colors,
               wedgeprops=dict(width=0.45, edgecolor="white"),
               textprops={"fontsize": 7.5}, startangle=90)
    ax.set_title("Damage Class Distribution", fontsize=10, fontweight="bold")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_gps_map_image(locations, center_lat: float, center_lon: float) -> io.BytesIO:
    """Render a static GPS scatter map of every detected building, colored
    by damage class, as a PNG. PDFs can't embed an interactive folium map,
    so this is the report's equivalent of the live /predict map — same
    color scheme, plotted by real lat/lon so spatial spread is accurate."""
    fig, ax = plt.subplots(figsize=(6.3, 4.8), dpi=150)

    class_colors = {1: "#00c800", 2: "#ccbb00", 3: "#ff8c00", 4: "#e60000"}
    class_labels = {1: "No Damage", 2: "Minor", 3: "Major", 4: "Destroyed"}

    for class_id in (1, 2, 3, 4):
        pts = [l for l in locations if l["class_id"] == class_id]
        if not pts:
            continue
        ax.scatter(
            [p["lon"] for p in pts], [p["lat"] for p in pts],
            c=class_colors[class_id], s=22, alpha=0.85,
            edgecolors="black", linewidths=0.3, label=class_labels[class_id],
        )

    ax.scatter([center_lon], [center_lat], c="#1a73e8", s=90, marker="*",
               edgecolors="black", linewidths=0.5, label="Center", zorder=5)

    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)
    ax.set_title("GPS Damage Map", fontsize=12, fontweight="bold")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(axis="both", labelsize=7)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(loc="best", fontsize=7, framealpha=0.9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf


def build_pdf_report(
    pre_img, post_img, overlay_img, stats, locations, has_geo, center_lat, center_lon,
    building_summary=None, gps_map_img=None, map_url=None,
    analysis_id=None, area_summary=None, pie_chart_img=None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle("TitleRed", parent=styles["Title"], textColor=colors.HexColor("#c0392b"))
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"], textColor=colors.HexColor("#555555"))
    section_style = ParagraphStyle("Section", parent=styles["Heading2"], textColor=colors.HexColor("#1f3a5c"))
    link_cell_style = ParagraphStyle("LinkCell", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor(GMAPS_LINK_COLOR))

    story.append(Paragraph("Disaster Damage Assessment Report", title_style))
    story.append(Paragraph("AI-Powered Satellite Image Analysis", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#c0392b"), spaceBefore=6, spaceAfter=14))

    h, w = post_img.shape[:2]
    location_str = f"{center_lat:.5f}, {center_lon:.5f}" if has_geo else "Not specified"
    meta_data = []
    if analysis_id:
        meta_data.append(["Analysis ID:", analysis_id])
    meta_data += [
        ["Report Generated:", datetime.now().strftime("%B %d, %Y  %I:%M %p")],
        ["Location:", location_str],
        ["Damage Classification Model:", "U-Net + ResNet34, 5-class (xView2-trained)"],
        ["Building Localization Model:", "U-Net + ResNet34, binary (xView2-trained)"],
        ["Image Size:", f"{w} x {h} pixels"],
    ]
    if has_geo and map_url:
        # The interactive map (damage circles + heatmap, same as the
        # reference folium output) — opens in a browser since a PDF
        # can't embed live JS, so this links out to it instead.
        meta_data.append(["View on Map:", Paragraph(
            f'<a href="{map_url}" color="{GMAPS_LINK_COLOR}"><u>Open Interactive Damage Map</u></a>',
            styles["Normal"],
        )])
    elif has_geo:
        meta_data.append(["View on Map:", Paragraph(
            f'<a href="{gmaps_url(center_lat, center_lon)}" color="{GMAPS_LINK_COLOR}"><u>Open in Google Maps</u></a>',
            styles["Normal"],
        )])
    meta_table = Table(meta_data, colWidths=[1.9 * inch, 4.2 * inch])
    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    affected_pct = sum(
        v["percent"] for k, v in stats.items() if k in ("minor-damage", "major-damage", "destroyed")
    )
    severity_label, severity_color = overall_severity(affected_pct)
    banner = Table([[f"DAMAGE SEVERITY: {severity_label}  —  {affected_pct:.2f}% Area Affected"]],
                    colWidths=[6.5 * inch])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), severity_color),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.white),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 12),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(banner)
    story.append(Spacer(1, 16))

    if area_summary:
        story.append(Paragraph("Area Assessment", section_style))
        story.append(Spacer(1, 6))
        area_rows = [
            ["Total Analyzed Area", "Damaged Surface Area", "Safe / Intact Area"],
            [f"{area_summary['total_km2']:.4f} km\u00b2",
             f"{area_summary['damaged_km2']:.4f} km\u00b2",
             f"{area_summary['safe_km2']:.4f} km\u00b2"],
        ]
        area_table = Table(area_rows, colWidths=[2.17 * inch] * 3)
        area_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5c")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 1), (-1, 1), 12),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(area_table)
        story.append(Spacer(1, 18))

    story.append(Paragraph("Satellite Images", section_style))
    story.append(Spacer(1, 6))
    img_table = Table([
        [Paragraph("<b>Pre-Disaster</b>", styles["Normal"]),
         Paragraph("<b>Post-Disaster</b>", styles["Normal"]),
         Paragraph("<b>Damage Overlay</b>", styles["Normal"])],
        [np_to_rlimage(pre_img), np_to_rlimage(post_img), np_to_rlimage(overlay_img)],
    ], colWidths=[2.15 * inch] * 3)
    img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story.append(img_table)
    story.append(Spacer(1, 18))

    # --- Building count + affected area summary ---------------------------
    if building_summary:
        story.append(Paragraph("Buildings Detected", section_style))
        story.append(Spacer(1, 6))
        counts = building_summary["counts"]
        summary_rows = [["Total Buildings", "No Damage", "Minor", "Major", "Destroyed", "Affected Area"]]
        summary_rows.append([
            str(building_summary["total"]),
            str(counts.get(1, 0)),
            str(counts.get(2, 0)),
            str(counts.get(3, 0)),
            str(counts.get(4, 0)),
            f"{building_summary['affected_area_m2']:,.0f} m\u00b2",
        ])
        summary_table = Table(summary_rows, colWidths=[1.1 * inch] * 5 + [1.0 * inch])
        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5c")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 18))

    story.append(Paragraph("Damage Breakdown", section_style))
    story.append(Spacer(1, 6))
    class_order = ["background", "no-damage", "minor-damage", "major-damage", "destroyed"]
    breakdown_rows = [["Class", "Coverage %", "Tactical Status"]]
    for cls in class_order:
        pct = stats.get(cls, {}).get("percent", 0.0)
        label_name = cls.replace("-", " ").title()
        status_label, status_color = TACTICAL_STATUS.get(cls, ("\u2014", colors.black))
        status_style = ParagraphStyle(
            f"Status_{cls}", parent=styles["Normal"], fontSize=9.5,
            textColor=status_color, fontName="Helvetica-Bold",
        )
        breakdown_rows.append([label_name, f"{pct:.2f}%", Paragraph(status_label, status_style)])
    breakdown_table = Table(breakdown_rows, colWidths=[2.5 * inch, 2 * inch, 2 * inch])
    breakdown_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(breakdown_table)
    story.append(Spacer(1, 14))

    if pie_chart_img is not None:
        story.append(RLImage(pie_chart_img, width=2.8 * inch, height=2.8 * inch))
        story.append(Spacer(1, 18))

    # --- Static GPS map snapshot ------------------------------------------
    if has_geo and gps_map_img is not None:
        story.append(Paragraph("GPS Damage Map", section_style))
        story.append(Spacer(1, 6))
        story.append(RLImage(gps_map_img, width=6.3 * inch, height=6.3 * inch * (4.8 / 6.3)))
        story.append(Spacer(1, 18))

    if has_geo and locations:
        priority = sorted(
            [l for l in locations if l["class_id"] in (3, 4)],
            key=lambda l: (-l["class_id"], -l["area_m2"]),
        )[:15]
        if priority:
            story.append(Paragraph("Priority Locations (Major Damage / Destroyed)", section_style))
            story.append(Spacer(1, 6))
            loc_rows = [["Type", "Latitude", "Longitude", "Area", "Map"]]
            for loc in priority:
                loc_rows.append([
                    loc["class_name"].replace("-", " ").title(),
                    f"{loc['lat']:.6f}", f"{loc['lon']:.6f}",
                    f"{loc['area_m2']:.0f} m\u00b2",
                    Paragraph(f'<a href="{gmaps_url(loc["lat"], loc["lon"])}" color="{GMAPS_LINK_COLOR}"><u>View</u></a>', link_cell_style),
                ])
            loc_table = Table(loc_rows, colWidths=[1.4 * inch, 1.4 * inch, 1.4 * inch, 1.1 * inch, 1.2 * inch])
            loc_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5c")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(loc_table)
            story.append(Spacer(1, 18))

    story.append(Paragraph("Recommended Actions", section_style))
    story.append(Spacer(1, 6))
    for i, action in enumerate(RECOMMENDED_ACTIONS[severity_label], start=1):
        story.append(Paragraph(f"{i}. {action}", styles["Normal"]))
        story.append(Spacer(1, 3))
    story.append(Spacer(1, 20))

    disclaimer_style = ParagraphStyle("Disclaimer", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#777777"))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#dddddd"), spaceBefore=4, spaceAfter=8))
    story.append(Paragraph(
        "This report was generated automatically by a two-stage xView2 Disaster Damage Assessment "
        "pipeline (building localization + damage classification). Results should be verified by "
        "qualified disaster response professionals before action.",
        disclaimer_style,
    ))

    doc.build(story)
    return buf.getvalue()


app = FastAPI(title="xView2 Damage Assessment")


def read_geotiff(file_bytes: bytes):
    """Read an uploaded image, returning the (H, W, 3) uint8 array plus its
    affine transform and CRS if present (None/None for plain png/jpg)."""
    with MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            img = src.read()
            transform = src.transform
            crs = src.crs
            if img.shape[0] > 3:
                img = img[:3]
            elif img.shape[0] == 1:
                img = np.repeat(img, 3, axis=0)
            img = np.transpose(img, (1, 2, 0))
    if img.dtype != np.uint8:
        img = (img.astype(np.float32) / img.max() * 255).astype(np.uint8)
    return img, transform, crs


def run_inference(img: np.ndarray) -> np.ndarray:
    """Pad to a multiple of 32 (required by the U-Net encoder), run the
    model, then crop the prediction back to the original image size so
    pixel coordinates still line up with the original geotransform."""
    h, w = img.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    img_norm = padded.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)
        pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy()
    return pred[:h, :w]


def run_localization(img: np.ndarray) -> np.ndarray:
    """Same padding trick, but with the Stage 1 binary building-localization
    model, run on the PRE-disaster image. Returns a 0/1 mask — 1 where the
    model thinks there's a building, 0 everywhere else (roads, yards, ash)."""
    h, w = img.shape[:2]
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    padded = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    img_norm = padded.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = localization_model(tensor)
        pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy()
    return pred[:h, :w]


def apply_building_mask(damage_mask: np.ndarray, building_mask: np.ndarray, dilate_px: int = 3) -> np.ndarray:
    """Zero out any damage prediction that falls outside the Stage 1
    building mask — this is the fix for damage 'bleeding' across roads and
    yards. Dilates the building mask slightly first (a few pixels) since
    Stage 1 and Stage 2 predictions won't align pixel-perfectly, and a
    small buffer avoids clipping the edges of buildings Stage 1 got
    slightly tight on."""
    from scipy.ndimage import binary_dilation
    building_binary = building_mask.astype(bool)
    if dilate_px > 0:
        building_binary = binary_dilation(building_binary, iterations=dilate_px)
    result = damage_mask.copy()
    result[~building_binary] = 0
    return result


def clean_and_split_mask(mask: np.ndarray, min_building_size: int = 30, split_min_distance: int = 10) -> np.ndarray:
    """Post-process a raw per-pixel prediction so it looks like distinct
    buildings instead of one continuous blob. Two passes per damage class:

    1. Morphological opening — erodes then re-dilates each class region,
       which snaps off thin bridging strips (e.g. a road or gap that got
       misclassified as connecting two nearby buildings) without shrinking
       the buildings themselves.
    2. Watershed splitting — for blobs that are still large after opening
       (multiple real buildings fused into one because the model couldn't
       resolve the gap between them, common in low-contrast wildfire
       imagery), split them at their internal "necks" using a distance
       transform, so each building gets its own separate region again.
    """
    cleaned = np.zeros_like(mask)
    for class_id in (1, 2, 3, 4):
        binary = (mask == class_id)
        if not binary.any():
            continue

        opened = binary_opening(binary, structure=np.ones((3, 3)))

        distance = ndi.distance_transform_edt(opened)
        coords = peak_local_max(distance, min_distance=split_min_distance, labels=opened)
        peak_mask = np.zeros(distance.shape, dtype=bool)
        if len(coords):
            peak_mask[tuple(coords.T)] = True
        markers, _ = ndi.label(peak_mask)

        if markers.max() > 0:
            split_labels = watershed(-distance, markers, mask=opened)
            cleaned[split_labels > 0] = class_id
        else:
            cleaned[opened] = class_id

    return cleaned


CLASS_MAP_COLORS = {1: "green", 2: "#ccbb00", 3: "orange", 4: "red"}


def pixel_size_in_meters(transform, crs, lat: float):
    """Return (meters_per_pixel_x, meters_per_pixel_y) for a given tile.
    If the CRS is geographic (degrees, e.g. EPSG:4326 or no CRS tag at all —
    common for xView2 tiles), convert degree-sized pixels to meters using
    the standard ~111.32 km/degree latitude approximation, adjusted for
    longitude by the cosine of latitude. If the CRS is already projected
    (e.g. UTM), the transform's units are already meters, so no conversion
    is needed."""
    px_x = abs(transform.a)
    px_y = abs(transform.e)
    is_geographic = crs is None or crs.is_geographic
    if is_geographic:
        meters_per_deg_lat = 111_320.0
        meters_per_deg_lon = 111_320.0 * math.cos(math.radians(lat))
        return px_x * meters_per_deg_lon, px_y * meters_per_deg_lat
    return px_x, px_y  # projected CRS — transform units are already meters


def find_all_building_locations(mask: np.ndarray, transform, crs=None, min_area: int = 15):
    """Find every building blob for every damage class (1-4, skipping
    background), convert each centroid to lat/lon, and compute its real
    ground footprint area in square meters (used to size the map circle
    to the building's true spatial size, not just its raw pixel count)."""
    if transform is None or transform.is_identity:
        return []

    locations = []
    for class_id in (1,2,3,4):
        binary = (mask == class_id).astype(np.uint8)
        labeled = label(binary)
        for region in regionprops(labeled):
            if region.area < min_area:
                continue
            row, col = region.centroid
            x, y = transform * (col, row)
            if crs is not None and crs.to_epsg() not in (4326, None):
                lons, lats = warp_transform(crs, CRS.from_epsg(4326), [x], [y])
                lon, lat = lons[0], lats[0]
            else:
                lon, lat = x, y

            px_m_x, px_m_y = pixel_size_in_meters(transform, crs, lat)
            area_m2 = region.area * px_m_x * px_m_y
            # radius of a circle with the same area as the building footprint,
            # with a small floor so very tiny buildings are still visible on the map
            radius_m = max(2.0, math.sqrt(area_m2 / math.pi))

            locations.append({
                "lat": lat, "lon": lon,
                "area_px": int(region.area),
                "area_m2": round(area_m2, 1),
                "radius_m": round(radius_m, 2),
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
            })
    return locations


def summarize_buildings(locations):
    """Totals used in the PDF report's 'Buildings Detected' section: a
    count per damage class, the grand total, and the combined footprint
    area of everything that isn't 'no-damage' (minor + major + destroyed)."""
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    for loc in locations:
        counts[loc["class_id"]] += 1
    affected_area_m2 = sum(l["area_m2"] for l in locations if l["class_id"] in (2, 3, 4))
    return {
        "counts": counts,
        "total": sum(counts.values()),
        "affected_area_m2": affected_area_m2,
    }


def cluster_damage_locations(locations, center_lat: float, cell_size_m: float = 80):
    """Group nearby damaged buildings (minor/major/destroyed) into grid
    cells. Returns one aggregated point per occupied cell: its centroid,
    a per-class count, the dominant (most severe/common) class, and a
    total count used to size the ring on the map — bigger ring = more
    damaged buildings clustered in that area, which is what a rescue
    team actually wants to prioritize."""
    meters_per_deg_lat = 111_320.0
    meters_per_deg_lon = 111_320.0 * math.cos(math.radians(center_lat))
    cell_deg_lat = cell_size_m / meters_per_deg_lat
    cell_deg_lon = cell_size_m / meters_per_deg_lon

    cells = {}
    for loc in locations:
        if loc["class_id"] not in (2, 3, 4):  # only cluster actual damage, skip no-damage
            continue
        key = (round(loc["lat"] / cell_deg_lat), round(loc["lon"] / cell_deg_lon))
        cells.setdefault(key, []).append(loc)

    # severity priority for picking the "dominant" class in a mixed cell
    severity_rank = {4: 3, 3: 2, 2: 1}

    clusters = []
    for cell_locs in cells.values():
        lat = sum(l["lat"] for l in cell_locs) / len(cell_locs)
        lon = sum(l["lon"] for l in cell_locs) / len(cell_locs)
        counts = {2: 0, 3: 0, 4: 0}
        for l in cell_locs:
            counts[l["class_id"]] += 1
        dominant_class = max(counts, key=lambda c: (counts[c] > 0, severity_rank[c], counts[c]))
        total = sum(counts.values())
        clusters.append({
            "lat": lat, "lon": lon, "total": total,
            "minor": counts[2], "major": counts[3], "destroyed": counts[4],
            "dominant_class": dominant_class,
        })
    return clusters


def build_map(locations, center_lat, center_lon) -> str:
    m = folium.Map(location=[center_lat, center_lon], zoom_start=18, tiles=None)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, and the GIS community",
        name="Satellite",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street Map", overlay=False, control=True).add_to(m)

    # Layer 1: destruction clusters — nearby damaged buildings grouped into
    # one point per area, with an outer ring sized by how many buildings
    # are damaged there (bigger ring = bigger concentration to prioritize)
    # and a small solid center dot colored by the most severe damage type
    # present. This is the primary rescue-planning view, shown by default.
    clusters = cluster_damage_locations(locations, center_lat)
    cluster_layer = folium.FeatureGroup(name="Destruction Clusters", show=True)
    for c in clusters:
        ring_color = CLASS_MAP_COLORS[c["dominant_class"]]
        ring_radius_m = min(150, 12 + c["total"] * 9)  # bigger cluster -> bigger ring, capped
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
            radius=6,  # small solid center dot, fixed size, just marks the exact spot
            color=ring_color,
            fill=True,
            fill_color=ring_color,
            fill_opacity=0.9,
        ).add_to(cluster_layer)
    cluster_layer.add_to(m)

    # Layer 2: individual building footprints, drawn as true geographic
    # circles (radius in real meters) so size reflects actual building
    # footprint and scales correctly as you zoom in/out on the map.
    markers_layer = folium.FeatureGroup(name="Buildings", show=False)
    for loc in locations:
        color = CLASS_MAP_COLORS[loc["class_id"]]
        folium.Circle(
            location=[loc["lat"], loc["lon"]],
            radius=loc["radius_m"],  # meters — real-world, geographically accurate size
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.55,
            weight=2,
            popup=(f"{loc['class_name']}<br>{loc['lat']:.6f}, {loc['lon']:.6f}"
                   f"<br>~{loc['area_m2']:.0f} m&sup2; footprint"),
        ).add_to(markers_layer)
    markers_layer.add_to(m)

    # Layer 3: damage heatmap, weighted so worse damage contributes more heat
    if locations:
        heat_data = [[loc["lat"], loc["lon"], loc["class_id"]] for loc in locations]
        heat_layer = folium.FeatureGroup(name="Damage Heatmap", show=False)
        HeatMap(heat_data, radius=20, blur=15, max_zoom=18,
                gradient={0.25: "green", 0.5: "yellow", 0.75: "orange", 1.0: "red"}).add_to(heat_layer)
        heat_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m.get_root().render()


def make_overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    overlay = img.copy().astype(np.uint8)
    color_mask = np.zeros_like(overlay)
    for class_id, color in DAMAGE_COLORS.items():
        color_mask[mask == class_id] = color
    blended = (overlay * (1 - alpha) + color_mask * alpha).astype(np.uint8)
    blended[mask == 0] = overlay[mask == 0]  # leave background pixels untouched
    return blended


def encode_png(img: np.ndarray) -> str:
    pil_img = Image.fromarray(img)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.post("/predict")
async def predict(pre_file: UploadFile = File(...), post_file: UploadFile = File(...)):
    pre_bytes = await pre_file.read()
    post_bytes = await post_file.read()

    pre_img, _, _ = read_geotiff(pre_bytes)
    post_img, transform, crs = read_geotiff(post_bytes)

    # Stage 1: find actual building pixels from the clean pre-disaster image
    building_mask = run_localization(pre_img)
    # Stage 2: predict damage class on the post-disaster image
    mask = run_inference(post_img)
    mask = clean_and_split_mask(mask)
    # Combine: zero out any damage prediction that falls outside a real
    # building — this is what stops roads/yards from getting colored in
    mask = apply_building_mask(mask, building_mask)
    overlay = make_overlay(post_img, mask)

    unique, counts = np.unique(mask, return_counts=True)
    total = mask.size
    stats = {
        CLASS_NAMES[u]: {"pixels": int(c), "percent": round(100 * c / total, 2)}
        for u, c in zip(unique, counts)
    }

    all_locs = find_all_building_locations(mask, transform, crs=crs)

    map_html = None
    has_geo = transform is not None and not transform.is_identity
    if has_geo:
        h, w = mask.shape
        cx, cy = transform * (w / 2, h / 2)
        if crs is not None and crs.to_epsg() not in (4326, None):
            lons, lats = warp_transform(crs, CRS.from_epsg(4326), [cx], [cy])
            center_lon, center_lat = lons[0], lats[0]
        else:
            center_lon, center_lat = cx, cy
        map_html = build_map(all_locs, center_lat, center_lon)

    return JSONResponse({
        "pre_image": encode_png(pre_img),
        "post_image": encode_png(post_img),
        "overlay_image": encode_png(overlay),
        "stats": stats,
        "has_geo": has_geo,
        "map_html": map_html,
        "locations": all_locs,
    })


@app.get("/map/{map_id}")
async def get_map(map_id: str):
    """Serves a previously generated interactive map back as a web page —
    this is what the PDF report's 'Open Interactive Damage Map' link
    points to, since a PDF can't embed the live folium/Leaflet JS itself."""
    path = os.path.join(MAPS_DIR, f"{map_id}.html")
    if not os.path.isfile(path):
        return Response(content="Map not found or expired.", status_code=404)
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/report")
async def report(request: Request, pre_file: UploadFile = File(...), post_file: UploadFile = File(...)):
    pre_bytes = await pre_file.read()
    post_bytes = await post_file.read()

    pre_img, _, _ = read_geotiff(pre_bytes)
    post_img, transform, crs = read_geotiff(post_bytes)

    building_mask = run_localization(pre_img)
    mask = run_inference(post_img)
    mask = clean_and_split_mask(mask)
    mask = apply_building_mask(mask, building_mask)
    overlay = make_overlay(post_img, mask)

    unique, counts = np.unique(mask, return_counts=True)
    total = mask.size
    stats = {
        CLASS_NAMES[u]: {"pixels": int(c), "percent": round(100 * c / total, 2)}
        for u, c in zip(unique, counts)
    }

    all_locs = find_all_building_locations(mask, transform, crs=crs)
    building_summary = summarize_buildings(all_locs)
    analysis_id = f"GEO-{uuid.uuid4().hex[:10].upper()}"
    pie_chart_img = generate_damage_pie_chart(stats)

    has_geo = transform is not None and not transform.is_identity
    center_lat = center_lon = None
    gps_map_img = None
    map_url = None
    area_summary = None
    if has_geo:
        h, w = mask.shape
        cx, cy = transform * (w / 2, h / 2)
        if crs is not None and crs.to_epsg() not in (4326, None):
            lons, lats = warp_transform(crs, CRS.from_epsg(4326), [cx], [cy])
            center_lon, center_lat = lons[0], lats[0]
        else:
            center_lon, center_lat = cx, cy

        # Real-world area in km², from the same pixel-size conversion used
        # for per-building footprints
        px_m_x, px_m_y = pixel_size_in_meters(transform, crs, center_lat)
        px_area_m2 = px_m_x * px_m_y
        total_px = sum(v["pixels"] for v in stats.values())
        damaged_px = sum(
            v["pixels"] for k, v in stats.items() if k in ("minor-damage", "major-damage", "destroyed")
        )
        total_km2 = total_px * px_area_m2 / 1e6
        damaged_km2 = damaged_px * px_area_m2 / 1e6
        area_summary = {
            "total_km2": total_km2,
            "damaged_km2": damaged_km2,
            "safe_km2": total_km2 - damaged_km2,
        }

        if all_locs:
            gps_map_img = generate_gps_map_image(all_locs, center_lat, center_lon)

            # Save the same interactive map /predict builds (damage circle
            # clusters + heatmap, like the reference folium output) to disk
            # under a unique id, so the PDF can link out to it.
            map_html = build_map(all_locs, center_lat, center_lon)
            map_id = uuid.uuid4().hex[:12]
            with open(os.path.join(MAPS_DIR, f"{map_id}.html"), "w", encoding="utf-8") as f:
                f.write(map_html)
            map_url = f"{str(request.base_url).rstrip('/')}/map/{map_id}"

    pdf_bytes = build_pdf_report(
        pre_img, post_img, overlay, stats, all_locs, has_geo, center_lat, center_lon,
        building_summary=building_summary, gps_map_img=gps_map_img, map_url=map_url,
        analysis_id=analysis_id, area_summary=area_summary, pie_chart_img=pie_chart_img,
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=damage_report.pdf"},
    )


# Serve the frontend (index.html + assets) at the root path.
# Must be mounted last so it doesn't shadow the /predict route above.
app.mount("/", StaticFiles(directory=str(BASE_DIR.parent / "static"), html=True), name="static")