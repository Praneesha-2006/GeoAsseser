"""Offline report rendering; no browser or map tile service required."""
import io
from datetime import datetime, timezone
from html import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage

PALETTE = {1: '#00a640', 2: '#c6ac00', 3: '#ff8c00', 4: '#ef3333'}


def summarize(locations, has_geo):
    counts = {name: sum(p['class_name'] == name for p in locations)
              for name in ('no-damage', 'minor-damage', 'major-damage', 'destroyed')}
    total = len(locations)
    return dict(counts=counts, total_buildings=total,
                destroyed_percent=round(100 * counts['destroyed'] / total, 2) if total else 0,
                damaged_percent=round(100 * (total - counts['no-damage']) / total, 2) if total else 0,
                affected_area_m2=round(sum(p.get('damaged_area_m2', p['area_m2'] if p['class_id'] > 1 else 0) for p in locations), 1) if has_geo else None)


def read_metadata(file_bytes, filename):
    from rasterio.io import MemoryFile
    with MemoryFile(file_bytes) as mem:
        with mem.open() as src:
            tags = {k.lower(): v for k, v in src.tags().items()}
            for namespace in src.tag_namespaces():
                tags.update({k.lower(): v for k, v in src.tags(ns=namespace).items()})
    return {'filename': filename or 'Uploaded image',
            'source': next((tags[k] for k in ('source', 'image_source', 'satellite', 'sensor', 'platform') if tags.get(k)), 'Not available'),
            'capture_date': next((tags[k] for k in ('acquisition_datetime', 'acquisition_date', 'capture_date', 'datetime_original', 'tifftag_datetime', 'datetime') if tags.get(k)), 'Not available')}


def map_snapshot(post_img, locations, transform, crs):
    """Plot the same building circles and severity heat weights on uploaded imagery."""
    from rasterio.warp import transform as reproject
    h, w = post_img.shape[:2]
    scale = min(1000 / w, 650 / h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    base = Image.fromarray(post_img).resize(size).convert('RGBA')
    heat = Image.new('RGBA', size)
    circles = Image.new('RGBA', size)
    hd, cd = ImageDraw.Draw(heat), ImageDraw.Draw(circles)
    for loc in locations:
        x, y = loc['lon'], loc['lat']
        if crs is not None and crs != 'EPSG:4326':
            xs, ys = reproject('EPSG:4326', crs, [x], [y])
            x, y = xs[0], ys[0]
        col, row = ~transform * (x, y)
        x, y = col * scale, row * scale
        radius = max(3, (loc['area_px'] / np.pi) ** .5 * scale)
        if loc['class_id'] > 1:
            hd.ellipse((x-20, y-20, x+20, y+20), fill=(255, 40, 0, 35 * loc['class_id']))
        cd.ellipse((x-radius, y-radius, x+radius, y+radius), outline=PALETTE[loc['class_id']], width=2)
    base = Image.alpha_composite(base, heat.filter(ImageFilter.GaussianBlur(14)))
    return np.asarray(Image.alpha_composite(base, circles).convert('RGB'))


def build_pdf_report(pre_img, post_img, overlay_img, stats, locations, has_geo,
                     center_lat, center_lon, metadata=None, snapshot=None):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    styles['Heading2'].keepWithNext = True
    story = []
    def para(text):
        return Paragraph(text, styles['BodyText'])
    def section(text):
        story.extend([Spacer(1, 12), Paragraph(text, styles['Heading2'])])
    def table(rows, widths=None):
        t = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f3a5c')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f1f5f9')]),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ('GRID', (0, 0), (-1, -1), .3, colors.lightgrey)]))
        story.append(t)
    def image(array, width, max_height):
        out = io.BytesIO()
        Image.fromarray(array).save(out, format='PNG')
        h, w = array.shape[:2]
        factor = min(width / w, max_height / h)
        return PDFImage(out, width=w * factor, height=h * factor)
    story.append(Paragraph('Disaster Damage Assessment Report', styles['Title']))
    story.append(para('Generated: ' + datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')))
    story.append(para(f'Location: {center_lat:.6f}, {center_lon:.6f}' if has_geo else 'Location: unavailable (no georeferencing)'))
    for name, info in (metadata or {}).items():
        story.append(para(f"<b>{escape(name.title())} image:</b> {escape(str(info['filename']))}<br/>Source: {escape(str(info['source']))}; capture date: {escape(str(info['capture_date']))}"))
    section('Visual summary')
    table([['Pre-disaster', 'Post-disaster', 'Damage overlay'],
           [image(pre_img, 165, 165), image(post_img, 165, 165), image(overlay_img, 165, 165)]], [180]*3)
    story.append(para('Legend: green = no damage; yellow = minor; orange = major; red = destroyed.'))
    summary = summarize(locations, has_geo)
    section('Damage statistics')
    table([['Damage class', 'Buildings', 'Image coverage'], *[
        [name, count, f"{stats.get(name, {}).get('percent', 0):.2f}%"]
        for name, count in summary['counts'].items()]], [240, 120, 180])
    story.append(para(f"Total buildings detected: {summary['total_buildings']}<br/>Destroyed: {summary['destroyed_percent']:.2f}% of buildings; damaged (minor, major or destroyed): {summary['damaged_percent']:.2f}% of buildings<br/>Total affected footprint area: " + (f"{summary['affected_area_m2']:,.1f} m&#178; (approximate)" if has_geo else 'unavailable without georeferencing')))
    story.append(para('Building counts estimate connected damage regions of at least 15 pixels; mixed-class or touching buildings may be split or merged. Area is the estimated damaged building footprint, not the disaster extent.'))
    section('Map snapshot')
    if snapshot is not None:
        story.append(image(snapshot, 540, 320))
        story.append(para('Static geographic view using uploaded post-disaster imagery and the interactive map building data: footprint circles with severity-weighted heat. This is an offline rendering, not a Folium basemap screenshot.'))
    else:
        story.append(para('Unavailable: image has no usable geographic coordinates.'))
    section('Road accessibility')
    story.append(para('Not assessed: no road accessibility module is connected. Blocked or accessible routes cannot be inferred from these building predictions.'))
    section('Building geolocation - highest severity first')
    if has_geo and locations:
        rows = [['Damage class', 'Latitude', 'Longitude', 'Area (m2)', 'Maps']]
        for p in sorted(locations, key=lambda p: (-p['class_id'], -p['area_px'])):
            link = f"https://www.google.com/maps/search/?api=1&amp;query={p['lat']:.6f},{p['lon']:.6f}"
            rows.append([p['class_name'], f"{p['lat']:.6f}", f"{p['lon']:.6f}", f"{p['area_m2']:,.1f}", para(f'<link href="{link}" color="blue">Open map</link>')])
        table(rows, [145, 100, 100, 95, 100])
    else:
        story.append(para('No geolocated buildings available.'))
    story.extend([Spacer(1, 14), para('AI estimates require field verification by disaster response professionals.')])
    def footer(canvas, document):
        canvas.setFont('Helvetica', 8)
        canvas.drawRightString(document.pagesize[0]-36, 20, f'Page {document.page}')
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
