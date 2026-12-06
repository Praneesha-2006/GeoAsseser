"""Dataset-driven GeoAsseser inference, reusing the existing /predict implementation.

Example:
 python auto_pipeline.py --dataset "D:/xview2/test/images" --output "D:/geo_results"
 python auto_pipeline.py --dataset "D:/xview2/test/images" --output "D:/geo_results" --watch --interval 20
"""
import argparse
import asyncio
import base64
import csv
import hashlib
import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from fastapi import UploadFile
from app import predict, validate_geotiff

BASE_DIR = Path(__file__).resolve().parent
EXTENSIONS = {'.tif', '.tiff'}
PAIR_RE = re.compile(r'^(.*?)(?:[_-])(pre|post)(?:[_-]disaster)?$', re.I)


def discover_pairs(root: Path):
    """Match ..._pre_disaster.tif to ..._post_disaster.tif, including subfolders.

    Supports pre/ and post/ directories as well as same-folder naming.
    """
    files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    grouped = {}
    for path in files:
        stem = path.stem
        match = PAIR_RE.match(stem)
        if match:
            base, phase = match.groups()
            rel_dir = path.parent.relative_to(root)
            key = (str(rel_dir).casefold(), base.casefold())
        else:
            phase_dir = path.parent.name.lower()
            if phase_dir in ('pre', 'post', 'pre_disaster', 'post_disaster'):
                phase = 'pre' if phase_dir.startswith('pre') else 'post'
                key = (str(path.parent.parent.relative_to(root)).casefold(), stem.casefold())
            else:
                continue
        grouped.setdefault(key, {})[phase.lower()] = path
    for key, paths in sorted(grouped.items()):
        if 'pre' in paths and 'post' in paths:
            yield key, paths['pre'], paths['post']


def fingerprint(pre: Path, post: Path) -> str:
    signature = '|'.join(f'{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}' for p in (pre, post))
    return hashlib.sha256(signature.encode()).hexdigest()


async def process_pair(pre: Path, post: Path, folder: Path):
    """Call the same function as the manual upload endpoint, retaining its exact output."""
    pre_bytes, post_bytes = pre.read_bytes(), post.read_bytes()
    # The existing endpoint validates genuine georeferenced GeoTIFFs.
    validate_geotiff(pre_bytes, pre.name)
    validate_geotiff(post_bytes, post.name)
    pre_file = UploadFile(filename=pre.name, file=io.BytesIO(pre_bytes))
    post_file = UploadFile(filename=post.name, file=io.BytesIO(post_bytes))
    response = await predict(pre_file=pre_file, post_file=post_file)
    if response.status_code != 200:
        raise RuntimeError(f'Inference returned HTTP {response.status_code}')
    payload = json.loads(response.body)
    folder.mkdir(parents=True, exist_ok=True)
    for field, filename in [('pre_image', 'pre.png'), ('post_image', 'post.png'), ('overlay_image', 'overlay.png')]:
        if payload.get(field):
            raw = payload[field]
            if raw.startswith('data:'):
                raw = raw.split(',', 1)[1]
            (folder / filename).write_bytes(base64.b64decode(raw))
    if payload.get('map_html'):
        (folder / 'damage_map.html').write_text(payload['map_html'], encoding='utf-8')
    # Save the exact /predict JSON alongside decomposed images, for easy reuse.
    (folder / 'result.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    return payload


def safe_id(key):
    raw = '/'.join(key)
    return re.sub(r'[^a-zA-Z0-9_-]+', '_', raw).strip('_')[:75] + '_' + hashlib.sha1(raw.encode()).hexdigest()[:8]


def write_index(output: Path, records):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'index.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    columns = ['id', 'status', 'pre_file', 'post_file', 'result_dir', 'has_geo', 'center_lat', 'center_lon', 'error']
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records.values())
    # Static navigation page for results; no separate server needed.
    import html
    rows = []
    for record in records.values():
        rid = record['id']
        link = f"{quote(rid)}/overlay.png" if record['status'] == 'completed' else ''
        preview = f'<a href="{link}">View overlay</a> · <a href="{quote(rid)}/damage_map.html">Map</a> · <a href="{quote(rid)}/result.json">JSON</a>' if link else ''
        rows.append(f"<tr><td>{html.escape(rid)}</td><td>{html.escape(record['status'])}</td><td>{preview}</td><td>{html.escape(record.get('error', ''))}</td></tr>")
    page = '<!doctype html><html><head><meta charset="utf-8"><title>GeoAsseser Dataset Results</title><style>body{font:16px system-ui;margin:3rem;background:#0b1220;color:#eee}a{color:#67e8f9}table{width:100%;border-collapse:collapse}td,th{padding:12px;border-bottom:1px solid #334155;text-align:left}</style></head><body><h1>GeoAsseser automated analyses</h1><p>Results are generated using the original /predict processing pipeline.</p><table><tr><th>Pair</th><th>Status</th><th>Outputs</th><th>Error</th></tr>' + ''.join(rows) + '</table></body></html>'
    (output / 'index.html').write_text(page, encoding='utf-8')


async def run_pipeline(root: Path, output: Path, watch: bool = True,
                       interval: float = 20.0, retry_failed: bool = False):
    """Process discovered image pairs, optionally continuing to watch the dataset."""
    root, output = root.resolve(), output.resolve()
    if not root.is_dir():
        raise ValueError(f'Dataset folder not found: {root}')
    if root == output or root in output.parents:
        raise ValueError('Output must not be within the dataset folder')

    output.mkdir(parents=True, exist_ok=True)
    index_path = output / 'index.json'
    try:
        records = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else {}
    except (ValueError, OSError):
        records = {}
    while True:
        pairs = list(discover_pairs(root))
        print(f'Found {len(pairs)} paired GeoTIFF scene(s) in {root}', flush=True)
        for key, pre, post in pairs:
            rid = safe_id(key)
            fp = fingerprint(pre, post)
            old = records.get(rid, {})
            if old.get('fingerprint') == fp and (
                old.get('status') == 'completed'
                or (old.get('status') == 'failed' and not retry_failed)
            ):
                continue
            print(f'Processing {rid}: {pre.name} + {post.name}', flush=True)
            record = {
                'id': rid,
                'fingerprint': fp,
                'status': 'processing',
                'pre_file': str(pre),
                'post_file': str(post),
                'result_dir': str(output / rid),
                'has_geo': '',
                'center_lat': '',
                'center_lon': '',
                'error': '',
                'updated_at': datetime.now(timezone.utc).isoformat(),
            }
            records[rid] = record
            write_index(output, records)
            try:
                result = await process_pair(pre, post, output / rid)
                center = result.get('center') or {}
                record.update(
                    status='completed',
                    has_geo=result.get('has_geo', False),
                    center_lat=center.get('lat'),
                    center_lon=center.get('lon'),
                )
                print(f'  Done -> {output / rid}', flush=True)
            except Exception as e:
                record.update(status='failed', error=f'{type(e).__name__}: {e}')
                print(f'  FAILED: {record["error"]}', flush=True)
            finally:
                record['updated_at'] = datetime.now(timezone.utc).isoformat()
                write_index(output, records)
        if not watch:
            break
        await asyncio.sleep(max(interval, 1.0))
    print(f'Results index: {output / "index.html"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path(os.environ.get(
        'GEOASSESSER_DATASET_DIR', BASE_DIR / 'dataset')),
        help='Root of dataset GeoTIFF images')
    parser.add_argument('--output', type=Path, default=Path(os.environ.get(
        'GEOASSESSER_RESULTS_DIR', BASE_DIR / 'dataset_results')))
    parser.add_argument('--watch', action='store_true', help='Continuously discover new/updated image pairs')
    parser.add_argument('--interval', type=float, default=20.0, help='Watch polling interval, seconds')
    parser.add_argument('--retry-failed', action='store_true', help='Retry pairs that failed on prior pass')
    args = parser.parse_args()
    root, output = args.dataset.resolve(), args.output.resolve()
    if not root.exists():
        parser.error(f'Dataset folder not found: {root}')
    try:
        asyncio.run(run_pipeline(root, output, args.watch, args.interval, args.retry_failed))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
