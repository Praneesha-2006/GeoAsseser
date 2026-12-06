"""Read-only routes exposing output created by auto_pipeline.py."""
import json
import os
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix='/api/dataset-results', tags=['Dataset Predictions'])
ROOT = Path(os.environ.get(
    'GEOASSESSER_RESULTS_DIR', Path(__file__).resolve().parent / 'dataset_results'
)).resolve()


def get_record(pair_id):
    records = list_records()
    record = next((r for r in records if r.get('id') == pair_id), None)
    if not record:
        raise HTTPException(status_code=404, detail='Prediction pair not found')
    return record


def list_records():
    index_path = ROOT / 'index.json'
    if not index_path.is_file():
        return []
    try:
        data = json.loads(index_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=503, detail='Results index temporarily unavailable')
    if not isinstance(data, dict):
        raise HTTPException(status_code=500, detail='Invalid results index')
    return [r for r in data.values() if isinstance(r, dict) and isinstance(r.get('id'), str)]


@router.get('')
def get_results():
    records = list_records()
    return {'results': [{k: r.get(k) for k in ('id', 'status', 'pre_file', 'post_file', 'has_geo', 'error')}
                        for r in records], 'total': len(records)}


@router.get('/{pair_id}')
def get_prediction(pair_id: str):
    record = get_record(pair_id)
    if record.get('status') != 'completed':
        raise HTTPException(status_code=409, detail='Prediction is not completed')
    safe_dir = (ROOT / pair_id).resolve()
    if safe_dir.parent != ROOT:
        raise HTTPException(status_code=400, detail='Invalid prediction ID')
    try:
        payload = json.loads((safe_dir / 'result.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        raise HTTPException(status_code=503, detail='Prediction is currently being written')
    # Avoid repeatedly transferring potentially large base64 images; serve files separately
    return {k: v for k, v in payload.items() if k not in ('pre_image', 'post_image', 'overlay_image', 'map_html')}


@router.get('/{pair_id}/file/{filename}')
def get_prediction_file(pair_id: str, filename: str):
    if filename not in {'pre.png', 'post.png', 'overlay.png', 'damage_map.html'}:
        raise HTTPException(status_code=404, detail='Unsupported result file')
    record = get_record(pair_id)
    if record.get('status') != 'completed':
        raise HTTPException(status_code=409, detail='Prediction is not completed')
    safe_dir = (ROOT / pair_id).resolve()
    if safe_dir.parent != ROOT:
        raise HTTPException(status_code=400, detail='Invalid prediction ID')
    file = safe_dir / filename
    if not file.is_file():
        raise HTTPException(status_code=404, detail='Result file not available')
    return FileResponse(file, media_type='text/html' if filename.endswith('.html') else 'image/png',
                        headers={'Cache-Control': 'no-store', **({'Content-Security-Policy': 'sandbox'} if filename.endswith('.html') else {})})
