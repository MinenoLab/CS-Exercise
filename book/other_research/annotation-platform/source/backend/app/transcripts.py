"""Local, per-project speech transcripts with one concurrent CPU process."""
import fcntl
import json
import os
import subprocess
from threading import Thread
from contextlib import ExitStack

from .media import inside


def _lock(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _paths(settings, project, media):
    folder = inside(settings.data_dir, 'transcripts', project)
    return folder, folder / (media + '.json'), folder / (media + '.lock')


def transcript_status(settings, project, media):
    _, result, lock = _paths(settings, project, media)
    if lock.exists():
        with lock.open('rb') as file:
            if not _lock(file):
                return {'state': 'running'}
    if result.is_file():
        return json.loads(result.read_text())
    return {'state': 'idle'}


def _runtime(settings):
    python = settings.code_dir / '.venv-transcribe/bin/python'
    model = inside(settings.data_dir, 'models', 'faster-whisper-small')
    return python, model


def _runtime_available(python, model):
    return python.is_file() and all((model / name).is_file() for name in ('model.bin', 'tokenizer.json', 'config.json'))


def start_transcript(settings, project, media, source, first_pts):
    folder, result, lock = _paths(settings, project, media)
    python, model = _runtime(settings)
    if not _runtime_available(python, model):
        return {'state': 'unavailable'}
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    global_lock = inside(settings.data_dir, 'transcripts', 'cpu-worker.lock')
    with ExitStack() as stack:
        media_file = stack.enter_context(lock.open('a+b'))
        if not _lock(media_file):
            return {'state': 'running'}
        if result.is_file():
            previous = json.loads(result.read_text())
            if previous['state'] != 'error':
                return previous
        worker_file = stack.enter_context(global_lock.open('a+b'))
        if not _lock(worker_file):
            return {'state': 'busy'}
        # The child inherits the locks, so a Web restart cannot launch a duplicate job.
        env = os.environ | {'HF_HUB_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2'}
        process = subprocess.Popen(
            [str(python), str(settings.code_dir / 'scripts/transcribe_video.py'),
             '--source', str(source), '--model', str(model), '--result', str(result),
             '--first-pts', '' if first_pts is None else str(first_pts)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=settings.code_dir, env=env, start_new_session=True,
            pass_fds=(media_file.fileno(), worker_file.fileno()),
        )
        Thread(target=process.wait, daemon=True).start()
    return {'state': 'running'}



def prepare_next_transcript(db, settings):
    """Start one original video in the background if the CPU slot is free."""
    if not _runtime_available(*_runtime(settings)):
        return False
    root = inside(settings.data_dir, 'transcripts')
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / 'cpu-worker.lock').open('a+b') as cpu_lock:
        if not _lock(cpu_lock):
            return False

    rows = db.execute("""SELECT m.project_id, m.id, m.source_key, f.pts
        FROM media_catalog c
        JOIN media_versions m ON m.project_id=c.project_id AND m.id=c.media_id
        JOIN frame_sources f ON f.project_id=m.project_id AND f.media_id=m.id AND f.frame_index=0
        WHERE m.kind='video' AND f.source_media=m.id
        ORDER BY c.rowid DESC""").fetchall()
    for row in rows:
        project, media = row['project_id'], row['id']
        _, result, _ = _paths(settings, project, media)
        # Preserve completed and failed results. The editor can retry a failure.
        if result.exists():
            continue
        job = start_transcript(settings, project, media,
                               inside(settings.data_dir, row['source_key']), row['pts'])
        return job['state'] == 'running'
    return False
