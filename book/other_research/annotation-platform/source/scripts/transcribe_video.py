"""Transcribe a video's audio on CPU, with timestamps relative to its first frame."""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path


MEDIA_OPTIONS = ['-protocol_whitelist', 'file,pipe', '-format_whitelist', 'mov,matroska,webm,avi']


def start_time(stream):
    try:
        value = float(stream.get('start_time', 0))
    except (ValueError, TypeError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def transcribe(source, model, first_pts, directory):
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', *MEDIA_OPTIONS, '-show_entries', 'stream=codec_type,start_time', '-of', 'json', str(source)],
        check=True, capture_output=True, timeout=60,
    )
    streams = json.loads(probe.stdout)['streams']
    audio = next((stream for stream in streams if stream['codec_type'] == 'audio'), None)
    if audio is None:
        return {'state': 'no_audio', 'segments': []}
    video = next(stream for stream in streams if stream['codec_type'] == 'video')
    origin = first_pts if first_pts is not None and math.isfinite(first_pts) else start_time(video)
    offset = start_time(audio) - origin
    alignment = f'asetpts=PTS-STARTPTS+({offset:.9f})/TB,aresample=async=1:first_pts=0'
    with tempfile.TemporaryDirectory(dir=directory, prefix='audio-') as temp:
        wav = Path(temp) / 'speech.wav'
        subprocess.run(
            ['ffmpeg', '-nostdin', '-v', 'error', *MEDIA_OPTIONS, '-threads', '2', '-i', str(source),
             '-map', '0:a:0', '-vn', '-af', alignment, '-ac', '1', '-ar', '16000', str(wav)],
            check=True, capture_output=True, timeout=600,
        )
        from faster_whisper import WhisperModel
        recognizer = WhisperModel(str(model), device='cpu', compute_type='int8',
                                  cpu_threads=2, num_workers=1, local_files_only=True)
        utterances, _ = recognizer.transcribe(str(wav), beam_size=5, vad_filter=True,
                                              word_timestamps=True, condition_on_previous_text=False)
        segments = []
        for item in utterances:
            words = [word for word in item.words or [] if word.word.strip() and word.end > word.start
                     and math.isfinite(word.start) and math.isfinite(word.end)]
            start, end = (words[0].start, words[-1].end) if words else (item.start, item.end)
            text = item.text.strip()
            if text and math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
                segments.append({'start': round(start, 3), 'end': round(end, 3), 'text': text})
    return {'state': 'ready', 'segments': segments}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--first-pts', required=True)
    args = parser.parse_args()
    try:
        result = transcribe(args.source, args.model, float(args.first_pts) if args.first_pts else None, args.result.parent)
    except Exception:
        result = {'state': 'error', 'message': '音声の読み取りまたは文字起こしに失敗しました．'}
    temp = args.result.with_suffix('.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False))
    temp.replace(args.result)


if __name__ == '__main__':
    main()
