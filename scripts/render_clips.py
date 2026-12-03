"""Cut Instagram clips and YouTube Shorts listed in RUN/clips.json from the Studio overlay exports in ~/Movies.

Usage: render_clips.py synced_fits/2026-12-02
Each entry has name, format (a FORMATS key), clip (file stem), and start/end in source seconds.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MOVIES = Path.home() / 'Movies'
WORKERS = 3  # hardware decoder/encoder sessions on the 16 GB Mac
# Shorts centre-crop 16:9 to 9:16, which drops the dashboard; see metadata/VIDEO_PREFERENCES.md.
FORMATS = {
    'instagram': dict(folder='MTB Instagram', suffix='720p', size=(1280, 720), bitrate='28M',
                      filter='scale=1280:720:flags=lanczos'),
    'short': dict(folder='MTB Shorts', suffix='Short', size=(1080, 1920), bitrate='40M',
                  filter='crop=1215:2160,scale=1080:1920:flags=lanczos,setsar=1'),
}


def render(entry, date):
    fmt = FORMATS[entry['format']]
    output = MOVIES / f"{fmt['folder']} {date}" / f"{entry['name']} {date} {fmt['suffix']}.mp4"
    output.parent.mkdir(exist_ok=True)
    assert not output.exists(), f'{output} already exists'
    duration = entry['end'] - entry['start']
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-hwaccel', 'videotoolbox', '-ss', str(entry['start']), '-t', str(duration),
        '-i', str(MOVIES / f"{entry['clip']}.mp4"), '-map', '0:v:0', '-map', '0:a:0', '-vf', fmt['filter'],
        '-c:v', 'h264_videotoolbox', '-b:v', fmt['bitrate'], '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '160k',
        '-movflags', '+faststart', str(output)], check=True)
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,width,height:format=duration', '-of', 'json', str(output)]))
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    assert any(s['codec_type'] == 'audio' for s in info['streams']), output
    assert (video['width'], video['height']) == fmt['size'], (output, video)
    assert abs(float(info['format']['duration']) - duration) < 0.1, (output, info['format'])
    return output


run = Path(sys.argv[1]).resolve()
entries = json.loads((run / 'clips.json').read_text())
with ThreadPoolExecutor(WORKERS) as pool:
    for path in pool.map(lambda e: render(e, run.name), entries):
        print(path, flush=True)
