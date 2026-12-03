"""Render one edit from RUN/edit_plans.json: exact-frame segments joined by 1 s video/audio crossfades, 4K HEVC.

Usage: render_edit.py synced_fits/2026-12-02 "Bill Crump 2026-12-02"
Each plan names its source_dir (camera originals or Studio exports); output goes to ~/Movies/<title>.mp4.
Run one process per title to render edits in parallel.
"""
import json
import subprocess
import sys
from pathlib import Path

FPS = 60000 / 1001
FADE_FRAMES = 60
BITRATE = '80M'


def probe(path):
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,width,height:format=duration', '-of', 'json', str(path)]))
    video = next(s for s in info['streams'] if s['codec_type'] == 'video')
    return float(info['format']['duration']), (video['width'], video['height'])


run, title = Path(sys.argv[1]).resolve(), sys.argv[2]
plan = json.loads((run / 'edit_plans.json').read_text())[title]
output = Path.home() / 'Movies' / f'{title}.mp4'
partial = output.with_name(output.stem + '.rendering.mp4')
assert not output.exists(), f'{output} already exists'

segments = []
for s in plan['segments']:
    source = Path(plan['source_dir']) / f"{s['clip']}.mp4"
    duration, size = probe(source)
    assert size == (3840, 2160), (source, size)
    assert 0 <= s['start'] < s['end'] <= duration + 0.05, (source, s, duration)
    start_frame, end_frame = round(s['start'] * FPS), int(s['end'] * FPS)
    segments.append({'source': str(source), 'start_frame': start_frame,
                     'duration': (end_frame - start_frame) / FPS})

fade = FADE_FRAMES / FPS
cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-y', '-filter_complex_threads', '2']
for s in segments:
    cmd += ['-hwaccel', 'videotoolbox', '-threads', '2', '-ss', f"{s['start_frame'] / FPS:.6f}",
            '-t', f"{s['duration']:.6f}", '-i', s['source']]
filters = []
for i in range(len(segments)):
    filters += [f'[{i}:v:0]settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[v{i}]',
                f'[{i}:a:0]aresample=48000,asetpts=PTS-STARTPTS[a{i}]']
v, a, expected = 'v0', 'a0', segments[0]['duration']
for i in range(1, len(segments)):
    filters += [f'[{v}][v{i}]xfade=transition=fade:duration={fade:.9f}:offset={expected - fade:.9f}[x{i}]',
                f'[{a}][a{i}]acrossfade=d={fade:.9f}:c1=tri:c2=tri[z{i}]']
    expected += segments[i]['duration'] - fade
    v, a = f'x{i}', f'z{i}'
cmd += ['-filter_complex', ';'.join(filters), '-map', f'[{v}]', '-map', f'[{a}]',
        '-c:v', 'hevc_videotoolbox', '-b:v', BITRATE, '-tag:v', 'hvc1', '-pix_fmt', 'yuv420p',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        '-c:a', 'aac', '-b:a', '256k', '-fps_mode', 'cfr', '-r', '60000/1001', '-movflags', '+faststart', str(partial)]

status = run / f'{title}_render.json'
status.write_text(json.dumps({'status': 'rendering', 'expected_duration': expected, 'segments': segments}, indent=2))
print(f'Rendering {title}: {expected:.2f} s from {len(segments)} segments', flush=True)
with (run / f'{title}_render.log').open('w') as log:
    subprocess.run(cmd, stdout=log, stderr=log, check=True)
duration, size = probe(partial)
assert size == (3840, 2160) and abs(duration - expected) < 0.25, (duration, size, expected)
partial.rename(output)
status.write_text(json.dumps({'status': 'complete', 'path': str(output), 'duration': duration,
                              'expected_duration': expected, 'segments': segments}, indent=2))
print('COMPLETE', output, flush=True)
