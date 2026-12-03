#!/usr/bin/env python3
"""Inventory originals and prepare distinct analysis/Studio FITs reproducibly."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct
from zoneinfo import ZoneInfo

import numpy as np
from fit_tool.utils.crc import crc16
from refit.cli import read_video_metadata
from refit.fit_binary import FitBinary
from refit.garmin_connect_fit import download_matching_fit
from refit.insta360_imu import INSTA360_MAGIC
from refit import video_speed_fit as alignment


def shooting_time(path: Path, timezone: str) -> datetime:
    """Read camera shooting time from the bounded Insta360 protobuf trailer."""
    end = path.stat().st_size
    with path.open('rb') as stream:
        if end < 78:
            raise ValueError('Missing Insta360 trailer')
        stream.seek(end - 78)
        footer = stream.read(78)
        if footer[-32:] != INSTA360_MAGIC:
            raise ValueError('Missing Insta360 trailer')
        total = struct.unpack_from('<I', footer, 38)[0]
        directory_size = struct.unpack_from('<I', footer, 2)[0]
        if not 78 <= total <= end or directory_size % 10 or directory_size > total - 78:
            raise ValueError('Invalid trailer bounds')
        stream.seek(end - 78 - directory_size)
        directory = stream.read(directory_size)
        payload = None
        for i in range(0, directory_size, 10):
            kind, size, offset = struct.unpack_from('<HII', directory, i)
            if kind == 257:
                if offset + size > total - 78:
                    raise ValueError('Invalid camera metadata bounds')
                stream.seek(end - total + offset)
                payload = stream.read(size)
                break
    if payload is None:
        raise ValueError('Missing shooting metadata')
    pos = 0

    def varint():
        nonlocal pos
        result = 0
        for shift in range(0, 70, 7):
            if pos >= len(payload):
                raise ValueError('Truncated protobuf')
            byte = payload[pos]
            pos += 1
            result |= (byte & 127) << shift
            if byte < 128:
                return result
        raise ValueError('Oversized protobuf varint')

    while pos < len(payload):
        tag = varint()
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value = varint()
            if field == 7:
                return datetime.strptime(str(value), '%Y%m%d%H%M%S').replace(
                    tzinfo=ZoneInfo(timezone))
        elif wire == 2:
            size = varint()
            pos += size
        elif wire in (1, 5):
            pos += 8 if wire == 1 else 4
        else:
            raise ValueError(f'Unsupported protobuf wire {wire}')
        if pos > len(payload):
            raise ValueError('Truncated protobuf field')
    raise ValueError('Missing shooting time')


def inspect(path: Path, timezone: str) -> dict:
    metadata = read_video_metadata(path)
    start, end = alignment.video_window(metadata)
    camera = shooting_time(path, timezone)
    return {'video': str(path.resolve()), 'bytes': path.stat().st_size,
            'mtime_ns': path.stat().st_mtime_ns,
            'duration_seconds': (end - start).total_seconds(),
            'quicktime_start': start.isoformat(),
            'camera_shooting_time': camera.isoformat(),
            'studio_timestamp_adjustment_seconds': (camera - start).total_seconds(),
            'metadata': metadata}


def validate_fit(path: Path):
    fit = FitBinary(path)
    if crc16(fit.data[:fit.records_end]) != struct.unpack_from('<H', fit.data, fit.records_end)[0]:
        raise ValueError(f'Invalid FIT checksum: {path}')
    if fit.data[0] >= 14 and crc16(fit.data[:12]) != struct.unpack_from('<H', fit.data, 12)[0]:
        raise ValueError(f'Invalid FIT header checksum: {path}')
    return fit


def motion_loader(record, out):
    video = Path(record['video'])
    cache = out / f'{video.stem}_motion.npz'
    cache_meta = cache.with_suffix('.json')
    fingerprint = {k: record[k] for k in ('video', 'bytes', 'mtime_ns')}
    fingerprint['algorithm_sha256'] = hashlib.sha256(
        Path(alignment.__file__).read_bytes() +
        (Path(alignment.__file__).parent / 'optical_flow_pipeline.py').read_bytes() +
        (Path(alignment.__file__).parent / 'camera_profiles.json').read_bytes()).hexdigest()
    original_motion = alignment.optical_motion

    def cached_motion(*a, **kw):
        if cache.exists() and cache_meta.exists() and json.loads(cache_meta.read_text()) == fingerprint:
            with np.load(cache) as data:
                return data['t'], data['v']
        t, v = original_motion(*a, **kw)
        np.savez(cache, t=t, v=v)
        cache_meta.write_text(json.dumps(fingerprint, indent=2))
        return t, v

    return cached_motion


def align(args):
    video, source = args.video.resolve(), args.fit.resolve()
    record = inspect(video, args.timezone)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    analysis_fit = out / f'{video.stem}_speed.fit'
    studio_fit = out / f'{video.stem}_studio.fit'
    manifest = out / f'{video.stem}_alignment.json'
    if any(p.exists() for p in (analysis_fit, studio_fit, manifest)):
        raise FileExistsError('Outputs exist; use a new output directory to preserve provenance')
    validate_fit(source)
    cached_motion = motion_loader(record, out)
    original_find = alignment.find_clock_offset

    def checked_offset(*a, **kw):
        result = original_find(*a, **kw)
        offset, score, zero, count, boundary = result
        record.update(offset_seconds=offset, correlation=score,
                      uncorrected_correlation=zero, samples=count)
        if boundary or score < 0.2 or score - zero < 0.03:
            raise ValueError('Alignment requires review: boundary or low-confidence match')
        return result

    alignment.optical_motion = cached_motion
    alignment.find_clock_offset = checked_offset
    alignment.AUTO_OFFSET_MIN_SECONDS = -args.search_seconds
    alignment.AUTO_OFFSET_MAX_SECONDS = args.search_seconds
    clock_offset = 0.0 if args.recorded_timestamps else None
    alignment.align_video(str(video), str(source), str(analysis_fit), record['metadata'],
                          clock_offset=clock_offset)
    if args.recorded_timestamps:
        record.update(offset_seconds=0.0, alignment_method='recorded timestamps; user selected',
                      synchronization_verified=False,
                      warning='Precise optical synchronization unverified; no correction applied')
    fit = validate_fit(analysis_fit)
    delta = record['studio_timestamp_adjustment_seconds']
    if not float(delta).is_integer():
        raise ValueError('Studio clock difference must be whole seconds')
    fit.shift_timestamps(int(delta))
    fit.write(studio_fit)
    validate_fit(studio_fit)
    record.update(source_fit=str(source), analysis_fit=str(analysis_fit),
                  studio_fit=str(studio_fit), status='aligned; Studio preview/export pending',
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (source, analysis_fit, studio_fit)})
    manifest.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    inventory = sub.add_parser('inventory')
    inventory.add_argument('camera_dir', type=Path)
    inventory.add_argument('--date', required=True)
    prep = sub.add_parser('align')
    prep.add_argument('video', type=Path)
    prep.add_argument('fit', type=Path)
    prep.add_argument('--search-seconds', type=float, default=120)
    prep.add_argument('--recorded-timestamps', action='store_true',
                      help='Use recorded clocks without optical correction; mark sync unverified')
    motion = sub.add_parser('motion', help='Cache optical analysis before Garmin data is available')
    motion.add_argument('video', type=Path)
    fetch = sub.add_parser('fetch', help='Download matching original FIT with the existing Garmin client')
    fetch.add_argument('video', type=Path)
    fetch.add_argument('--token-store', type=Path, default=Path('~/.garminconnect'))
    for command in (inventory, prep, motion, fetch):
        command.add_argument('--output-dir', required=True, type=Path)
        command.add_argument('--timezone', default='America/New_York')
    args = parser.parse_args()
    if args.command == 'align':
        if args.search_seconds <= 0:
            parser.error('--search-seconds must be positive')
        align(args)
    elif args.command == 'fetch':
        print(download_matching_fit(read_video_metadata(args.video.resolve()),
              args.token_store.expanduser(), args.output_dir.resolve() / 'source'))
    elif args.command == 'motion':
        record = inspect(args.video.resolve(), args.timezone)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        t, v = motion_loader(record, args.output_dir)(
            str(args.video.resolve()), 1.0, 8, parallel_decode=True)
        print(f'Cached {len(t)} motion samples')
    else:
        day = datetime.strptime(args.date, '%Y-%m-%d').strftime('%Y%m%d')
        rows = [inspect(p, args.timezone) for p in sorted(args.camera_dir.glob(f'VID_{day}_*.mp4'))]
        if not rows:
            raise ValueError('No matching originals found')
        rows.sort(key=lambda r: r['duration_seconds'], reverse=True)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        target = args.output_dir / 'inventory.json'
        target.write_text(json.dumps(rows, indent=2))
        print(target)
        for row in rows:
            print(Path(row['video']).name, row['duration_seconds'],
                  'Studio delta', row['studio_timestamp_adjustment_seconds'])


if __name__ == '__main__':
    main()
