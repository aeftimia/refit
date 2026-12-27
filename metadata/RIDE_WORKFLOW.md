# Repeatable ride export workflow

Read `VIDEO_PREFERENCES.md` first. Resolve “today” using the user's timezone,
not a camera filename or the execution host's date.

1. Inventory camera originals with `scripts/prepare_ride.py inventory`, specifying
   the ride date. It records duration, source metadata, and Studio clock delta.
   Rank durations; confirm discrepancies between “longest” and named descents.
2. Prefer the existing Garmin CLI downloader with its saved login:
   `scripts/prepare_ride.py fetch VIDEO --output-dir DIRECTORY`. It matches the
   overlapping activity and preserves the original FIT under `DIRECTORY/source`.
   If saved authentication needs renewal, let the user authenticate interactively
   or use Export Original in an authorized Chrome session. Preserve the ZIP/FIT.
   Do not put credentials in metadata. A denied route is not permission to evade
   access controls; follow the user's authorized alternative.
   If Garmin reports HTTP 429, stop login retries. Use Export Original from an
   existing authorized session; sync the watch first if today's ride is absent.
   An empty activity query after failed logins does not prove no ride exists.
3. Run `scripts/prepare_ride.py align VIDEO FIT --output-dir DIRECTORY` for each
   selected original. This caches the motion analysis, exports separate analysis
   and Studio sidecars, validates CRCs, and records offset/correlation/provenance.
   Align clips in parallel, two processes at a time on the 16 GB Mac (each runs up
   to four full-resolution decoders). Reuse cached motion on reruns.
   Compare offsets across a ride and inspect timer start/stop events. A short
   clip or dark footage may produce spurious high correlation against unrelated
   Garmin intervals. Reject offsets that map visible movement into watch pauses.
   `--recorded-timestamps` is an explicit fallback that records sync as unverified;
   use it only when the user accepts that limitation.
4. In Studio, import that original and its `_studio.fit`; enable the four metrics
   and Speed preset from `VIDEO_PREFERENCES.md`. Queue each clip as soon as its Studio FIT is ready. Reopen the clip if switches stop
   responding. A distinctly named FIT avoids Studio reusing an old imported copy.
5. Verify moving telemetry in preview; export 4K at source fps to Movies or a
   staging folder. Keep the camera connected until all source-dependent work ends.
   For requested no-overlay exports without other Studio edits, lossless FFmpeg
   remux can retain original 4K video/audio. Clearly record it as a remux rather
   than a Studio render; do not claim Studio-only processing was applied.
6. Remove obvious uphill sections and long stationary/waiting periods from the
   chronological ride edit, joining retained sections with one-second video/audio
   fades. Splice out internal stationary periods longer than four seconds, confirmed
   using actual footage; low Garmin speed alone must not remove technical descending. Apply
   this review to every highlight as well, reselecting continuous moving downhill
   windows to preserve requested fixed durations.
   Validate final files with ffprobe and sample frames before publishing. For
   highlights from Studio exports, compare their recording timestamp with the
   sidecar timeline. Never align a concatenated edit by its render creation date;
   score original sections and map selected intervals through its edit list.
7. Select highlights with the existing ReFit bivector implementation. Store exact
   source, time interval, score, and render settings in a manifest. Render exact
   frame boundaries when duration must be 30 seconds; stream copy is approximate.
8. Give Alex local links to the rendered Shorts for review. Wait for his approval
   before uploading any Short, including a revised cut. Continue publishing full
   rides independently using the saved YouTube conventions.
   Start each edit as its overlay export finishes and upload each verified final
   video as it becomes ready. Run independent edits and uploads in parallel.
   Record returned URL, title, source, and actual processing/publication status.
   Match each MTB video/Short to the Strava ride by local recording date and
   trail/location evidence. Append the route link to the description, preserving
   existing notes. Include relevant split recordings and verify the saved links.
   Record unmatched cases without guessing or changing Strava privacy settings.
9. Leave a run manifest distinguishing completed files from blocked/pending work.
   Never claim an export or upload completed just because it was queued.

Example (from repository root):

```sh
PYTHONPATH=src venv/bin/python scripts/prepare_ride.py inventory \
  /Volumes/Untitled/DCIM/Camera01 --date 2026-11-18 \
  --output-dir synced_fits/2026-11-18
PYTHONPATH=src venv/bin/python scripts/prepare_ride.py fetch \
  /Volumes/Untitled/DCIM/Camera01/VID_20261118_194404_053.mp4 \
  --output-dir synced_fits/2026-11-18
PYTHONPATH=src venv/bin/python scripts/prepare_ride.py align \
  /Volumes/Untitled/DCIM/Camera01/VID_20261118_194404_053.mp4 \
  /path/to/original-activity.fit --output-dir synced_fits/2026-11-18
```

The preparation script intentionally does not automate Studio or publication;
those steps use the connected app/browser and require observed verification.
