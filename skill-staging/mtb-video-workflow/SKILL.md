---
name: mtb-video-workflow
description: Prepare Alex's mountain-bike videos with Garmin FIT alignment, Insta360 Studio Speed overlays, downhill edits, acceleration-weighted highlights, and established YouTube metadata. Aligns Garmin FITs to motion, exports overlays through Insta360 Studio, splices final videos, and uploads to YouTube, each stage in parallel and started as soon as its input is ready. Use for this local ride-video workflow and its saved preferences.
---

# Mountain-bike video workflow

The working project is `/Users/aeftimia/gpx-correction`. Use its existing Python
environment and ReFit code. Read
[`metadata/VIDEO_PREFERENCES.md`](/Users/aeftimia/gpx-correction/metadata/VIDEO_PREFERENCES.md)
for Alex's confirmed overlay, export, naming, and publishing settings. Read
[`metadata/RIDE_WORKFLOW.md`](/Users/aeftimia/gpx-correction/metadata/RIDE_WORKFLOW.md)
for the operational sequence. These are maintained source files; update them when
Alex changes a preference instead of requiring another chat-history search.

## Default pipeline: "do the usual"

Unless Alex says otherwise, run every stage for every ride and overlap the stages
(confirmed December 3, 2026). Night rides often defeat optical alignment; set
their offsets by hand as described under "Night rides", then continue as usual.

1. Fetch the Garmin FIT, and align every clip to it by optical motion, with clips
   in parallel: two `prepare_ride.py align` processes at a time on the 16 GB Mac,
   since each runs up to four full-resolution decoders.
2. Export every clip with its Speed overlay through Insta360 Studio. Queue each
   clip as soon as its `_studio.fit` exists, and keep the queue running.
   Review footage and write the cut list while alignment and exports run.
3. Splice each final video with `scripts/render_edit.py RUN TITLE`, one process
   per title in parallel, as soon as that title's exports are complete.
4. Upload each video to YouTube with the saved conventions as soon as it is
   rendered and checked, with uploads running in parallel.

Do not skip alignment or overlays to save time. Take trail names and spelling
from the Strava ride's segments.

## Garmin retrieval and token refresh

Prefer the project's Garmin downloader over opening a browser. Run from the
project root, substituting an actual original video and run directory:

```sh
PYTHONPATH=src venv/bin/python scripts/prepare_ride.py fetch \
  /Volumes/Untitled/DCIM/Camera01/VIDEO.mp4 \
  --output-dir synced_fits/YYYY-MM-DD
```

This selects the activity overlapping the video's QuickTime timestamps and saves
the original FIT under the run's `source/` directory. It uses saved authentication
in `~/.garminconnect`. A browser sign-in alone does not refresh those CLI tokens.
If it reports authorization required in a sandboxed call, first check whether
network or token-store write restrictions caused the error; retry through the
normal sandbox escalation mechanism when appropriate. A command succeeding in
the user's Terminal without prompts is evidence that the saved login is valid.
If genuine authorization renewal is needed, give the user this same command to
run in their own interactive Terminal. It prompts for email, a hidden password, and MFA
if necessary; the installed Garmin client persists refreshed tokens. Do not ask
for passwords in chat or put credentials/tokens in run metadata. After the user
finishes, check the source directory and reuse the downloaded FIT.

If CLI authentication fails, use Garmin Export Original through an authorized
browser session or a user-downloaded FIT/ZIP. Stop repeated attempts on rate
limits or an access denial; do not change access paths to evade a denied action.
On Garmin HTTP 429, do not keep retrying logins. Ask the user to export today's
ride from their existing Garmin Connect session (gear/menu → Export Original)
into Downloads. If the ride is absent, have them sync the watch. An empty activity
query after login attempts is not evidence that no ride was recorded; inspect
authentication state, synchronization, and timestamp interpretation separately.
The lower-level `refit-garmin --metadata-json` expects inline JSON **array text**,
not a filename; prefer the preparation helper to avoid that interface trap.

## Alignment and Studio export

For new-video batches, prioritize configuring the complete Insta360 export
queue in the requested order first. Insta360 processes exports serially; start
the queue so exports can run in the background while other preparation proceeds.
As each export finishes, begin editing it immediately; as each edit finishes,
begin uploading it immediately. Run edits and uploads in parallel as files become
ready, overlapping all stages rather than waiting for a whole batch. Check disk
capacity before starting additional jobs;
remove only disposable generated intermediates when safe. Confirmed November 21, 2026.

Inventory with `prepare_ride.py inventory CAMERA_DIR --date YYYY-MM-DD
--output-dir RUN`. Reconcile duration ranking with the user's requested clip
numbers. Camera filenames may not be reliable local wall-clock times.

`prepare_ride.py motion VIDEO --output-dir RUN` caches optical-motion analysis
while waiting for Garmin data. `prepare_ride.py align VIDEO ORIGINAL_FIT
--output-dir RUN` reuses that cache and writes two distinct sidecars:

- `_speed.fit`: analysis/QuickTime timeline.
- `_studio.fit`: embedded camera shooting-time timeline, for Studio import.

The helper records correlation, offset, hashes, and clock delta, and validates FIT
checksums. It refuses existing outputs and low-confidence/boundary matches. Keep
the Garmin original. Do not hard-code the one-hour Studio correction: November
7/15 needed +3600 seconds, while November 18 needed zero.

Night footage and short clips can give misleading correlation maxima. Compare
offsets across the ride and the FIT timer events; do not map moving footage into
paused watch intervals. If the user accepts nominal clock alignment, use
`align ... --recorded-timestamps` and retain its unverified-sync warning, as
Alex chose for Yellow Buck November 18.

### Night rides

Optical alignment failed on the December 2, 2026 night ride, giving confident but
wrong offsets. When it fails, do not change the alignment code to force a match:

1. Find each clip's visible stops and restarts in 1 s contact sheets from the LRV
   proxies, and compare them with the watch speed at those times. Clips are
   independent: give each its own offset, since camera and watch drift.
2. The watch reads zero slightly before a full stop and lags on setting off, so
   take the value between the stop and restart differences (good to about 1 s).
3. Write the FIT with the existing option, offset being Garmin minus camera
   seconds: `python -m refit.video_speed_fit --video CLIP --fit SOURCE --output
   CLIP_speed.fit --clock-offset=-6.0`. Apply the clip's Studio clock delta for
   `_studio.fit`, and record the offset and events in its alignment JSON.
4. Check an exported stop against the overlay speed. If no offset is obvious,
   splice the camera originals without an overlay and report that.

Operate Studio through the available computer-use tool. Apply **Speed**, with
only route, speed, distance, and HR; mph; 3840×2160; source fps and original audio.
Reopen a clip if dashboard switches become unresponsive. Use a uniquely named
Studio sidecar to avoid retained old imports. Check changing telemetry at several
preview positions and check exported frames/dimensions/audio before calling it
complete. Do not invent watch data: November 15 clip 046 had no watch recording
and its apparent speed repair was invalid.

## Downhill edits and highlights

For the final ride edit, combine requested source recordings in chronological
order, remove obvious uphill sections and long stationary/waiting periods, and use **one-second gentle video
cross-dissolves and audio crossfades** between retained sections. This is Alex's
explicit default, reaffirmed for Yellow Buck 050–053 on November 18. Use aligned
elevation/speed to propose cuts, then inspect frames; retain slow technical
descents. Splice out stationary periods longer than four seconds in the middle of a
video, joining retained riding sections with the usual one-second video
cross-dissolve and audio crossfade (confirmed November 20, 2026). Confirm actual
lack of forward progress in the footage; low speed alone is not a stop,
especially with unverified synchronization. Trim
idle starts/ends and waiting within clips; preserve brief riding pauses and slow
technical maneuvers. Apply this review to full edits and all Shorts/Instagram
clips before uploading. Prefer a continuous moving downhill window for fixed
30-second highlights; reselect it if stops or climbs intrude.
Individual source exports are intermediate files, not a substitute for
the combined downhill edit. Standalone highlight clips do not need a transition
unless multiple sections are joined.

Use ReFit's **bivector** score `|v × a|` for the usual high-acceleration × velocity
highlights. It is not speed-only ranking or `|v||a|`. Score actual recorded
intervals and exclude recording gaps. Match exported video metadata to the proper
FIT timeline; Studio-only clock shifts must not leak into analysis. For edited
compilations, map through the edit plan rather than render creation timestamps.

Follow requested clip length/resolution/count. Use exact-frame encoding for fixed
30-second clips; stream copy lands on nearby keyframes. Make YouTube Shorts true
1080×1920 verticals by centre-cropping the sides; never letterbox, even though the
crop drops the dashboard (confirmed November 30, 2026). Select windows with
the ReFit highlight CLIs, list them in the run's `clips.json`, and render both formats
in parallel with `scripts/render_clips.py RUN`. A request to export
Shorts is not an instruction to publish them.

## Publication and handoff

Alex explicitly confirmed on November 21, 2026: requested YouTube uploads should
always start as **Public** on his Alex Eftimiades channel. Select Public during
the initial upload flow and publish when ready; do not default to private or
request visibility confirmation again unless Alex changes this instruction.
This applies to videos he requests uploading, not unsolicited uploads.

Use the user's requested browser and saved metadata conventions. Upload only
requested files, record their URLs and actual visibility/processing status, and
verify 4K processing for full-length 4K rides. Continue local work if a browser or
app permission blocks another step, and report the specific blocker.

Keep per-run inventory, source FITs, alignment manifests, cut lists, commands, and
validation together under `synced_fits/DATE/`. Usual final destination is Movies;
workspace staging avoids overwriting existing exports. Respect available disk
space and do not eject the camera until source-dependent exports finish.

## Strava route links

For requested MTB ride YouTube uploads, including Shorts, add the matching Strava
activity/route link to each video description so viewers can find the route
(confirmed November 23, 2026). Preserve existing personal notes and links; append
a concise `Ride route on Strava: URL` line without duplicating an existing link.
Use Alex's signed-in Strava account; Google sign-in is authorized when needed.
Match the recording date in America/New_York and confirm the location/trail or
segments. Search Ride and E-Mountain Bike Ride as well as Mountain Bike Ride.
For watch restarts or compilations, include each relevant activity and label
parts clearly. A full activity can include climbs and trails beyond the video;
label it as the ride route rather than an exact video track. Never guess a match
from upload date alone; report unmatched videos. Preserve Strava privacy settings.
Tutorial videos are excluded unless Alex requests otherwise. If the exact activity
is missing but a verified ride on the same trail exists, clearly label it as a
route reference with its actual ride date rather than implying it is the recording.
Record the YouTube-to-Strava mapping and verify the saved description.
