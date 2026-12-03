# Alex's mountain-bike video preferences

Recovered 2026-11-18 from the chat **Get adjusted FIT files for videos** and
`synced_fits/2026-11-07_15/kitsuma_edit/upload_plan.json`.

## Insta360 Studio

- Dashboard preset: **Speed**.
- Enable exactly **Route, Speed, Distance, Heart Rate**. Disable other metrics.
- Speed units: **mph**, matching the previous verified exports.
- Export **3840 × 2160**, preserve source frame rate (currently 60000/1001).
- Keep original ride audio. No added music.
- Existing verified exports use HEVC video and AAC audio. Bitrate is not a
  confirmed personal preference; inspect the current 4K Studio preset.
- Usual destination: `~/Movies`. Workspace staging is acceptable while rendering.
- Import the matching, uniquely named `_studio.fit`, then verify changing speed
  and valid HR/route at several preview positions before exporting.
- Verify the exported dimensions, duration, audio, and visible dashboard afterward.
- Night rides: when optical alignment fails, set each clip's offset by hand from
  its visible stops and restarts and export overlays as usual. Use no overlay only
  if the offsets are not obvious (2026-12-03, replacing the earlier no-overlay rule).

## Alignment and missing telemetry

Keep the original Garmin FIT unchanged. Align each original camera video with
ReFit's optical-motion correlation. Save both `_speed.fit` (QuickTime timeline,
used for analysis) and `_studio.fit` (embedded camera shooting timeline).
Determine the difference from each file's metadata; never assume a fixed hour.
The November 7/15 batch needed +3600 seconds for Studio.

Never invent telemetry across an unrecorded activity or long recording gap.
November 15 video 046 (Chestnut Mountain) had no watch recording; its apparent
speed-only repair was invalid. It was ultimately published without overlays.
That exception does not apply to Behive 047 or the connector 042.

## Edits and highlights

- Default final ride edit: combine the requested recordings in chronological
  order, remove obvious uphill sections and long stationary/waiting periods,
  and join retained sections with gentle
  **one-second video cross-dissolves and audio crossfades**. Identify candidate
  climbs from aligned elevation/speed, then check frames. Preserve slow technical
  descents. User explicitly reaffirmed this default on 2026-11-18, including
  Yellow Buck 050–053. Individual source exports are not the finished ride edit.
- Splice out stationary periods longer than four seconds within a video,
  joining the retained sections with the usual one-second video cross-dissolve
  and audio crossfade. Confirm lack of forward progress against the footage;
  retain slow technical descents and brief pauses. Trim idle starts/ends. Apply to full edits and every Short/Instagram clip. For
  fixed 30-second clips, reselect a continuous moving downhill window when needed.
  Updated 2026-11-20.
- Usual highlight score: **bivector** `|v × a|`, speed-weighted turning/lateral
  acceleration, using the existing ReFit implementation. Do not silently replace
  it with longitudinal acceleration or speed alone.
- Existing CLI reel defaults: 20-second windows, two-minute total budget, at most
  two windows per source, strongest first. Task-specific duration overrides win.
- 2026-11-18 request: two 30-second Yellow Buck Instagram clips at 720p, plus
  YouTube Shorts from Kitsuma, Behive, and Yellow Buck.
- YouTube Shorts are true full-screen verticals: crop the centre of the 16:9
  frame to 9:16 (1215×2160 from 4K) and scale to 1080×1920. Do not letterbox.
  The crop removes the Studio dashboard at the frame edges; Alex accepts that.
  Confirmed 2026-11-30 after rejecting a letterboxed Short. Per-trail Short
  count remains a task default.
- Yellow Buck 2026-11-18: user accepted recorded timestamps with no optical
  correction after night imagery produced ambiguous timing matches. Mark precise
  speed synchronization unverified; this is not a general waiver for other rides.

## YouTube

- Channel: **Alex Eftimiades**, `UCfk_C32sDbOMV5Zeh6itgIQ`.
- Title: **Trail name YYYY-MM-DD**, using ride date in America/New_York.
- Preserve the user's spelling **Behive**.
- Always start requested uploads as **Public** on Alex’s channel; do not default
  to private. Explicitly reaffirmed November 21, 2026. No repeat visibility
  confirmation unless Alex changes this preference.
- Not made for kids; category **Sports**.
- Preserve personal notes and existing description links. Include the matching
  Strava ride route link in every MTB video and Short description (confirmed
  November 23, 2026); use a concise `Ride route on Strava: URL` line.
  Exclude tutorial videos. Label a different recording on the same trail as a
  route reference and include its actual date.
- No tags or playlists by default; language and recording date fields unset.
- Standard YouTube License; embedding and subscriber notifications enabled.
- Video/audio remixing allowed.
- Comments on, Basic moderation, anyone can comment, Top sort; show likes.
- Automatic chapters, places, and concepts enabled.
- No paid promotion; ordinary editing/telemetry is not synthetic ride footage.
- Use the actual trail location when verified: Wilson Creek for the November 15
  ride, Kitsuma Peak Trailhead for Kitsuma. Do not guess a new trail's location.
- Wait for upload completion and confirm 4K processing for full-length 4K rides.
- Exporting Shorts does not itself authorize uploading them. The November 18
  request explicitly authorizes publishing the Sunday connector as
  **Unnamed off road to behive 2026-11-15**.

See `RIDE_WORKFLOW.md` for the reusable procedure.

November 19 follow-up explicitly authorizes uploading the revised Yellow Buck
full edit and all three YouTube Shorts after stationary/uphill review. Instagram
clips remain local exports.

## Batch processing

"Do the usual" means the full pipeline for every ride: align every clip to the
Garmin FIT by motion in parallel, export overlays through Insta360 Studio, splice
the final videos in parallel, and upload them to YouTube in parallel with the
conventions above. Confirmed December 3, 2026.

For new-video batches, prioritize configuring the complete Insta360 export
queue in the requested order first. Insta360 processes exports serially; start
the queue so exports can run in the background while other preparation proceeds.
As each export finishes, begin editing it immediately; as each edit finishes,
begin uploading it immediately. Run edits and uploads in parallel as files become
ready, overlapping all stages rather than waiting for a whole batch. Check disk
capacity before starting additional jobs;
remove only disposable generated intermediates when safe. Confirmed November 21, 2026.
