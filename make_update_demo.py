#!/usr/bin/env python3
"""Create short 720p explainers for spherical flow and bivector highlights."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from refit.optical_flow_pipeline import (
    calculate_flow,
    flow_divergence,
    grayscale_frame,
    resize_frame,
    roi_values,
    spherical_divergence,
    spherical_flow,
)


WIDTH, HEIGHT, FPS = 1280, 720, 30
BG = (22, 22, 24)
WHITE = (245, 245, 245)
MUTED = (175, 180, 188)
CYAN = (235, 190, 60)
ORANGE = (60, 155, 245)


def writer(path: Path, fps=FPS):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
    if not out.isOpened():
        raise RuntimeError(f"could not create {path}")
    return out


def text(frame, value, point, scale=.7, color=WHITE, thickness=2):
    cv2.putText(frame, value, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv2.LINE_AA)


def arrow(frame, start, vector, color, scale=1.0, thickness=2):
    end = tuple(np.rint(np.asarray(start) + scale * np.asarray(vector)).astype(int))
    cv2.arrowedLine(frame, start, end, color, thickness, cv2.LINE_AA, tipLength=.25)


def rotation_animation(path: Path, seconds=8):
    """Contrast rectilinear pixel displacement with divergence-free sphere flow."""
    out = writer(path)
    focal = 270.0
    xs = np.linspace(-1.0, 1.0, 11)
    ys = np.linspace(-.62, .62, 7)
    points = np.array([(x, y, 1.0) for y in ys for x in xs], dtype=float)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    for index in range(round(seconds * FPS)):
        phase = index / FPS
        yaw = .22 * np.sin(2 * np.pi * phase / 3.2)
        delta = .035 * np.cos(2 * np.pi * phase / 3.2)
        frame = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        text(frame, "Camera rotation: pixel motion is not forward motion", (34, 48), 1.0)
        text(frame, "RECTILINEAR IMAGE", (95, 105), .65, MUTED)
        text(frame, "VIEWING SPHERE", (805, 105), .65, MUTED)

        def project(angle):
            c, s = np.cos(angle), np.sin(angle)
            rotated = points @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]).T
            return np.column_stack((320 + focal * rotated[:, 0] / rotated[:, 2],
                                    365 + focal * rotated[:, 1] / rotated[:, 2]))
        first, second = project(yaw), project(yaw + delta)
        cv2.rectangle(frame, (34, 125), (606, 650), (55, 57, 62), 2)
        for p, q in zip(first, second):
            if 45 < p[0] < 595 and 140 < p[1] < 635:
                cv2.circle(frame, tuple(np.rint(p).astype(int)), 3, WHITE, -1, cv2.LINE_AA)
                arrow(frame, tuple(np.rint(p).astype(int)), (q - p) * 4, ORANGE)

        center, radius = np.array([945, 380]), 245
        cv2.circle(frame, tuple(center), radius, (80, 84, 92), 2, cv2.LINE_AA)
        for longitude in np.linspace(-1.1, 1.1, 7):
            x = int(center[0] + radius * np.sin(longitude))
            cv2.ellipse(frame, (x, center[1]),
                        (max(3, int(radius * .16 * np.cos(longitude))), radius),
                        0, 90, 270, (65, 68, 75), 1, cv2.LINE_AA)
        for latitude in np.linspace(-.7, .7, 5):
            y = int(center[1] + radius * np.sin(latitude))
            cv2.ellipse(frame, (center[0], y),
                        (int(radius * np.cos(latitude)), max(2, int(radius * .12))),
                        0, 0, 360, (65, 68, 75), 1, cv2.LINE_AA)
        for latitude in np.linspace(-.55, .55, 5):
            for longitude in np.linspace(-.8, .8, 7):
                p = center + radius * np.array([np.sin(longitude) * np.cos(latitude),
                                                np.sin(latitude)])
                tangent = np.array([np.cos(longitude), 0.0]) * np.sign(delta)
                arrow(frame, tuple(np.rint(p).astype(int)), tangent * 18, CYAN, thickness=2)
        text(frame, "patches slide; their area stays constant", (755, 662), .62, WHITE)
        text(frame, "surface divergence ≈ 0", (825, 700), .72, CYAN)
        out.write(frame)
    out.release()


def signed_heatmap(values, ceiling):
    normalized = np.clip(values / ceiling, -1, 1)
    result = np.zeros((*values.shape, 3), dtype=np.uint8)
    positive = np.maximum(normalized, 0)[..., None]
    negative = np.maximum(-normalized, 0)[..., None]
    neutral = 42 * (1 - np.abs(normalized))[..., None]
    result[:] = neutral
    result[..., 2:3] += (positive * 210).astype(np.uint8)
    result[..., 1:2] += (positive * 85).astype(np.uint8)
    result[..., 0:1] += (negative * 220).astype(np.uint8)
    result[..., 1:2] += (negative * 100).astype(np.uint8)
    return result


def insta360_overlay_mask(shape):
    """Mask static Studio speed/heart-rate graphics, padded for flow support."""
    height, width = shape[:2]
    mask = np.ones((height, width), dtype=bool)
    # Coordinates are fractions so the exclusions follow the analysis resize.
    exclusions = (
        (0.0, .30, .245, .72),   # speed, units, and surrounding decoration
        (.765, .31, 1.0, .72),   # heart rate, units, and radial decoration
        (0.0, .68, .355, 1.0),   # trail trace and date/time graphics
    )
    for left, top, right, bottom in exclusions:
        mask[int(top * height):int(bottom * height),
             int(left * width):int(right * width)] = False
    return mask


def masked_roi_values(values, mask):
    """Return ROI samples after removing known composited-overlay pixels."""
    return roi_values(values)[roi_values(mask)]


def spherical_arrow_field(flow):
    """Express tangent flow as longitude/latitude displacement for display."""
    rays, tangent = spherical_flow(flow)
    advanced = rays + tangent
    advanced /= np.linalg.norm(advanced, axis=2, keepdims=True)
    longitude = np.arctan2(rays[..., 0], rays[..., 2])
    next_longitude = np.arctan2(advanced[..., 0], advanced[..., 2])
    delta_longitude = np.angle(np.exp(1j * (next_longitude - longitude)))
    delta_latitude = np.arcsin(np.clip(advanced[..., 1], -1, 1)) - np.arcsin(
        np.clip(rays[..., 1], -1, 1)
    )
    horizontal_fov = np.deg2rad(120.0)
    vertical_fov = 2 * np.arctan(np.tan(horizontal_fov / 2) * flow.shape[0] / flow.shape[1])
    return np.dstack((
        delta_longitude * flow.shape[1] / horizontal_fov,
        delta_latitude * flow.shape[0] / vertical_fov,
    )).astype(np.float32)


def flow_comparison(video: Path, path: Path, start=111.0, duration=17.0, sample_fps=10):
    """Render actual Farneback arrows beside spherical surface divergence."""
    cap = cv2.VideoCapture(str(video))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    observations = []
    for moment in np.arange(start, start + duration, 1 / sample_fps):
        frame_number = round(moment * source_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, first = cap.read(); ok2, second = cap.read()
        if not (ok and ok2):
            break
        first = grayscale_frame(resize_frame(first))
        second = grayscale_frame(resize_frame(second))
        flow = calculate_flow(first, second)
        divergence = spherical_divergence(flow)
        observations.append((moment, second, flow, divergence))
    cap.release()
    overlay_mask = insta360_overlay_mask(observations[0][3].shape)
    ceiling = max(np.percentile(np.abs(np.concatenate([
        masked_roi_values(item[3], overlay_mask) for item in observations
    ])), 99), 1e-5)
    out = writer(path, sample_fps)
    for moment, gray, flow, divergence in observations:
        base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        left = cv2.resize(base, (640, 360))
        sphere_arrows = spherical_arrow_field(flow)
        for y in range(18, 360, 30):
            for x in range(18, 640, 30):
                vector = sphere_arrows[y, x]
                arrow(left, (x, y), vector, WHITE, scale=7, thickness=4)
                arrow(left, (x, y), vector, CYAN, scale=7, thickness=2)
        display_divergence = np.where(overlay_mask, divergence, 0)
        right_heat = signed_heatmap(display_divergence, ceiling)
        right_heat = cv2.resize(right_heat, (640, 360))
        right_base = cv2.resize(base, (640, 360))
        right = cv2.addWeighted(right_base, .35, right_heat, .75, 0)
        canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        canvas[115:475, :640] = left
        canvas[115:475, 640:] = right
        text(canvas, "SPHERICAL PROJECTION (FLOW)", (105, 78), .7, WHITE)
        text(canvas, "DIVERGENCE (SCENE EXPANSION)", (730, 78), .7, WHITE)
        cv2.line(canvas, (640, 105), (640, 490), (120,120,125), 2)
        projected_value = float(np.median(roi_values(np.linalg.norm(sphere_arrows, axis=2))))
        sphere_value = float(np.median(masked_roi_values(divergence, overlay_mask)))
        text(canvas, f"projected motion  {projected_value:5.2f}/frame", (135, 530), .72, CYAN)
        text(canvas, f"spreading apart  {sphere_value:+.4f}/frame", (745, 530), .72, CYAN)
        text(canvas, "The bike is stopped, but the camera turns", (355, 608), .82, WHITE)
        text(canvas, "The arrows move together, so divergence stays near zero.", (285, 662), .72, MUTED)
        text(canvas, f"source  {int(moment//60):02}:{moment%60:04.1f}", (1030, 704), .48, MUTED, 1)
        out.write(canvas)
    out.release()


def divergence_comparison(video: Path, path: Path, start=111.0, duration=17.0,
                          sample_fps=10):
    """Compare planar and spherical divergence with one shared color scale."""
    cap = cv2.VideoCapture(str(video))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    observations = []
    for moment in np.arange(start, start + duration, 1 / sample_fps):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(moment * source_fps))
        ok, first = cap.read(); ok2, second = cap.read()
        if not (ok and ok2):
            break
        first = grayscale_frame(resize_frame(first))
        second = grayscale_frame(resize_frame(second))
        flow = calculate_flow(first, second)
        observations.append((moment, second, flow_divergence(flow),
                             spherical_divergence(flow)))
    cap.release()
    if not observations:
        raise RuntimeError(f"no frames read from {video}")
    ceiling = max(np.percentile(np.abs(np.concatenate([
        roi_values(values).ravel()
        for item in observations for values in item[2:]
    ])), 99), 1e-5)
    out = writer(path, sample_fps)
    for moment, gray, planar, spherical in observations:
        base = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (640, 360))
        panels = []
        for values in (planar, spherical):
            heat = cv2.resize(signed_heatmap(values, ceiling), (640, 360))
            panels.append(cv2.addWeighted(base, .35, heat, .75, 0))
        canvas = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        canvas[115:475, :640], canvas[115:475, 640:] = panels
        text(canvas, "WITHOUT SPHERICAL PROJECTION", (105, 78), .68, WHITE)
        text(canvas, "WITH SPHERICAL PROJECTION", (750, 78), .68, WHITE)
        cv2.line(canvas, (640, 105), (640, 490), (120, 120, 125), 2)
        planar_value = float(np.median(roi_values(planar)))
        spherical_value = float(np.median(roi_values(spherical)))
        text(canvas, f"divergence  {planar_value:+.4f}/frame", (155, 530), .72, CYAN)
        text(canvas, f"divergence  {spherical_value:+.4f}/frame", (795, 530), .72, CYAN)
        text(canvas, "The bike is stopped, but the camera turns", (355, 608), .82, WHITE)
        text(canvas, "Same flow, same color scale — only the geometry changes.",
             (265, 662), .72, MUTED)
        text(canvas, f"source  {int(moment//60):02}:{moment%60:04.1f}",
             (1030, 704), .48, MUTED, 1)
        out.write(canvas)
    out.release()


def bivector_animation(path: Path, seconds=12):
    """Animate cross-product area for a fast turn and a vertical impact."""
    out = writer(path)
    for index in range(round(seconds * FPS)):
        t = index / FPS
        frame = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        text(frame, "Bivector intensity", (38, 56), 1.05)
        text(frame, "|v × a| = speed × acceleration perpendicular to travel", (38, 98), .7, MUTED)
        if t < seconds / 2:
            u = t / (seconds / 2)
            text(frame, "FAST TURN", (970, 56), .72, CYAN)
            center, radius = np.array([630, 620]), 390
            angles = np.linspace(-2.65, -0.5, 160)
            trail = np.column_stack((center[0] + radius*np.cos(angles), center[1] + radius*np.sin(angles)))
            cv2.polylines(frame, [trail.astype(np.int32)], False, (90,94,102), 8, cv2.LINE_AA)
            angle = -2.55 + 1.9 * min(max(u,0),1)
            p = center + radius*np.array([np.cos(angle),np.sin(angle)])
            tangent = np.array([-np.sin(angle),np.cos(angle)])
            inward = -np.array([np.cos(angle),np.sin(angle)])
            cv2.circle(frame, tuple(p.astype(int)), 13, WHITE, -1, cv2.LINE_AA)
            arrow(frame, tuple(p.astype(int)), tangent*150, ORANGE, thickness=5)
            arrow(frame, tuple(p.astype(int)), inward*115, CYAN, thickness=5)
            text(frame, "v", tuple((p+tangent*170).astype(int)), .9, ORANGE)
            text(frame, "a(perp)", tuple((p+inward*140).astype(int)), .75, CYAN)
            area = abs(np.cross(np.r_[tangent*150,0], np.r_[inward*115,0])[2])
            pulse = .72 + .18*np.sin(2*np.pi*u*2)**2
            overlay=frame.copy()
            polygon=np.array([p,p+tangent*150,p+tangent*150+inward*115,p+inward*115],np.int32)
            cv2.fillPoly(overlay,[polygon],ORANGE); cv2.addWeighted(overlay,.18*pulse,frame,1-.18*pulse,0,frame)
            text(frame, "high speed + hard direction change → large area", (300, 685), .72, WHITE)
        else:
            u = (t-seconds/2)/(seconds/2)
            text(frame, "ROCK LANDING", (955, 56), .72, CYAN)
            ground_y=570
            cv2.line(frame,(80,ground_y),(1200,ground_y),(90,94,102),8,cv2.LINE_AA)
            for x in range(100,1200,120):
                cv2.circle(frame,(x,ground_y),18,(70,74,82),-1)
            x=170+850*u
            arc=175*np.sin(np.pi*min(u/.72,1)) if u<.72 else 0
            y=ground_y-45-arc
            cv2.circle(frame,(int(x),int(y)),18,WHITE,-1,cv2.LINE_AA)
            v=np.array([145.,0.]); a=np.array([0.,130. if u>.66 else 75.])
            arrow(frame,(int(x),int(y)),v,ORANGE,thickness=5)
            arrow(frame,(int(x),int(y)),a,CYAN,thickness=5)
            text(frame,"v",(int(x+155),int(y-8)),.9,ORANGE)
            text(frame,"a(perp)",(int(x-12),int(y+155)),.75,CYAN)
            overlay=frame.copy(); poly=np.array([[x,y],[x+v[0],y],[x+v[0],y+a[1]],[x,y+a[1]]],np.int32)
            cv2.fillPoly(overlay,[poly],CYAN); cv2.addWeighted(overlay,.16,frame,.84,0,frame)
            text(frame,"camera IMU supplies the vertical impact",(355,685),.72,WHITE)
        out.write(frame)
    out.release()


def transcode_and_join(parts: list[Path], output: Path):
    with tempfile.TemporaryDirectory(prefix="refit-demo-") as directory:
        temporary = Path(directory)
        normalized=[]
        for i,part in enumerate(parts):
            target=temporary/f"{i:02}.mp4"
            subprocess.run(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y",
                            "-i",str(part),"-c:v","libx264","-preset","veryfast","-crf","20",
                            "-pix_fmt","yuv420p","-an",str(target)],check=True)
            normalized.append(target)
        listing=temporary/"parts.txt"
        listing.write_text("".join(f"file '{item}'\n" for item in normalized))
        subprocess.run(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y",
                        "-f","concat","-safe","0","-i",str(listing),"-c","copy",
                        "-movflags","+faststart",str(output)],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--start",type=float,default=111.0)
    parser.add_argument("--duration",type=float,default=17.0)
    parser.add_argument("--output-dir",type=Path,default=Path("demo_exports"))
    parser.add_argument("--divergence-only", action="store_true",
                        help="export only planar vs spherical divergence")
    parser.add_argument("--flow-only", action="store_true",
                        help="export only spherical arrows vs divergence")
    args=parser.parse_args(); out=args.output_dir
    if args.divergence_only:
        target = out/"log_scene_divergence_without_vs_with_spherical_720p.mp4"
        divergence_comparison(args.video, target, start=args.start, duration=args.duration)
        print(f"Wrote {target}")
        return
    if args.flow_only:
        target = out/"02_log_hoist_flow_split_720p.mp4"
        flow_comparison(args.video, target, start=args.start, duration=args.duration)
        print(f"Wrote {target}")
        return
    rotation=out/"01_spherical_rotation_720p.mp4"
    comparison=out/"02_log_hoist_flow_split_720p.mp4"
    bivector=out/"03_bivector_intensity_720p.mp4"
    rotation_animation(rotation)
    flow_comparison(args.video,comparison,start=args.start,duration=args.duration)
    bivector_animation(bivector)
    transcode_and_join([rotation,comparison,bivector],out/"updates_demo_rough_cut_720p.mp4")
    for item in (rotation,comparison,bivector,out/"updates_demo_rough_cut_720p.mp4"):
        print(f"Wrote {item}")


if __name__ == "__main__":
    main()
