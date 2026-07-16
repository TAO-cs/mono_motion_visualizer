from __future__ import annotations

import argparse
import logging
import signal
import sys
from collections import deque
from pathlib import Path

import numpy as np

from .config import AppConfig, load_config, parse_roi, save_config
from .depth_backend import create_depth_backend
from .depth_temporal import DepthStabilizer, warp_array
from .exporters import CSVTimeseriesWriter, JSONLWriter, VideoWriter, write_ply
from .flow_backend import create_flow_backend
from .motion3d import Motion2DStats, Relative3DMotionStats, compute_2d_motion_stats, estimate_relative_3d_motion
from .pointcloud import CameraModel, build_point_cloud
from .utils import RollingFPS, import_optional, make_run_id, resolve_processing_size, setup_logging
from .video_source import VideoSource, resize_frame
from .visualization import Open3DViewer, colorize_speed, compose_4panel, render_25d_pointcloud, render_depth_view, resolve_panel_size


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-camera relative depth, flow, and pseudo-3D motion visualizer.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", dest="input_source")
    parser.add_argument("--output-dir")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--flow-backend", choices=["auto", "dis", "farneback", "vpi"])
    parser.add_argument("--depth-model", default=None)
    parser.add_argument("--checkpoint")
    parser.add_argument("--depth-interval", type=int)
    parser.add_argument("--roi")
    parser.add_argument("--point-step", type=int)
    parser.add_argument("--arrow-step", type=int)
    parser.add_argument("--panel-width", type=int)
    parser.add_argument("--panel-height", type=int)
    parser.add_argument("--depth-display-mode", choices=["heatmap", "gray", "texture", "overlay", "fusion"])
    parser.add_argument("--max-cloud-points", type=int)
    parser.add_argument("--focal-scale", type=float)
    parser.add_argument("--invert-depth", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--open3d", action="store_true")
    parser.add_argument("--save-ply", action="store_true")
    parser.add_argument("--no-save-ply", action="store_true")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    return parser.parse_args(argv)


def apply_args(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if args.input_source:
        config.input.source = args.input_source
    if args.output_dir:
        config.output.output_dir = args.output_dir
    if args.width is not None:
        config.input.width = args.width
    if args.height is not None:
        config.input.height = args.height
    if args.flow_backend:
        config.flow.backend = args.flow_backend
    if args.depth_model:
        config.depth.backend = args.depth_model
    if args.checkpoint:
        config.depth.checkpoint = args.checkpoint
    if args.depth_interval is not None:
        config.depth.interval = max(1, args.depth_interval)
    if args.roi:
        config.roi = args.roi
    if args.point_step is not None:
        config.pointcloud.point_step = max(1, args.point_step)
    if args.arrow_step is not None:
        config.visualization.arrow_step = max(1, args.arrow_step)
    if args.panel_width is not None:
        config.visualization.panel_width = max(2, args.panel_width)
    if args.panel_height is not None:
        config.visualization.panel_height = max(2, args.panel_height)
    if args.depth_display_mode is not None:
        config.visualization.depth_display_mode = args.depth_display_mode
    if args.max_cloud_points is not None:
        config.pointcloud.max_render_points = max(0, args.max_cloud_points)
    if args.focal_scale is not None:
        config.pointcloud.focal_scale = args.focal_scale
    if args.invert_depth:
        config.depth.invert = True
    if args.display:
        config.visualization.show_window = True
    if args.no_display:
        config.visualization.show_window = False
    if args.open3d:
        config.visualization.open3d = True
    if args.save_ply:
        config.output.save_ply = True
    if args.no_save_ply:
        config.output.save_ply = False
    if args.max_frames is not None:
        config.output.max_frames = args.max_frames
    if args.device:
        config.device = args.device
    return config


class StopFlag:
    def __init__(self) -> None:
        self.stop = False

    def request_stop(self, *_args) -> None:
        self.stop = True


def _metrics_payload(
    frame_index: int,
    timestamp_sec: float,
    motion: Motion2DStats,
    relative: Relative3DMotionStats,
    processing_fps: float,
    flow_backend: str,
) -> dict[str, object]:
    return {
        "frame": frame_index,
        "timestamp_sec": timestamp_sec,
        "mean_px_frame": motion.mean_speed,
        "median_px_frame": motion.median_speed,
        "p90_px_frame": motion.p90_speed,
        "p95_px_frame": motion.p95_speed,
        "max_clipped_px_frame": motion.max_clipped_speed,
        "main_direction_deg": motion.main_direction_deg,
        "valid_vector_ratio": motion.valid_vector_ratio,
        "relative_3d_median": relative.median_relative_speed,
        "relative_3d_p90": relative.p90_relative_speed,
        "relative_3d_valid_ratio": relative.valid_relative_ratio,
        "processing_fps": processing_fps,
        "flow_backend": flow_backend,
        "relative_note": "Relative, non-metric",
    }


def run(config: AppConfig) -> int:
    cv2 = import_optional("cv2")
    output_base = Path(config.output.output_dir)
    run_dir = output_base if output_base.name else output_base / make_run_id()
    if output_base == Path("outputs"):
        run_dir = output_base / make_run_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(run_dir / "run.log")
    logger.info("Starting mono_motion_visualizer")
    logger.info("All depth and 3D outputs are relative, non-metric. Units are pixel/frame and normalized unit/frame.")
    save_config(config, run_dir / "run_config.yaml")
    if cv2 is None:
        raise RuntimeError("OpenCV is required to run the main program. Install opencv-python or python3-opencv.")

    source = VideoSource(
        config.input.source,
        fallback_fps=config.input.fallback_fps,
        reconnect_seconds=config.input.reconnect_seconds,
        logger=logger,
    )
    flow_backend = create_flow_backend(config.flow.backend, config.flow.dis_preset, logger)
    depth_backend = create_depth_backend(
        config.depth.backend,
        checkpoint=config.depth.checkpoint,
        encoder=config.depth.encoder,
        input_size=config.depth.input_size,
        device=config.device,
        logger=logger,
    )

    stop_flag = StopFlag()
    signal.signal(signal.SIGINT, stop_flag.request_stop)
    signal.signal(signal.SIGTERM, stop_flag.request_stop)

    csv_writer: CSVTimeseriesWriter | None = None
    jsonl_writer: JSONLWriter | None = None
    writers: list[VideoWriter] = []
    open3d_viewer: Open3DViewer | None = None
    try:
        ok, first = source.read()
        if not ok or first is None:
            raise RuntimeError(f"Could not read first frame from source: {config.input.source}")
        proc_w, proc_h = resolve_processing_size(first.shape[1], first.shape[0], config.input.width, config.input.height)
        panel_size = resolve_panel_size(proc_w, proc_h, config.visualization.panel_width, config.visualization.panel_height)
        logger.info(
            "Input frame size: %dx%d; processing size: %dx%d; panel size: %dx%d",
            first.shape[1],
            first.shape[0],
            proc_w,
            proc_h,
            panel_size[0],
            panel_size[1],
        )
        fps = source.fps
        camera = CameraModel.from_size(proc_w, proc_h, config.pointcloud.focal_scale)
        roi_mask = parse_roi(config.roi, proc_w, proc_h)
        stabilizer = DepthStabilizer(
            current_weight=config.depth.current_weight,
            percentile_low=config.depth.percentile_low,
            percentile_high=config.depth.percentile_high,
            invert=config.depth.invert,
        )
        csv_writer = CSVTimeseriesWriter(run_dir / "speed_timeseries.csv")
        jsonl_writer = JSONLWriter(run_dir / "frame_metrics.jsonl")
        open3d_viewer = Open3DViewer(config.visualization.open3d, logger)

        prev_frame = resize_frame(first, (proc_w, proc_h))
        last_raw_depth: np.ndarray | None = None
        last_stable_depth: np.ndarray | None = None
        frame_index = 0
        fps_meter = RollingFPS()
        history_median: deque[float] = deque(maxlen=config.visualization.history_length)
        history_p90: deque[float] = deque(maxlen=config.visualization.history_length)

        panel_writer: VideoWriter | None = None
        depth_writer: VideoWriter | None = None
        speed_writer: VideoWriter | None = None

        while not stop_flag.stop:
            if frame_index == 0:
                curr_frame = prev_frame
                flow = np.zeros((proc_h, proc_w, 2), dtype=np.float32)
            else:
                ok, raw = source.read()
                if not ok or raw is None:
                    logger.info("End of stream or failed read at frame %d", frame_index)
                    break
                curr_frame = resize_frame(raw, (proc_w, proc_h))
                flow = flow_backend.compute(prev_frame, curr_frame)

            run_depth = frame_index == 0 or frame_index % max(1, config.depth.interval) == 0 or last_raw_depth is None
            if run_depth:
                raw_depth = depth_backend.predict(curr_frame)
                last_raw_depth = raw_depth
            else:
                try:
                    raw_depth = warp_array(last_raw_depth, flow)
                except Exception as exc:
                    logger.warning("Depth propagation failed at frame %d; using last valid depth: %s", frame_index, exc)
                    raw_depth = last_raw_depth

            stable_depth = stabilizer.update(raw_depth, flow, valid_mask=roi_mask)
            motion_stats, speed = compute_2d_motion_stats(
                flow,
                min_motion_threshold=config.flow.min_motion_threshold,
                max_motion_threshold=config.flow.max_motion_threshold,
                roi_mask=roi_mask,
            )
            if last_stable_depth is not None:
                relative_stats = estimate_relative_3d_motion(
                    flow,
                    last_stable_depth,
                    stable_depth,
                    camera,
                    point_step=config.pointcloud.point_step,
                )
            else:
                relative_stats = Relative3DMotionStats()

            processing_fps = fps_meter.tick()
            history_median.append(motion_stats.median_speed)
            history_p90.append(motion_stats.p90_speed)
            points, colors = build_point_cloud(
                curr_frame,
                np.clip(stable_depth, 0.0, 1.0),
                camera,
                point_step=config.pointcloud.point_step,
                color_mode=config.pointcloud.color_mode,
                speed=speed,
                depth_near=config.pointcloud.depth_near,
                depth_far=config.pointcloud.depth_far,
            )
            cloud_view = render_25d_pointcloud(
                points,
                colors,
                panel_size,
                frame_index,
                max_points=config.pointcloud.max_render_points,
            )
            if open3d_viewer is not None and not open3d_viewer.update(points, colors):
                logger.info("Open3D window requested stop.")
                stop_flag.stop = True

            panel = compose_4panel(
                curr_frame,
                flow,
                np.clip(stable_depth, 0.0, 1.0),
                speed,
                cloud_view,
                motion_stats,
                relative_stats,
                frame_index,
                fps,
                processing_fps,
                flow_backend.name,
                config.visualization.arrow_step,
                history_median,
                history_p90,
                panel_size=panel_size,
                depth_display_mode=config.visualization.depth_display_mode,
            )
            depth_video_frame = render_depth_view(
                np.clip(stable_depth, 0.0, 1.0),
                curr_frame,
                mode=config.visualization.depth_display_mode,
                speed=speed,
            )
            speed_video_frame = colorize_speed(speed, max(motion_stats.p95_speed, 1.0))

            if panel_writer is None:
                panel_writer = VideoWriter(run_dir / "visualization_4panel.mp4", fps, (panel.shape[1], panel.shape[0]))
                depth_writer = VideoWriter(run_dir / "depth_video.mp4", fps, (proc_w, proc_h))
                speed_writer = VideoWriter(run_dir / "flow_speed_video.mp4", fps, (proc_w, proc_h))
                writers.extend([panel_writer, depth_writer, speed_writer])
            panel_writer.write(panel)
            depth_writer.write(depth_video_frame)
            speed_writer.write(speed_video_frame)

            timestamp_sec = frame_index / fps if fps > 0 else 0.0
            payload = _metrics_payload(frame_index, timestamp_sec, motion_stats, relative_stats, processing_fps, flow_backend.name)
            csv_writer.write(payload)
            jsonl_writer.write(payload)

            if config.output.save_ply and frame_index % max(1, config.pointcloud.save_interval) == 0:
                write_ply(run_dir / "pointcloud" / f"frame_{frame_index:06d}.ply", points, colors)

            if config.visualization.show_window:
                cv2.imshow("mono_motion_visualizer", panel)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    logger.info("Display requested stop.")
                    break

            last_stable_depth = stable_depth
            prev_frame = curr_frame
            frame_index += 1
            if config.output.max_frames is not None and frame_index >= config.output.max_frames:
                break

        logger.info("Processed %d frames. Outputs written to %s", frame_index, run_dir)
        return 0
    finally:
        source.release()
        if csv_writer is not None:
            csv_writer.close()
        if jsonl_writer is not None:
            jsonl_writer.close()
        for writer in writers:
            writer.close()
        if open3d_viewer is not None:
            open3d_viewer.close()
        if cv2 is not None:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        config = apply_args(load_config(args.config), args)
        return run(config)
    except KeyboardInterrupt:
        logging.getLogger("mono_motion_visualizer").info("Interrupted by user.")
        return 130
    except Exception as exc:
        logging.getLogger("mono_motion_visualizer").error("%s", exc)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
