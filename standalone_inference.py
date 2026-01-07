#!/usr/bin/env python3
"""
YOLOv11 Object Detection with OpenVINO - Standalone Script
Exported from cells 19-22 of yolov11-object-detection notebook

MULTISTREAM SUPPORT:
This script now supports processing multiple video streams simultaneously using
a producer-consumer pattern adapted from the AUO repository multistream architecture.

Usage:
    # Single stream mode (original)
    python3 standalone_inference.py

    # Multistream mode
    USE_MULTISTREAM=true python3 standalone_inference.py

Environment Variables:
    MODEL_NAME        - YOLO model variant (default: yolo11n)
                       Options: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x,
                                yolov8n, yolov8s, yolov8m, yolov8l, yolov8x

    USE_QUANTIZED     - Use INT8 quantized model (default: false)
                       Options: true, false, 1, 0, yes, no

    MODEL_PATH        - Path to OpenVINO model XML file (default: auto-generated)
                       Example: yolo11n_openvino_model/yolo11n.xml

    DEVICE            - OpenVINO device for inference (default: AUTO)
                       Options: CPU, AUTO, GPU

    USE_WEBCAM        - Use webcam instead of video file (default: false)
                       Options: true, false, 1, 0, yes, no

    VIDEO_SOURCE      - Path to video file or webcam ID (default: people.mp4)
                       Examples: people.mp4, /path/to/video.mp4, 0, 1

    VIDEO_URL         - URL to download video if not found (default: OpenVINO sample)

    USE_POPUP         - Display in popup window vs save frames (default: true)
                       Options: true, false, 1, 0, yes, no

    FLIP_VIDEO        - Flip video horizontally (default: false)
                       Options: true, false, 1, 0, yes, no

    VIDEO_WIDTH       - Target width for video scaling (default: original size)
                       Example: 1280

    USE_RTSP          - Enable RTSP/RTMP streaming input/output (default: false)
                       Options: true, false, 1, 0, yes, no
    RTSP_INPUT        - RTSP/RTMP input URL (default: rtsp://10.101.8.102:8554/mystream)
    RTSP_OUTPUT       - RTSP/RTMP output URL (default: rtsp://10.101.8.102:8554/output)
    RTSP_TRANSPORT    - RTSP transport protocol (default: tcp)

    USE_MULTISTREAM   - Enable multistream processing (default: false)
                       Options: true, false, 1, 0, yes, no

    STREAM_CONFIG_FILE - Path to JSON config file for streams (default: stream_config.json)
                       Example: my_streams.json

    BATCH_SIZE        - Batch size for inference (default: 1)
                       Note: Currently processes all streams together

    MULTISTREAM_OUTPUT_TEMPLATE - Output URL template for per-stream publishing (RTSP/RTMP)
                       Example: rtmp://127.0.0.1:1935/live/{stream_id}
    MULTISTREAM_OUTPUT_FPS - Output FPS for stream encoders (default: 30)
    MULTISTREAM_OUTPUT_CODEC - Override output codec (default: auto per protocol)
    MULTISTREAM_OUTPUT_BITRATE - Output bitrate (default: 2M)
    MULTISTREAM_OUTPUT_PRESET - Encoder preset (default: ultrafast)
    MULTISTREAM_OUTPUT_GOP - GOP size (default: 60)
    MULTISTREAM_OUTPUT_PROFILE - Encoder profile (e.g., main, high, main10)

    USE_HWACCEL       - Enable VAAPI decode path (default: true)
    VAAPI_DEVICE      - VAAPI render device path (default: /dev/dri/renderD129)
    VAAPI_OUTPUT_FORMAT - VAAPI decode output (default: nv12; set to vaapi to keep hw surfaces)
    DECODE_SCALE_WIDTH - Downscale FFmpeg decode output to this width (default: auto for multistream)
                       Example: 640
    FIRST_FRAME_TIMEOUT_SEC - Timeout in seconds for first decoded frame
                       (default: 30s for multistream, 10s otherwise)

Examples:
    # Run with default settings (single stream)
    python3 standalone_inference.py

    # Use quantized model on CPU
    USE_QUANTIZED=true DEVICE=CPU python3 standalone_inference.py

    # Use webcam with specific model
    USE_WEBCAM=true MODEL_NAME=yolo11s python3 standalone_inference.py

    # Process custom video file
    VIDEO_SOURCE=/path/to/my_video.mp4 python3 standalone_inference.py

    # Resize to 1280 width and flip video
    VIDEO_WIDTH=1280 FLIP_VIDEO=true python3 standalone_inference.py

    # Save frames instead of popup (useful for remote servers)
    USE_POPUP=false python3 standalone_inference.py

    # Multistream mode with custom config
    USE_MULTISTREAM=true STREAM_CONFIG_FILE=my_streams.json python3 standalone_inference.py

    # Multistream with popup display
    USE_MULTISTREAM=true USE_POPUP=true python3 standalone_inference.py

    # Multistream with RTMP output per stream (mediamtx)
    USE_MULTISTREAM=true STREAM_CONFIG_FILE=stream_config_rtmp32.json \
        MULTISTREAM_OUTPUT_TEMPLATE=rtmp://127.0.0.1:1935/live/{stream_id} \
        python3 standalone_inference.py

    # Validate VAAPI decode path with sample clip before running detection
    RUN_HWACCEL_TEST=true HWACCEL_TEST_VIDEO=/home/qct/jacky/GNR-D_MediaIP_Rel_123/sample_input_files/vintage_car_1920x1080_24p_4_0_1920x1080p_71frames.264 python3 standalone_inference.py

    # Raw ffmpeg VAAPI test (mirrors RUN_HWACCEL_TEST)
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:$LD_LIBRARY_PATH conda run -n openvino /usr/bin/ffmpeg -v verbose -y -hwaccel vaapi -hwaccel_device /dev/dri/renderD129 -hwaccel_output_format vaapi -i /home/qct/jacky/GNR-D_MediaIP_Rel_123/sample_input_files/vintage_car_1920x1080_24p_4_0_1920x1080p_71frames.264 -f null -

Multistream Configuration File Format (JSON):
    {
        "streams": [
            {
                "stream_id": "camera1",
                "url": "rtsp://10.101.8.102:8554/stream1",
                "sequence": 0,
                "name": "Front Camera",
                "enabled": true,
                "rtsp_transport": "tcp",
                "flip": false,
                "output_url": "rtmp://127.0.0.1:1935/live/camera1"
            },
            {
                "stream_id": "video1",
                "url": "people.mp4",
                "sequence": 1,
                "name": "Video File",
                "enabled": true
            }
        ]
    }

Architecture:
    The multistream implementation follows the AUO repository pattern:
    - Producer-Consumer Pattern: Separate threads for each stream capture
    - Thread-Safe Queues: Per-stream blocking queues for frame buffering
    - Synchronous Frame Collection: Collects one frame from each active stream
    - Batch Processing: Processes all collected frames together
    - Graceful Error Handling: Automatic stream reconnection and error recovery
"""

import collections
import csv
import time
import cv2
import numpy as np
from pathlib import Path
import sys
import os
import requests
import subprocess
import json
import logging
import threading
import openvino.runtime as ov
from threading import Thread, Lock
from queue import Queue, Empty, Full
from typing import Union, Optional, List, Dict, Any
from functools import lru_cache
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT_DIR = Path(__file__).resolve().parent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Multistream Components - Adapted from AUO Repository Pattern
# ============================================================================

@dataclass
class VideoFrame:
    """
    Encapsulates frame data with stream metadata and detection results.
    Adapted from AUO's VideoFrame class.
    """
    stream_id: str
    sequence: int
    frame: np.ndarray
    timestamp: float = field(default_factory=time.time)
    detections: Optional[Any] = None

    def get_width(self) -> int:
        return self.frame.shape[1]

    def get_height(self) -> int:
        return self.frame.shape[0]

    def get_id(self) -> str:
        return self.stream_id

    def get_seq(self) -> int:
        return self.sequence

    def set_detections(self, detections: Any):
        self.detections = detections

    def get_detections(self) -> Any:
        return self.detections


@dataclass
class StreamConfig:
    """Configuration for a single video stream"""
    stream_id: str
    url: str
    sequence: int
    name: str = ""
    enabled: bool = True
    rtsp_transport: str = "tcp"
    flip: bool = False
    vaapi_device: Optional[str] = None
    output_url: Optional[str] = None


class StreamInfo:
    """
    Holds individual stream metadata and state.
    Adapted from AUO's stream_Info structure.
    """
    def __init__(self, config: StreamConfig):
        self.config = config
        self.stream_id = config.stream_id
        self.sequence = config.sequence
        self.url = config.url
        self.vaapi_device = config.vaapi_device
        self.is_connected = False
        self.frame_queue: Queue = Queue(maxsize=100)  # Bounded queue
        self.player = None
        self.thread = None
        self.running = False
        self.frame_count = 0
        self.error_count = 0
        self.last_frame_time = None


def is_ffmpeg_stream(source: Union[str, int]) -> bool:
    """Return True when the source should be decoded via FFmpeg (RTSP/RTMP)."""
    if isinstance(source, str):
        lowered = source.lower()
        return lowered.startswith(("rtsp://", "rtmp://", "rtmps://"))
    return False


class StreamCapture:
    """
    Manages multiple video streams with parallel decoding.
    Adapted from AUO's StreamCapture class.

    Key features:
    - One thread per stream for parallel decoding
    - Per-stream blocking queues for frame buffering
    - Automatic reconnection on stream failure
    - Thread-safe stream management
    """

    def __init__(self, max_queue_size: int = 100):
        self.streams: Dict[str, StreamInfo] = {}
        self.max_queue_size = max_queue_size
        self.running = False
        self.lock = Lock()

    def add_stream(self, config: StreamConfig):
        """Add a stream to be managed"""
        with self.lock:
            if config.stream_id in self.streams:
                logger.warning(f"Stream {config.stream_id} already exists, skipping")
                return

            stream_info = StreamInfo(config)
            self.streams[config.stream_id] = stream_info
            logger.info(f"Added stream: {config.stream_id} ({config.url})")

    def init(self) -> bool:
        """
        Initialize all streams in parallel.
        Adapted from AUO's parallel initialization using async/futures.
        """
        if not self.streams:
            logger.error("No streams to initialize")
            return False

        logger.info(f"Initializing {len(self.streams)} streams in parallel...")

        with ThreadPoolExecutor(max_workers=len(self.streams)) as executor:
            futures = {
                executor.submit(self._init_stream, stream_info): stream_info
                for stream_info in self.streams.values()
            }

            results = []
            for future in as_completed(futures):
                stream_info = futures[future]
                try:
                    success = future.result()
                    results.append(success)
                    if success:
                        logger.info(f"Stream {stream_info.stream_id} initialized successfully")
                    else:
                        logger.error(f"Stream {stream_info.stream_id} initialization failed")
                except Exception as e:
                    logger.error(f"Exception initializing stream {stream_info.stream_id}: {e}")
                    results.append(False)

        # Return True if at least one stream initialized successfully
        return any(results)

    def _init_stream(self, stream_info: StreamInfo) -> bool:
        """Initialize a single stream"""
        try:
            # Create appropriate player based on source type
            if is_ffmpeg_stream(stream_info.url):
                stream_info.player = FFmpegVideoPlayer(
                    source=stream_info.url,
                    flip=stream_info.config.flip,
                    fps=0 if LOW_LATENCY_DECODE else 30,
                    rtsp_transport=stream_info.config.rtsp_transport,
                    use_hwaccel=USE_HWACCEL,
                    hwaccel_device=stream_info.config.vaapi_device or VAAPI_DEVICE
                )
            else:
                # For files or webcam
                source = int(stream_info.url) if stream_info.url.isdigit() else stream_info.url
                stream_info.player = VideoPlayer(
                    source=source,
                    flip=stream_info.config.flip,
                    fps=0 if LOW_LATENCY_DECODE else 30
                )

            stream_info.player.start()
            stream_info.is_connected = True
            return True

        except Exception as e:
            logger.error(f"Failed to initialize stream {stream_info.stream_id}: {e}")
            stream_info.is_connected = False
            return False

    def start_stream_threads(self):
        """
        Start capture thread for each stream.
        Adapted from AUO's StartStreamThread.
        """
        self.running = True

        for stream_info in self.streams.values():
            if stream_info.is_connected:
                stream_info.running = True
                stream_info.thread = Thread(
                    target=self._capture_stream,
                    args=(stream_info,),
                    daemon=True,
                    name=f"Stream-{stream_info.stream_id}"
                )
                stream_info.thread.start()
                logger.info(f"Started capture thread for stream {stream_info.stream_id}")

    def _capture_stream(self, stream_info: StreamInfo):
        """
        Capture frames from a single stream and push to queue.
        Adapted from AUO's CaptureStream thread function.
        """
        logger.info(f"Capture thread started for {stream_info.stream_id}")

        while self.running and stream_info.running:
            try:
                if not stream_info.is_connected:
                    break

                # Get frame from player
                frame = stream_info.player.next()

                if frame is None:
                    logger.warning(f"Stream {stream_info.stream_id} ended or disconnected")
                    stream_info.is_connected = False
                    break

                # Create VideoFrame with metadata
                video_frame = VideoFrame(
                    stream_id=stream_info.stream_id,
                    sequence=stream_info.sequence,
                    frame=frame.copy(),
                    timestamp=time.time()
                )

                # Put frame in queue (non-blocking with timeout)
                try:
                    # If queue is full, drop oldest frame
                    if stream_info.frame_queue.full():
                        try:
                            stream_info.frame_queue.get_nowait()
                            logger.debug(f"Dropped frame from {stream_info.stream_id} (queue full)")
                        except Empty:
                            pass

                    stream_info.frame_queue.put(video_frame, timeout=0.1)
                    stream_info.frame_count += 1
                    stream_info.last_frame_time = time.time()

                except Full:
                    logger.debug(f"Queue full for stream {stream_info.stream_id}, dropping frame")

            except Exception as e:
                logger.error(f"Error capturing from stream {stream_info.stream_id}: {e}")
                stream_info.error_count += 1
                if stream_info.error_count > 10:
                    logger.error(f"Too many errors for stream {stream_info.stream_id}, stopping")
                    stream_info.is_connected = False
                    break
                time.sleep(0.1)

        logger.info(f"Capture thread stopped for {stream_info.stream_id}")

    def get_connected_streams(self) -> int:
        """Get count of connected streams"""
        with self.lock:
            return sum(1 for s in self.streams.values() if s.is_connected)

    def collect_frames(self, timeout: float = 1.0) -> List[VideoFrame]:
        """
        Collect one frame from each active stream (synchronous collection).
        Adapted from AUO's frame collection in inference_thread.

        This implements the synchronous frame collection pattern where
        we wait for one frame from each stream before proceeding.
        """
        frames = []

        for stream_info in self.streams.values():
            if not stream_info.is_connected:
                continue

            try:
                # Blocking read with timeout
                video_frame = stream_info.frame_queue.get(timeout=timeout)
                frames.append(video_frame)

            except Empty:
                logger.warning(f"Timeout waiting for frame from stream {stream_info.stream_id}")
                # Continue without this stream's frame
                continue

        return frames

    def stop(self):
        """Stop all streams and threads"""
        logger.info("Stopping all streams...")
        self.running = False

        # Stop all stream threads
        for stream_info in self.streams.values():
            stream_info.running = False
            if stream_info.thread is not None:
                stream_info.thread.join(timeout=2)

            # Stop player
            if stream_info.player is not None:
                try:
                    stream_info.player.stop()
                except Exception as e:
                    logger.error(f"Error stopping player for {stream_info.stream_id}: {e}")

        logger.info("All streams stopped")

    def get_stream_info(self) -> List[Dict[str, Any]]:
        """Get information about all streams"""
        info = []
        for stream_info in self.streams.values():
            last_decode_ms = None
            avg_decode_ms = None
            if stream_info.player and hasattr(stream_info.player, "get_decode_latency_stats"):
                last_decode_ms, avg_decode_ms = stream_info.player.get_decode_latency_stats()

            info.append({
                'stream_id': stream_info.stream_id,
                'sequence': stream_info.sequence,
                'url': stream_info.url,
                'is_connected': stream_info.is_connected,
                'vaapi_device': stream_info.config.vaapi_device or VAAPI_DEVICE,
                'frame_count': stream_info.frame_count,
                'error_count': stream_info.error_count,
                'queue_size': stream_info.frame_queue.qsize(),
                'decode_last_ms': last_decode_ms,
                'decode_avg_ms': avg_decode_ms,
            })
        return info


def resolve_model_path(path_value: Optional[str], default_relative: str) -> Path:
    """Resolve MODEL_PATH so the script works no matter where it is launched."""
    if path_value:
        candidate = Path(path_value)
        if not candidate.is_absolute():
            candidate = (SCRIPT_DIR / candidate).resolve()
        return candidate
    return (SCRIPT_DIR / default_relative).resolve()

# ============================================================================
# CONFIGURATION - Modify these paths and settings as needed
# Environment variables take precedence over default values
# ============================================================================

# Model configuration
MODEL_NAME = os.getenv("MODEL_NAME", "yolo11n")  # Options: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x

# Check if user wants quantized model
USE_QUANTIZED = os.getenv("USE_QUANTIZED", "false").lower() in ("true", "1", "yes")
model_path_env = os.getenv("MODEL_PATH")
if USE_QUANTIZED:
    MODEL_PATH = resolve_model_path(model_path_env, f"{MODEL_NAME}_openvino_model_int8/{MODEL_NAME}.xml")
else:
    MODEL_PATH = resolve_model_path(model_path_env, f"{MODEL_NAME}_openvino_model/{MODEL_NAME}.xml")

# Device configuration
DEVICE = os.getenv("DEVICE", "AUTO")  # Options: CPU, AUTO, GPU (if available)

# Video source configuration
USE_WEBCAM = os.getenv("USE_WEBCAM", "false").lower() in ("true", "1", "yes")
VIDEO_SOURCE = 0 if USE_WEBCAM else os.getenv("VIDEO_SOURCE", "people.mp4")
VIDEO_URL = os.getenv("VIDEO_URL", "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/video/people.mp4")

# Display configuration
USE_POPUP = os.getenv("USE_POPUP", "true").lower() in ("true", "1", "yes")
FLIP_VIDEO = os.getenv("FLIP_VIDEO", "false").lower() in ("true", "1", "yes")
VIDEO_WIDTH_STR = os.getenv("VIDEO_WIDTH", "")
VIDEO_WIDTH = int(VIDEO_WIDTH_STR) if VIDEO_WIDTH_STR.isdigit() else None

# RTSP/RTMP configuration
USE_RTSP = os.getenv("USE_RTSP", "false").lower() in ("true", "1", "yes")
RTSP_INPUT = os.getenv("RTSP_INPUT", "rtsp://10.101.8.102:8554/mystream")
RTSP_OUTPUT = os.getenv("RTSP_OUTPUT", "rtsp://10.101.8.102:8554/output")
RTSP_TRANSPORT = os.getenv("RTSP_TRANSPORT", "tcp")  # tcp or udp
# Hardware acceleration for FFmpeg decode
USE_HWACCEL = os.getenv("USE_HWACCEL", "true").lower() in ("true", "1", "yes")
USE_FFMPEG_FOR_FILE = os.getenv("USE_FFMPEG_FOR_FILE", "true").lower() in ("true", "1", "yes")
VAAPI_DEVICE = os.getenv("VAAPI_DEVICE", "/dev/dri/renderD129")
# Default to system-memory NV12 frames to avoid VAAPI hwdownload issues on some drivers.
VAAPI_OUTPUT_FORMAT = os.getenv("VAAPI_OUTPUT_FORMAT", "nv12").lower()
# Optional VAAPI smoke test command (mirrors provided ffmpeg CLI)
RUN_HWACCEL_TEST = os.getenv("RUN_HWACCEL_TEST", "false").lower() in ("true", "1", "yes")
HWACCEL_TEST_VIDEO = os.getenv(
    "HWACCEL_TEST_VIDEO",
    "/home/qct/jacky/GNR-D_MediaIP_Rel_123/sample_input_files/vintage_car_1920x1080_24p_4_0_1920x1080p_71frames.264",
)
FFMPEG_CONDA_ENV = os.getenv("FFMPEG_CONDA_ENV", "openvino")
FFMPEG_BINARY_PATH = os.getenv("FFMPEG_BINARY_PATH", "/usr/bin/ffmpeg")
FFMPEG_LD_LIBRARY_PATH = os.getenv("FFMPEG_LD_LIBRARY_PATH", "/usr/local/lib:/usr/local/lib64")

# Multistream configuration
USE_MULTISTREAM = os.getenv("USE_MULTISTREAM", "false").lower() in ("true", "1", "yes")
STREAM_CONFIG_FILE = os.getenv("STREAM_CONFIG_FILE", "stream_config.json")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1"))  # Batch size for inference
# Number of parallel inference workers (best-effort to mimic benchmark_app multi-IR scheduling)
INFER_WORKERS = max(1, int(os.getenv("INFER_WORKERS", "4")))
# Optional OpenVINO runtime overrides
OV_PERFORMANCE_HINT_ENV = os.getenv("OV_PERFORMANCE_HINT")
OV_NUM_STREAMS_ENV = os.getenv("OV_NUM_STREAMS")
OV_INFERENCE_NUM_THREADS_ENV = os.getenv("OV_INFERENCE_NUM_THREADS")
OV_PERF_HINT_NUM_REQUESTS_ENV = os.getenv("OV_PERFORMANCE_HINT_NUM_REQUESTS")
# Disable saving annotated frames to disk (helps avoid I/O bottleneck during perf runs)
SAVE_FRAMES = os.getenv("SAVE_FRAMES", "false").lower() in ("true", "1", "yes")
# Optional batch inference across streams to reduce Python overhead
BATCH_INFER = os.getenv("BATCH_INFER", "true").lower() in ("true", "1", "yes")
# Optional lightweight stage profiling (decode/resize/infer/plot)
PROFILE_LATENCY = os.getenv("PROFILE_LATENCY", "false").lower() in ("true", "1", "yes")

# Optional multistream output settings (RTSP/RTMP publish of annotated frames)
MULTISTREAM_OUTPUT_TEMPLATE = os.getenv("MULTISTREAM_OUTPUT_TEMPLATE", "")
MULTISTREAM_OUTPUT_CODEC = os.getenv("MULTISTREAM_OUTPUT_CODEC") or None
MULTISTREAM_OUTPUT_PRESET = os.getenv("MULTISTREAM_OUTPUT_PRESET") or None
MULTISTREAM_OUTPUT_BITRATE = os.getenv("MULTISTREAM_OUTPUT_BITRATE") or None
MULTISTREAM_OUTPUT_PROFILE = os.getenv("MULTISTREAM_OUTPUT_PROFILE") or None
MULTISTREAM_OUTPUT_GOP_ENV = os.getenv("MULTISTREAM_OUTPUT_GOP")
MULTISTREAM_OUTPUT_FPS_ENV = os.getenv("MULTISTREAM_OUTPUT_FPS")
try:
    MULTISTREAM_OUTPUT_GOP = int(MULTISTREAM_OUTPUT_GOP_ENV) if MULTISTREAM_OUTPUT_GOP_ENV else None
except ValueError:
    MULTISTREAM_OUTPUT_GOP = None
try:
    MULTISTREAM_OUTPUT_FPS = float(MULTISTREAM_OUTPUT_FPS_ENV) if MULTISTREAM_OUTPUT_FPS_ENV else None
except ValueError:
    MULTISTREAM_OUTPUT_FPS = None

# Optional pure throughput mode (align with benchmark_app)
THROUGHPUT_MODE = os.getenv("THROUGHPUT_MODE", "false").lower() in ("true", "1", "yes")
THROUGHPUT_DURATION = float(os.getenv("THROUGHPUT_DURATION", "15"))
THROUGHPUT_NUM_REQUESTS = os.getenv("THROUGHPUT_NUM_REQUESTS")
THROUGHPUT_INPUT_SIZE = int(os.getenv("THROUGHPUT_INPUT_SIZE", "640"))
# Multistream throughput-only fast path (no plotting/post-processing)
MULTISTREAM_THROUGHPUT = os.getenv("MULTISTREAM_THROUGHPUT", "false").lower() in ("true", "1", "yes")
MULTISTREAM_INPUT_SIZE = int(os.getenv("MULTISTREAM_INPUT_SIZE", "640"))
# Optional low-latency decode tweaks (defaults on for multistream throughput runs)
LOW_LATENCY_DECODE = os.getenv(
    "LOW_LATENCY_DECODE",
    "true" if MULTISTREAM_THROUGHPUT else "false",
).lower() in ("true", "1", "yes")
# Optional FFmpeg decode downscale to reduce raw frame bandwidth.
DECODE_SCALE_WIDTH_ENV = os.getenv("DECODE_SCALE_WIDTH")
if DECODE_SCALE_WIDTH_ENV is None:
    DECODE_SCALE_WIDTH = MULTISTREAM_INPUT_SIZE if USE_MULTISTREAM else None
else:
    try:
        DECODE_SCALE_WIDTH = int(DECODE_SCALE_WIDTH_ENV)
    except ValueError:
        DECODE_SCALE_WIDTH = None
    if DECODE_SCALE_WIDTH is not None and DECODE_SCALE_WIDTH <= 0:
        DECODE_SCALE_WIDTH = None
# Timeout (seconds) waiting for the first frame from a stream.
FIRST_FRAME_TIMEOUT_ENV = os.getenv("FIRST_FRAME_TIMEOUT_SEC")
if FIRST_FRAME_TIMEOUT_ENV is None:
    FIRST_FRAME_TIMEOUT = 30.0 if USE_MULTISTREAM else 10.0
else:
    try:
        FIRST_FRAME_TIMEOUT = float(FIRST_FRAME_TIMEOUT_ENV)
    except ValueError:
        FIRST_FRAME_TIMEOUT = 10.0
if FIRST_FRAME_TIMEOUT <= 0:
    FIRST_FRAME_TIMEOUT = 10.0

# ============================================================================
# FFmpeg Helpers
# ============================================================================

@lru_cache(maxsize=16)
def ffmpeg_has_encoder(encoder_name: str) -> bool:
    """Return True when FFmpeg reports the requested encoder."""
    try:
        result = subprocess.run(
            [FFMPEG_BINARY_PATH, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        return encoder_name in (result.stdout or "")
    except Exception:
        return False

# ============================================================================
# VideoPlayer Class (from notebook_utils)
# ============================================================================

class VideoPlayer:
    """
    Custom video player to fulfill FPS requirements.
    """

    def __init__(self, source: Union[str, int], flip: bool = False, fps: Optional[float] = None,
                 skip_first_frames: int = 0):
        """
        :param source: Video source, can be a file path or webcam ID
        :param flip: Flip source horizontally
        :param fps: Target FPS, if not specified, uses source FPS
        :param skip_first_frames: Skip first N frames
        """
        self.source = source
        self.flip = flip
        self.fps = fps
        self.skip_first_frames = skip_first_frames
        self.cap = None
        self.frame = None
        self.running = False
        self.thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def start(self):
        """Start video player"""
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")

        # Skip first frames if needed
        for _ in range(self.skip_first_frames):
            self.cap.read()

        # Set FPS
        if self.fps is None:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)

        self.running = True
        self.thread = Thread(target=self._update, daemon=True)
        self.thread.start()

        # Wait for first frame to be available
        timeout = FIRST_FRAME_TIMEOUT
        start_time = time.time()
        while self.frame is None and (time.time() - start_time) < timeout:
            time.sleep(0.01)

    def _update(self):
        """Update frames in background thread"""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.running = False
                self.frame = None
                break

            if self.flip:
                frame = cv2.flip(frame, 1)

            self.frame = frame
            time.sleep(1 / self.fps if self.fps > 0 else 0)

    def next(self):
        """Get next frame"""
        return self.frame

    def stop(self):
        """Stop video player"""
        self.running = False
        if self.thread is not None:
            self.thread.join()
        if self.cap is not None:
            self.cap.release()
        self.frame = None


class FFmpegVideoPlayer:
    """
    FFmpeg-based video player for RTSP/RTMP streams and other sources.
    Replaces OpenCV's VideoCapture with FFmpeg subprocess for better network stream support.
    """

    def __init__(self, source: Union[str, int], flip: bool = False, fps: Optional[float] = None,
                 skip_first_frames: int = 0, rtsp_transport: str = "tcp",
                 use_hwaccel: bool = False, hwaccel_device: str = "/dev/dri/renderD129",
                 hwaccel_output_format: str = VAAPI_OUTPUT_FORMAT,
                 decode_scale_width: Optional[int] = None):
        """
        :param source: Video source (RTSP/RTMP URL, file path, or webcam ID)
        :param flip: Flip source horizontally
        :param fps: Target FPS, if not specified, uses 30 FPS default
        :param skip_first_frames: Skip first N frames
        :param rtsp_transport: RTSP transport protocol ('tcp' or 'udp') for RTSP inputs
        :param use_hwaccel: Use VAAPI hardware acceleration for decode if available
        :param hwaccel_device: VAAPI render device path
        :param hwaccel_output_format: Output format for VAAPI decode (e.g., 'nv12' or 'vaapi')
        """
        self.source = source
        self.flip = flip
        self.fps = fps if fps is not None else 30
        self.skip_first_frames = skip_first_frames
        self.rtsp_transport = rtsp_transport
        self.use_hwaccel = use_hwaccel
        self.hwaccel_device = hwaccel_device
        self.hwaccel_output_format = hwaccel_output_format.lower()
        self.decode_scale_width = decode_scale_width
        if self.decode_scale_width is None:
            self.decode_scale_width = DECODE_SCALE_WIDTH
        self.process = None
        self.frame = None
        self.running = False
        self.thread = None
        self.width = None
        self.height = None
        self.frame_size = None
        self.decode_latencies = collections.deque(maxlen=200)
        self.last_decode_ms: Optional[float] = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def _is_rtsp(self) -> bool:
        return isinstance(self.source, str) and str(self.source).lower().startswith("rtsp://")

    def _is_rtmp(self) -> bool:
        if not isinstance(self.source, str):
            return False
        src = str(self.source).lower()
        return src.startswith(("rtmp://", "rtmps://"))

    def _get_video_info(self):
        """Probe video to get width, height, and FPS"""
        try:
            # Use ffprobe to get video information
            cmd = [
                'ffprobe',
                '-v', 'error',
                '-select_streams', 'v:0',
                '-show_entries', 'stream=width,height,r_frame_rate',
                '-of', 'csv=p=0',
            ]

            # Add RTSP transport option if source is RTSP
            if self._is_rtsp():
                cmd.extend(['-rtsp_transport', self.rtsp_transport])
                print(f"Probing RTSP stream: {self.source}")
            elif self._is_rtmp():
                print(f"Probing RTMP stream: {self.source}")

            cmd.append(str(self.source))

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                parts = result.stdout.strip().split(',')
                if len(parts) >= 2:
                    self.width = int(parts[0])
                    self.height = int(parts[1])
                    if len(parts) >= 3 and self.fps is None:
                        # Parse fraction FPS (e.g., "30/1")
                        fps_str = parts[2]
                        if '/' in fps_str:
                            num, den = fps_str.split('/')
                            self.fps = float(num) / float(den)
                        else:
                            self.fps = float(fps_str)

                    print(f"Stream info: {self.width}x{self.height} @ {self.fps:.2f} FPS")
                    return True
            else:
                print(f"Error probing stream: {result.stderr}")

        except Exception as e:
            print(f"Exception while probing video: {e}")

        # Fallback to defaults if probe fails
        print("Warning: Using default stream parameters (1920x1080 @ 30 FPS)")
        if self.width is None:
            self.width = 1920
            self.height = 1080
        if self.fps is None:
            self.fps = 30

        return False

    def start(self):
        """Start FFmpeg video player"""
        attempts = [self.use_hwaccel, False] if self.use_hwaccel else [False]
        last_error = None

        for attempt_hwaccel in attempts:
            try:
                self._launch_decoder(use_hwaccel=attempt_hwaccel)
                # Persist the mode actually used (useful when we fall back)
                self.use_hwaccel = attempt_hwaccel
                return
            except RuntimeError as exc:
                last_error = exc
                if attempt_hwaccel and self.use_hwaccel:
                    print(f"Hardware decode failed for {self.source}, retrying without VAAPI. Error: {exc}")
                    self.stop()
                    continue
                raise

        if last_error:
            raise last_error

    def _launch_decoder(self, use_hwaccel: bool):
        """Start FFmpeg process and wait for the first frame."""
        self.frame = None

        # Get video information
        self._get_video_info()
        scale_filter = None
        if self.decode_scale_width and self.width and self.height:
            if self.width > self.decode_scale_width:
                target_w = self.decode_scale_width
                target_h = int(self.height * target_w / self.width)
                target_h = max(2, target_h - (target_h % 2))
                print(f"Scaling decode output to {target_w}x{target_h}")
                self.width = target_w
                self.height = target_h
                scale_filter = f"scale={target_w}:-2"
        self.frame_size = self.width * self.height * 3  # BGR24 = 3 bytes per pixel
        self.decode_latencies.clear()
        self.last_decode_ms = None

        # Build FFmpeg command
        cmd = ['ffmpeg', '-loglevel', 'error']
        if LOW_LATENCY_DECODE:
            # Minimize internal buffering to lower end-to-end latency
            cmd.extend([
                '-fflags', 'nobuffer',
                '-probesize', '32',
                '-analyzeduration', '0',
            ])
        if use_hwaccel:
            cmd.extend([
                '-hwaccel', 'vaapi',
                '-hwaccel_device', self.hwaccel_device,
                '-hwaccel_output_format', self.hwaccel_output_format,
            ])

        # Input options
        if self._is_rtsp():
            cmd.extend([
                '-rtsp_transport', self.rtsp_transport,
                '-i', str(self.source),
            ])
        else:
            # For files or other sources
            if isinstance(self.source, int):
                # Webcam
                cmd.extend(['-i', f'/dev/video{self.source}'])
            else:
                cmd.extend(['-i', str(self.source)])

        vf_filters = []
        # Only download when VAAPI surfaces are requested; NV12 output keeps frames in system memory already.
        if use_hwaccel and self.hwaccel_output_format == "vaapi":
            vf_filters.append('hwdownload,format=nv12')
        if scale_filter:
            vf_filters.append(scale_filter)
        if vf_filters:
            cmd.extend(['-vf', ','.join(vf_filters)])

        # Output options: raw BGR24 frames
        cmd.extend([
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-an',  # No audio
            'pipe:1'  # Output to stdout
        ])

        print(f"Starting FFmpeg decoder...")
        print(f"Command: {' '.join(cmd)}")

        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self.frame_size * 10
            )
            print("FFmpeg decoder started successfully")
        except Exception as e:
            raise RuntimeError(f"Cannot start FFmpeg for source: {self.source}. Error: {e}")

        # Skip first frames if needed
        for _ in range(self.skip_first_frames):
            raw_frame = self.process.stdout.read(self.frame_size)
            if len(raw_frame) != self.frame_size:
                break

        self.running = True
        self.thread = Thread(target=self._update, daemon=True)
        self.thread.start()

        # Wait for first frame to be available
        timeout = FIRST_FRAME_TIMEOUT
        start_time = time.time()
        while self.frame is None and (time.time() - start_time) < timeout:
            if self.process and self.process.poll() is not None:
                break
            time.sleep(0.01)

        if self.frame is None:
            stderr_msg = ""
            if self.process and self.process.poll() is not None and self.process.stderr:
                try:
                    stderr_msg = self.process.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    stderr_msg = ""
            self.stop()
            err_suffix = f" FFmpeg stderr: {stderr_msg}" if stderr_msg else ""
            raise RuntimeError(f"Timeout waiting for first frame from: {self.source}.{err_suffix}")

    def _update(self):
        """Update frames in background thread"""
        while self.running:
            try:
                # Read raw frame data
                t_start = time.time()
                raw_frame = self.process.stdout.read(self.frame_size)
                t_end = time.time()

                if len(raw_frame) != self.frame_size:
                    if len(raw_frame) > 0:
                        print(f"Incomplete frame: expected {self.frame_size}, got {len(raw_frame)}")
                    else:
                        print("End of stream")
                    self.running = False
                    self.frame = None
                    break

                # Track decode/read latency in milliseconds
                self.last_decode_ms = (t_end - t_start) * 1000
                self.decode_latencies.append(self.last_decode_ms)

                # Convert raw bytes to numpy array
                frame = np.frombuffer(raw_frame, dtype=np.uint8)
                frame = frame.reshape((self.height, self.width, 3))

                if self.flip:
                    frame = cv2.flip(frame, 1)

                self.frame = frame

                # Control frame rate
                time.sleep(1 / self.fps if self.fps > 0 else 0)

            except Exception as e:
                print(f"Error reading frame: {e}")
                self.running = False
                break

    def next(self):
        """Get next frame"""
        return self.frame

    def get_decode_latency_stats(self):
        """Return (last_ms, avg_ms) decode/read latency for frames."""
        if not self.decode_latencies:
            return None, None
        last_ms = self.decode_latencies[-1]
        avg_ms = sum(self.decode_latencies) / len(self.decode_latencies)
        return last_ms, avg_ms

    def stop(self):
        """Stop FFmpeg video player"""
        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=2)

        if self.process is not None:
            try:
                self.process.stdout.close()
                self.process.stderr.close()
                self.process.terminate()

                # Wait for process to terminate
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            except Exception as e:
                print(f"Error stopping decoder: {e}")
        self.frame = None


class FFmpegStreamEncoder:
    """
    FFmpeg-based stream encoder for RTSP/RTMP outputs.
    Encodes processed frames and streams them to a streaming server.
    """

    def __init__(self, output_url: str, width: int, height: int, fps: float = 30,
                 codec: Optional[str] = None, preset: Optional[str] = 'ultrafast',
                 bitrate: str = '2M', gop: int = 60, profile: Optional[str] = None,
                 vaapi_device: Optional[str] = None):
        """
        :param output_url: Output RTSP/RTMP URL
        :param width: Frame width
        :param height: Frame height
        :param fps: Output frame rate
        :param codec: Video codec (libx264, h264_vaapi, etc.)
        :param preset: Encoding preset
        :param bitrate: Video bitrate
        :param gop: GOP size
        :param profile: Encoder profile (main, high, main10, etc.)
        :param vaapi_device: VAAPI render device for hardware encoders
        """
        self.output_url = output_url
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec
        self.preset = preset
        self.bitrate = bitrate
        self.gop = gop
        self.profile = profile
        self.vaapi_device = vaapi_device or VAAPI_DEVICE
        self.process = None
        self.frame_count = 0
        self.output_is_rtmp = self._is_rtmp()
        self.output_is_rtsp = self._is_rtsp()
        if not self.output_is_rtmp and not self.output_is_rtsp:
            raise ValueError(f"Unsupported output URL (must be RTSP/RTMP): {self.output_url}")
        if not self.codec:
            if self.output_is_rtmp:
                self.codec = 'libx264' if ffmpeg_has_encoder('libx264') else 'h264_vaapi'
            else:
                self.codec = 'mpeg4'
        self.use_vaapi = self._is_vaapi_codec()
        self.input_pix_fmt = "yuv420p" if self.use_vaapi else "bgr24"

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def _is_rtsp(self) -> bool:
        return self.output_url.lower().startswith(("rtsp://", "rtsps://"))

    def _is_rtmp(self) -> bool:
        return self.output_url.lower().startswith(("rtmp://", "rtmps://"))

    def _supports_preset(self) -> bool:
        codec = (self.codec or "").lower()
        return codec in {
            "libx264",
            "libx265",
            "h264_nvenc",
            "hevc_nvenc",
            "h264_qsv",
            "hevc_qsv",
        }

    def _supports_tune(self) -> bool:
        codec = (self.codec or "").lower()
        return codec in {"libx264", "libx265"}

    def _is_vaapi_codec(self) -> bool:
        return (self.codec or "").lower().endswith("_vaapi")

    def start(self):
        """Start FFmpeg encoder"""
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output
            '-loglevel', 'error',
        ]
        if self.use_vaapi:
            cmd.extend([
                '-init_hw_device', f'vaapi=hw:{self.vaapi_device}',
                '-filter_hw_device', 'hw',
                '-f', 'rawvideo',
                '-pix_fmt', self.input_pix_fmt,
                '-s', f'{self.width}x{self.height}',
                '-r', str(self.fps),
                '-i', 'pipe:0',  # Input from stdin
                '-vf', 'format=nv12,hwupload',
                '-c:v', self.codec,
            ])
            if self.profile:
                cmd.extend(['-profile:v', self.profile])
        else:
            cmd.extend([
                '-f', 'rawvideo',
                '-vcodec', 'rawvideo',
                '-pix_fmt', self.input_pix_fmt,
                '-s', f'{self.width}x{self.height}',
                '-r', str(self.fps),
                '-i', 'pipe:0',  # Input from stdin
                '-c:v', self.codec,
            ])
        if self.bitrate:
            cmd.extend(['-b:v', self.bitrate])
        cmd.extend(['-g', str(self.gop)])  # GOP size for better streaming
        if self.preset and self._supports_preset():
            cmd.extend(['-preset', self.preset])
        if self._supports_tune():
            cmd.extend(['-tune', 'zerolatency'])

        if self.output_is_rtmp:
            if not self.use_vaapi:
                cmd.extend(['-pix_fmt', 'yuv420p'])
            cmd.extend(['-f', 'flv', self.output_url])
        else:
            cmd.extend([
                '-f', 'rtsp',
                '-rtsp_transport', 'tcp',  # Use TCP for more reliable connection
                self.output_url
            ])

        print(f"Starting FFmpeg encoder...")
        print(f"Command: {' '.join(cmd)}")

        try:
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            print("FFmpeg encoder started successfully")
        except Exception as e:
            raise RuntimeError(f"Cannot start FFmpeg encoder for output: {self.output_url}. Error: {e}")

    def write_frame(self, frame: np.ndarray):
        """Write a frame to the stream"""
        if self.process is None or self.process.stdin is None:
            return False

        try:
            # Ensure frame is the correct size
            if frame.shape[0] != self.height or frame.shape[1] != self.width:
                frame = cv2.resize(frame, (self.width, self.height))

            # Convert to the expected pixel format before writing to FFmpeg stdin.
            if self.input_pix_fmt == "yuv420p":
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)

            self.process.stdin.write(frame.tobytes())
            self.frame_count += 1
            return True

        except Exception as e:
            print(f"Error writing frame to stream: {e}")
            return False

    def stop(self):
        """Stop FFmpeg encoder"""
        if self.process is not None:
            try:
                if self.process.stdin:
                    self.process.stdin.close()
                if self.process.stdout:
                    self.process.stdout.close()
                if self.process.stderr:
                    self.process.stderr.close()

                self.process.terminate()

                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

            except Exception as e:
                print(f"Error stopping encoder: {e}")

        print(f"Encoded {self.frame_count} frames")


# ============================================================================
# Helper Functions
# ============================================================================

def load_stream_config(config_file: str) -> List[StreamConfig]:
    """
    Load stream configurations from JSON file (supports RTSP/RTMP URLs).

    Example JSON format:
    {
        "streams": [
            {
                "stream_id": "camera1",
                "url": "rtsp://10.101.8.102:8554/stream1",
                "sequence": 0,
                "name": "Front Camera",
                "enabled": true,
                "rtsp_transport": "tcp",
                "flip": false,
                "vaapi_device": "/dev/dri/renderD129",
                "output_url": "rtmp://127.0.0.1:1935/live/camera1"
            },
            {
                "stream_id": "camera2",
                "url": "people.mp4",
                "sequence": 1,
                "name": "Video File",
                "enabled": true
            }
        ]
    }
    """
    config_path = SCRIPT_DIR / config_file

    if not config_path.exists():
        logger.warning(f"Stream config file not found: {config_path}")
        return []

    try:
        with open(config_path, 'r') as f:
            data = json.load(f)

        streams = []
        for stream_data in data.get('streams', []):
            if not stream_data.get('enabled', True):
                continue

            config = StreamConfig(
                stream_id=stream_data['stream_id'],
                url=stream_data['url'],
                sequence=stream_data.get('sequence', len(streams)),
                name=stream_data.get('name', ''),
                enabled=stream_data.get('enabled', True),
                rtsp_transport=stream_data.get('rtsp_transport', 'tcp'),
                flip=stream_data.get('flip', False),
                vaapi_device=stream_data.get('vaapi_device') or stream_data.get('hwaccel_device'),
                output_url=stream_data.get('output_url'),
            )
            streams.append(config)

        logger.info(f"Loaded {len(streams)} stream configurations from {config_file}")
        return streams

    except Exception as e:
        logger.error(f"Error loading stream config: {e}")
        return []


def resolve_stream_output_url(config: StreamConfig, template: str) -> Optional[str]:
    """Resolve per-stream output URL using config and optional template."""
    if config.output_url:
        return config.output_url
    if not template:
        return None
    template_to_use = template
    if "{" not in template_to_use:
        template_to_use = template_to_use.rstrip("/") + "/{stream_id}"
    try:
        return template_to_use.format(
            stream_id=config.stream_id,
            sequence=config.sequence,
            name=config.name,
        )
    except KeyError as exc:
        logger.warning("Output template missing key %s; using {stream_id} is recommended.", exc)
        return None


def print_configuration():
    """Print current configuration settings"""
    print("Current Configuration:")
    print("-" * 60)
    print(f"  MODEL_NAME:      {MODEL_NAME}")
    print(f"  USE_QUANTIZED:   {USE_QUANTIZED}")
    print(f"  MODEL_PATH:      {MODEL_PATH}")
    print(f"  DEVICE:          {DEVICE}")
    print(f"  USE_WEBCAM:      {USE_WEBCAM}")
    print(f"  VIDEO_SOURCE:    {VIDEO_SOURCE}")
    print(f"  USE_POPUP:       {USE_POPUP}")
    print(f"  FLIP_VIDEO:      {FLIP_VIDEO}")
    print(f"  VIDEO_WIDTH:     {VIDEO_WIDTH if VIDEO_WIDTH else 'Original'}")
    print(f"  USE_HWACCEL:     {USE_HWACCEL}")
    print(f"  USE_FFMPEG_FOR_FILE: {USE_FFMPEG_FOR_FILE}")
    print(f"  VAAPI_DEVICE:    {VAAPI_DEVICE}")
    print(f"  VAAPI_OUTPUT_FORMAT: {VAAPI_OUTPUT_FORMAT}")
    print(f"  RUN_HWACCEL_TEST: {RUN_HWACCEL_TEST}")
    print(f"  DECODE_SCALE_WIDTH: {DECODE_SCALE_WIDTH if DECODE_SCALE_WIDTH else 'Original'}")
    print(f"  FIRST_FRAME_TIMEOUT_SEC: {FIRST_FRAME_TIMEOUT}")
    if RUN_HWACCEL_TEST:
        print(f"  HWACCEL_TEST_VIDEO: {HWACCEL_TEST_VIDEO}")
        print(f"  FFMPEG_CONDA_ENV:   {FFMPEG_CONDA_ENV}")
        print(f"  FFMPEG_BINARY_PATH: {FFMPEG_BINARY_PATH}")
        print(f"  FFMPEG_LD_LIBRARY_PATH: {FFMPEG_LD_LIBRARY_PATH}")
    print(f"  THROUGHPUT_MODE: {THROUGHPUT_MODE}")
    if THROUGHPUT_MODE:
        print(f"  THROUGHPUT_DURATION: {THROUGHPUT_DURATION}s")
        print(f"  THROUGHPUT_INPUT_SIZE: {THROUGHPUT_INPUT_SIZE}")
        print(f"  THROUGHPUT_NUM_REQUESTS: {THROUGHPUT_NUM_REQUESTS or 'auto'}")
    print(f"  USE_RTSP:        {USE_RTSP}")
    if USE_RTSP:
        print(f"  RTSP_INPUT:      {RTSP_INPUT}")
        print(f"  RTSP_OUTPUT:     {RTSP_OUTPUT}")
        print(f"  RTSP_TRANSPORT:  {RTSP_TRANSPORT}")
    print(f"  LOW_LATENCY_DECODE: {LOW_LATENCY_DECODE}")
    print(f"  USE_MULTISTREAM: {USE_MULTISTREAM}")
    if USE_MULTISTREAM:
        print(f"  STREAM_CONFIG:   {STREAM_CONFIG_FILE}")
        print(f"  BATCH_SIZE:      {BATCH_SIZE}")
        print(f"  MULTISTREAM_THROUGHPUT: {MULTISTREAM_THROUGHPUT}")
        if MULTISTREAM_THROUGHPUT:
            print(f"  MULTISTREAM_INPUT_SIZE: {MULTISTREAM_INPUT_SIZE}")
        print(f"  MULTISTREAM_OUTPUT_TEMPLATE: {MULTISTREAM_OUTPUT_TEMPLATE or 'None'}")
        if MULTISTREAM_OUTPUT_TEMPLATE or any([
            MULTISTREAM_OUTPUT_CODEC,
            MULTISTREAM_OUTPUT_PRESET,
            MULTISTREAM_OUTPUT_BITRATE,
            MULTISTREAM_OUTPUT_GOP,
            MULTISTREAM_OUTPUT_FPS,
            MULTISTREAM_OUTPUT_PROFILE,
        ]):
            print(f"  MULTISTREAM_OUTPUT_CODEC: {MULTISTREAM_OUTPUT_CODEC or 'auto'}")
            print(f"  MULTISTREAM_OUTPUT_PRESET: {MULTISTREAM_OUTPUT_PRESET or 'ultrafast'}")
            print(f"  MULTISTREAM_OUTPUT_BITRATE: {MULTISTREAM_OUTPUT_BITRATE or '2M'}")
            print(f"  MULTISTREAM_OUTPUT_GOP: {MULTISTREAM_OUTPUT_GOP or 60}")
            print(f"  MULTISTREAM_OUTPUT_FPS: {MULTISTREAM_OUTPUT_FPS or 30}")
            print(f"  MULTISTREAM_OUTPUT_PROFILE: {MULTISTREAM_OUTPUT_PROFILE or 'auto'}")
    print("-" * 60)
    print()


def download_file(url: str, filename: str):
    """Download a file from URL"""
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))
    with open(filename, 'wb') as f:
        if total_size == 0:
            f.write(response.content)
        else:
            downloaded = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    percent = (downloaded / total_size) * 100
                    print(f"\rProgress: {percent:.1f}%", end='')
            print()
    print(f"Downloaded {filename}")


def run_vaapi_hwaccel_test(
    test_video: Union[str, Path],
    hwaccel_device: str,
    conda_env: str,
    ffmpeg_binary: str,
    extra_ld_paths: str,
):
    """
    Run a short VAAPI ffmpeg decode test to validate hardware pipeline.
    Mirrors the manual CLI:
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/lib64:$LD_LIBRARY_PATH conda run -n openvino /usr/bin/ffmpeg ...
    """
    source = str(test_video)
    is_uri = "://" in source
    video_path = Path(source).expanduser()

    if not is_uri and not video_path.exists():
        logger.warning("VAAPI smoke test skipped, video not found: %s", video_path)
        return

    input_arg = source if is_uri else str(video_path)

    env = os.environ.copy()
    ld_parts = []
    if extra_ld_paths:
        ld_parts.append(extra_ld_paths)
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join([p for p in ld_parts if p])

    cmd = [
        "conda",
        "run",
        "-n",
        conda_env,
        ffmpeg_binary,
        "-v",
        "verbose",
        "-y",
        "-hwaccel",
        "vaapi",
        "-hwaccel_device",
        hwaccel_device,
        "-hwaccel_output_format",
        "vaapi",
        "-i",
        input_arg,
        "-f",
        "null",
        "-",
    ]

    logger.info("Running VAAPI ffmpeg smoke test to validate hardware decode path")
    logger.info("Command: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        logger.warning("Skipping VAAPI smoke test (missing dependency): %s", exc)
        return

    output = result.stdout or ""
    tail = "\n".join(output.splitlines()[-20:])
    if result.returncode == 0:
        logger.info("VAAPI ffmpeg smoke test succeeded")
        logger.debug("ffmpeg output tail:\n%s", tail)
    else:
        logger.warning("VAAPI ffmpeg smoke test failed (rc=%s). See debug log for tail output.", result.returncode)
        logger.debug("ffmpeg output tail:\n%s", tail)


def preprocess_for_throughput(frame: np.ndarray, input_size: int) -> np.ndarray:
    """
    Simple resize + layout transform to match benchmark_app defaults:
    - Resize to square input_size
    - Keep u8 data type
    - Convert to NCHW
    """
    resized = cv2.resize(frame, (input_size, input_size), interpolation=cv2.INTER_AREA)
    blob = np.transpose(resized, (2, 0, 1))[np.newaxis, ...]
    return blob


def run_throughput_benchmark(
    source: Union[str, int],
    device: str,
    input_size: int,
    duration_sec: float,
    num_requests_override: Optional[str] = None,
):
    """
    Throughput-oriented path to better align with benchmark_app:
    - Uses OpenVINO runtime directly
    - No post-processing or drawing
    - Reuses the first frame for the entire duration (like benchmark_app single-image loop)
    - Spins up multiple infer requests in parallel threads (OPTIMAL_NUMBER_OF_INFER_REQUESTS unless overridden)
    """
    print("Entering throughput benchmark mode (benchmark_app-aligned)")
    print(f"  device={device}, duration={duration_sec}s, input_size={input_size}, num_requests={num_requests_override or 'auto'}", flush=True)

    compile_config = build_compile_config()
    print(f"  compile config: {compile_config}", flush=True)

    player = None
    try:
        # Grab first frame
        use_ffmpeg_player = (
            is_ffmpeg_stream(source)
            or (USE_HWACCEL and USE_FFMPEG_FOR_FILE and isinstance(source, str))
        )
        if use_ffmpeg_player:
            player = FFmpegVideoPlayer(
                source=source,
                flip=False,
                fps=30,
                skip_first_frames=0,
                rtsp_transport=RTSP_TRANSPORT,
                use_hwaccel=USE_HWACCEL,
                hwaccel_device=VAAPI_DEVICE,
            )
        else:
            player = VideoPlayer(source=source, flip=False, fps=30, skip_first_frames=0)
        player.start()
        frame = player.next()
        if frame is None:
            raise RuntimeError("Could not read first frame for throughput benchmark")

        input_blob = preprocess_for_throughput(frame, input_size)
        # Match model precision once up-front to avoid implicit conversions in the hot loop
        input_blob = input_blob.astype(np.float32, copy=False)

        # Load model directly with OpenVINO runtime
        core = ov.Core()
        ov_model = core.read_model(str(MODEL_PATH))
        input_name = ov_model.input().get_any_name()
        try:
            ov_model.reshape({input_name: [1, 3, input_size, input_size]})
        except Exception as exc:
            print(f"Warning: could not reshape model to static {input_size}x{input_size}: {exc}")
        compiled_model = core.compile_model(ov_model, device, config=compile_config)
        input_name = compiled_model.input().get_any_name()
        # Pre-allocate tensor once so we do not rebuild input maps every iteration
        input_tensor = ov.Tensor(array=input_blob)

        optimal_nireq = 1
        try:
            optimal_nireq = compiled_model.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
        except Exception:
            pass

        if num_requests_override:
            try:
                num_requests = int(num_requests_override)
            except ValueError:
                num_requests = optimal_nireq
        else:
            num_requests = optimal_nireq

        num_requests = max(1, num_requests)
        print(f"  Using {num_requests} infer requests (optimal={optimal_nireq})", flush=True)

        completed = 0
        completed_lock = Lock()
        running = True

        def _worker():
            nonlocal completed, running
            infer_request = compiled_model.create_infer_request()
            # Reuse the same tensor for every iteration to minimize Python overhead
            infer_request.set_tensor(input_name, input_tensor)
            while running:
                infer_request.infer()
                with completed_lock:
                    completed += 1

        workers = [Thread(target=_worker, daemon=True) for _ in range(num_requests)]
        start = time.time()
        for w in workers:
            w.start()

        while (time.time() - start) < duration_sec:
            time.sleep(0.01)
        running = False

        for w in workers:
            w.join()

        elapsed = time.time() - start
        throughput = completed / elapsed if elapsed > 0 else 0
        print(f"Throughput benchmark complete: {completed} iterations in {elapsed:.2f}s -> {throughput:.2f} FPS", flush=True)
        return throughput

    finally:
        if player is not None:
            player.stop()


def load_model(model_path: Path, device: str = "AUTO"):
    """Load YOLO model"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: ultralytics package not found. Please install it:")
        print("pip install ultralytics")
        sys.exit(1)

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please run the notebook to convert the model first, or update MODEL_PATH")
        sys.exit(1)

    print(f"Loading model from {model_path.parent}...")
    model = YOLO(model_path.parent, task="detect")
    print(f"Model loaded successfully")
    return model


def maybe_recompile_openvino(model, device: str, video_width: Optional[int] = None):
    """
    Force OpenVINO throughput settings if requested via env vars.
    Ultralytics defaults to LATENCY; this recompiles the OpenVINO backend with
    PERFORMANCE_HINT/NUM_STREAMS overrides so we align closer to benchmark_app.
    """
    hint = (OV_PERFORMANCE_HINT_ENV or "").upper()
    num_streams = OV_NUM_STREAMS_ENV
    num_threads = OV_INFERENCE_NUM_THREADS_ENV
    perf_hint_nr = OV_PERF_HINT_NUM_REQUESTS_ENV

    # Only recompile when a throughput hint or stream override is explicitly provided
    if not hint and not num_streams and not num_threads and not perf_hint_nr:
        return

    # Build predictor/backend if it hasn't been instantiated yet
    try:
        needs_predictor = getattr(model, "predictor", None) is None or getattr(
            getattr(model, "predictor", None), "model", None
        ) is None
        if needs_predictor:
            dummy_size = video_width or 640
            dummy = np.zeros((dummy_size, dummy_size, 3), dtype=np.uint8)
            # One lightweight inference to trigger backend creation
            model.predict(
                source=dummy,
                imgsz=dummy_size,
                device=f"intel:{device.lower()}",
                verbose=False,
                stream=False,
                max_det=1,
            )

        backend = getattr(model.predictor, "model", None)
        if backend is None or not hasattr(backend, "ov_model"):
            logger.warning("OpenVINO backend not available; skipping throughput override")
            return

        compile_config = {}
        if hint:
            compile_config["PERFORMANCE_HINT"] = hint
        if num_streams:
            compile_config["NUM_STREAMS"] = num_streams
        if num_threads:
            compile_config["INFERENCE_NUM_THREADS"] = int(num_threads)
        if perf_hint_nr:
            compile_config["PERFORMANCE_HINT_NUM_REQUESTS"] = int(perf_hint_nr)

        # Recompile with overrides
        device_name = device
        logger.info(f"Recompiling OpenVINO backend with config: {compile_config} on {device_name}")
        backend.ov_compiled_model = backend.core.compile_model(
            backend.ov_model,
            device_name=device_name,
            config=compile_config,
        )
        backend.input_name = backend.ov_compiled_model.input().get_any_name()
        backend.device_name = device_name
        logger.info(
            f"OpenVINO backend updated | PERFORMANCE_HINT={hint or 'default'} "
            f"| NUM_STREAMS={compile_config.get('NUM_STREAMS', 'auto')} "
            f"| INFERENCE_NUM_THREADS={compile_config.get('INFERENCE_NUM_THREADS', 'auto')}"
        )
    except Exception as exc:
        logger.warning(f"Failed to apply OpenVINO throughput overrides: {exc}")


def build_compile_config():
    """Build compile config dict from environment overrides."""
    compile_config = {}
    hint = (OV_PERFORMANCE_HINT_ENV or "").upper()
    if hint:
        compile_config["PERFORMANCE_HINT"] = hint
    if OV_NUM_STREAMS_ENV:
        compile_config["NUM_STREAMS"] = OV_NUM_STREAMS_ENV
    if OV_INFERENCE_NUM_THREADS_ENV:
        try:
            compile_config["INFERENCE_NUM_THREADS"] = int(OV_INFERENCE_NUM_THREADS_ENV)
        except ValueError:
            compile_config["INFERENCE_NUM_THREADS"] = OV_INFERENCE_NUM_THREADS_ENV
    if OV_PERF_HINT_NUM_REQUESTS_ENV:
        try:
            compile_config["PERFORMANCE_HINT_NUM_REQUESTS"] = int(OV_PERF_HINT_NUM_REQUESTS_ENV)
        except ValueError:
            compile_config["PERFORMANCE_HINT_NUM_REQUESTS"] = OV_PERF_HINT_NUM_REQUESTS_ENV
    return compile_config


# ============================================================================
# Multistream Object Detection Function
# ============================================================================

def run_multistream_detection(
    stream_configs: List[StreamConfig],
    model,
    device: str = "AUTO",
    video_width: Optional[int] = None,
    use_popup: bool = False,
):
    """
    Run object detection on multiple streams simultaneously.
    Adapted from AUO's multistream architecture.

    Args:
        stream_configs: List of stream configurations
        model: YOLO model instance
        device: Device to run inference on
        video_width: Target width for video scaling
        use_popup: Use popup window for display
        batch_size: Batch size for inference (currently processes all streams together)
    """
    stream_manager = None
    executor: Optional[ThreadPoolExecutor] = None
    encoders: Dict[str, FFmpegStreamEncoder] = {}
    encoder_lock = threading.Lock()
    output_template = (MULTISTREAM_OUTPUT_TEMPLATE or "").strip()
    output_urls: Dict[str, str] = {}
    for config in stream_configs:
        output_url = resolve_stream_output_url(config, output_template)
        if output_url:
            output_urls[config.stream_id] = output_url
    output_enabled = bool(output_urls)
    if output_enabled and MULTISTREAM_THROUGHPUT:
        logger.warning(
            "MULTISTREAM_THROUGHPUT disables drawing; disabling fast path for output streaming."
        )
    frame_count = 0
    ov_fastpath = MULTISTREAM_THROUGHPUT and not output_enabled
    ov_compiled_model = None
    ov_input_name = None
    thread_local_ireq = threading.local()
    per_stream_infer_s = collections.defaultdict(lambda: collections.deque(maxlen=200))

    try:
        # Create and initialize stream manager
        logger.info("="*60)
        logger.info("Initializing Multistream Detection")
        logger.info("="*60)

        stream_manager = StreamCapture(max_queue_size=100)

        # Add all streams
        for config in stream_configs:
            stream_manager.add_stream(config)

        # Initialize streams in parallel
        if not stream_manager.init():
            logger.error("Failed to initialize any streams")
            return

        # Start capture threads
        stream_manager.start_stream_threads()

        # Wait a moment for streams to start producing frames
        time.sleep(1)

        connected_count = stream_manager.get_connected_streams()
        logger.info(f"Started {connected_count} streams successfully")

        if connected_count == 0:
            logger.error("No streams connected")
            return

        if output_enabled:
            logger.info(
                "Output streaming enabled for %d stream(s).",
                len(output_urls),
            )

        def get_output_encoder(stream_id: str, frame: np.ndarray) -> Optional[FFmpegStreamEncoder]:
            output_url = output_urls.get(stream_id)
            if not output_url:
                return None
            encoder = encoders.get(stream_id)
            if encoder is not None:
                return encoder
            with encoder_lock:
                encoder = encoders.get(stream_id)
                if encoder is not None:
                    return encoder
                fps = MULTISTREAM_OUTPUT_FPS
                if fps is None and stream_manager is not None:
                    stream_info = stream_manager.streams.get(stream_id)
                    if stream_info and hasattr(stream_info.player, "fps"):
                        fps = stream_info.player.fps
                if fps is None or fps <= 0:
                    fps = 30
                codec = MULTISTREAM_OUTPUT_CODEC
                preset = MULTISTREAM_OUTPUT_PRESET or "ultrafast"
                bitrate = MULTISTREAM_OUTPUT_BITRATE or "2M"
                gop = MULTISTREAM_OUTPUT_GOP or 60
                profile = MULTISTREAM_OUTPUT_PROFILE
                try:
                    vaapi_device = VAAPI_DEVICE
                    if stream_manager is not None:
                        stream_info = stream_manager.streams.get(stream_id)
                        if stream_info and stream_info.config.vaapi_device:
                            vaapi_device = stream_info.config.vaapi_device
                    encoder = FFmpegStreamEncoder(
                        output_url=output_url,
                        width=frame.shape[1],
                        height=frame.shape[0],
                        fps=fps,
                        codec=codec,
                        preset=preset,
                        bitrate=bitrate,
                        gop=gop,
                        profile=profile,
                        vaapi_device=vaapi_device,
                    )
                    encoder.start()
                    encoders[stream_id] = encoder
                    logger.info("Started output encoder for %s -> %s", stream_id, output_url)
                    return encoder
                except Exception as exc:
                    logger.error("Failed to start encoder for %s -> %s: %s", stream_id, output_url, exc)
                    output_urls.pop(stream_id, None)
                    return None

        # Optional fast path: raw OpenVINO infer with no plotting/post-processing
        if ov_fastpath:
            try:
                core = ov.Core()
                ov_model = core.read_model(str(MODEL_PATH))
                input_name = ov_model.input().get_any_name()
                try:
                    ov_model.reshape({input_name: [1, 3, MULTISTREAM_INPUT_SIZE, MULTISTREAM_INPUT_SIZE]})
                except Exception as exc:
                    logger.warning("Could not reshape model to %s: %s", MULTISTREAM_INPUT_SIZE, exc)
                compile_config = build_compile_config()
                ov_compiled_model = core.compile_model(ov_model, device, config=compile_config)
                ov_input_name = ov_compiled_model.input().get_any_name()
                try:
                    optimal_nireq = ov_compiled_model.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
                except Exception:
                    optimal_nireq = "auto"
                logger.info(
                    "Multistream throughput mode enabled (no drawing). "
                    "Input %s, size %sx%s, optimal_nireq=%s, compile_config=%s",
                    ov_input_name,
                    MULTISTREAM_INPUT_SIZE,
                    MULTISTREAM_INPUT_SIZE,
                    optimal_nireq,
                    compile_config,
                )
            except Exception as exc:
                logger.error("Failed to initialize OpenVINO fastpath: %s", exc)
                return

        # Create windows for each stream if using popup
        if use_popup:
            for config in stream_configs:
                window_name = f"{config.stream_id} - {config.name}"
                cv2.namedWindow(window_name, cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_AUTOSIZE)

        processing_times = collections.deque(maxlen=200)
        frame_count = 0
        loop_count = 0
        # Best-effort parallelism to mimic benchmark_app multi-IR scheduling
        executor = ThreadPoolExecutor(max_workers=max(INFER_WORKERS, len(stream_configs)))

        def infer_and_annotate(video_frame: VideoFrame):
            """Run inference on a single frame and return annotated result."""
            frame = video_frame.frame
            if video_width:
                scale = video_width / max(frame.shape)
                frame = cv2.resize(
                    src=frame,
                    dsize=None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )

            start = time.time()
            detections = model(frame, verbose=False, device=f"intel:{device.lower()}")
            elapsed = time.time() - start

            # Store detections in VideoFrame
            video_frame.set_detections(detections)

            # Draw detections
            annotated_frame = detections[0].plot()
            return video_frame, annotated_frame, elapsed

            logger.info("Starting multistream inference loop...")
            logger.info("Press ESC in any window to exit")

        while stream_manager.get_connected_streams() > 0:
            # Collect frames from all active streams (synchronous collection)
            frames = stream_manager.collect_frames(timeout=2.0)

            if not frames:
                logger.warning("No frames collected from any stream")
                time.sleep(0.1)
                continue

            if loop_count == 0:
                logger.info(f"First batch: collected {len(frames)} frames")

            if ov_fastpath:
                def fast_infer(video_frame: VideoFrame):
                    """Throughput-only inference without plotting."""
                    frame = video_frame.frame
                    if frame is None or frame.size == 0:
                        return None
                    blob = preprocess_for_throughput(frame, MULTISTREAM_INPUT_SIZE)
                    if not hasattr(thread_local_ireq, "ireq"):
                        thread_local_ireq.ireq = ov_compiled_model.create_infer_request()
                    ireq = thread_local_ireq.ireq
                    start = time.time()
                    ireq.infer({ov_input_name: blob})
                    return video_frame.stream_id, time.time() - start

                futures = [executor.submit(fast_infer, vf) for vf in frames]
                for future in as_completed(futures):
                    result = future.result()
                    if result is None:
                        continue
                    stream_id, elapsed = result
                    processing_times.append(elapsed)
                    per_stream_infer_s[stream_id].append(elapsed)
                    frame_count += 1
            elif BATCH_INFER and len(frames) > 1:
                # Batch inference to reduce Python overhead
                proc_frames = []
                valid_frames = []
                for vf in frames:
                    frame = vf.frame
                    if frame is None or frame.size == 0:
                        continue
                    if video_width:
                        scale = video_width / max(frame.shape)
                        h, w = frame.shape[:2]
                        new_w = max(1, int(w * scale))
                        new_h = max(1, int(h * scale))
                        frame = cv2.resize(
                            src=frame,
                            dsize=(new_w, new_h),
                            interpolation=cv2.INTER_AREA,
                        )
                    proc_frames.append(frame)
                    valid_frames.append(vf)

                if not proc_frames:
                    continue

                start = time.time()
                detections = model(proc_frames, verbose=False, device=f"intel:{device.lower()}")
                elapsed = time.time() - start
                per_frame_time = elapsed / len(proc_frames)
                processing_times.append(per_frame_time)

                for vf, det in zip(valid_frames, detections):
                    vf.set_detections(det)
                    per_stream_infer_s[vf.stream_id].append(per_frame_time)
                    annotated_frame = det.plot()

                    # Add FPS info based on moving average
                    _, f_width = annotated_frame.shape[:2]
                    if processing_times:
                        processing_time_ms = np.mean(processing_times) * 1000
                        fps = 1000 / processing_time_ms if processing_time_ms > 0 else 0
                        cv2.putText(
                            img=annotated_frame,
                            text=f"Stream: {vf.stream_id} | Inference: {processing_time_ms:.1f}ms ({fps:.1f} FPS)",
                            org=(20, 40),
                            fontFace=cv2.FONT_HERSHEY_COMPLEX,
                            fontScale=f_width / 1000,
                            color=(0, 0, 255),
                            thickness=1,
                            lineType=cv2.LINE_AA,
                        )

                    if output_enabled:
                        encoder = get_output_encoder(vf.stream_id, annotated_frame)
                        if encoder is not None:
                            encoder.write_frame(annotated_frame)

                    if use_popup:
                        window_name = f"{vf.stream_id} - {vf.get_id()}"
                        cv2.imshow(window_name, annotated_frame)
                    else:
                        if SAVE_FRAMES:
                            output_dir = Path("output_frames") / vf.stream_id
                            output_dir.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(output_dir / f"frame_{frame_count:06d}.jpg"), annotated_frame)
                    frame_count += 1
            else:
                futures = [executor.submit(infer_and_annotate, vf) for vf in frames]

                # Consume completed inferences as they finish
                for future in as_completed(futures):
                    video_frame, annotated_frame, elapsed = future.result()
                    processing_times.append(elapsed)
                    per_stream_infer_s[video_frame.stream_id].append(elapsed)

                    # Add FPS info based on moving average
                    _, f_width = annotated_frame.shape[:2]
                    if processing_times:
                        processing_time_ms = np.mean(processing_times) * 1000
                        fps = 1000 / processing_time_ms if processing_time_ms > 0 else 0
                        cv2.putText(
                            img=annotated_frame,
                            text=f"Stream: {video_frame.stream_id} | Inference: {processing_time_ms:.1f}ms ({fps:.1f} FPS)",
                            org=(20, 40),
                            fontFace=cv2.FONT_HERSHEY_COMPLEX,
                            fontScale=f_width / 1000,
                            color=(0, 0, 255),
                            thickness=1,
                            lineType=cv2.LINE_AA,
                        )

                    if output_enabled:
                        encoder = get_output_encoder(video_frame.stream_id, annotated_frame)
                        if encoder is not None:
                            encoder.write_frame(annotated_frame)

                    # Display or optionally save
                    if use_popup:
                        window_name = f"{video_frame.stream_id} - {video_frame.get_id()}"
                        cv2.imshow(window_name, annotated_frame)
                    else:
                        if SAVE_FRAMES:
                            output_dir = Path("output_frames") / video_frame.stream_id
                            output_dir.mkdir(parents=True, exist_ok=True)
                            cv2.imwrite(str(output_dir / f"frame_{frame_count:06d}.jpg"), annotated_frame)

                    frame_count += 1

            # Check for exit key
            if use_popup:
                key = cv2.waitKey(1)
                if key == 27:  # ESC
                    logger.info("User requested exit")
                    break

            # Print progress
            if loop_count % 30 == 0:
                avg_time = np.mean(processing_times) * 1000 if processing_times else 0
                avg_fps = 1000 / avg_time if avg_time > 0 else 0
                logger.info(f"Loop {loop_count}: {len(frames)} streams | "
                           f"Avg inference: {avg_time:.1f}ms ({avg_fps:.1f} FPS) | "
                           f"Total frames: {frame_count}")

                # Print stream info
                stream_infos = stream_manager.get_stream_info()
                decode_summaries = []
                e2e_summaries = []
                for info in stream_infos:
                    decode_last = info.get('decode_last_ms')
                    decode_avg = info.get('decode_avg_ms')
                    stream_id = info.get('stream_id')
                    infer_times = per_stream_infer_s.get(stream_id)
                    infer_last_ms = None
                    infer_avg_ms = None
                    if infer_times:
                        infer_last_ms = infer_times[-1] * 1000
                        infer_avg_ms = (sum(infer_times) / len(infer_times)) * 1000
                    decode_str = ""
                    if decode_avg is not None:
                        decode_str = f", decode last/avg={decode_last:.1f}/{decode_avg:.1f} ms"
                        decode_summaries.append(f"{info['stream_id']}: {decode_avg:.1f}ms avg ({decode_last:.1f} last)")
                    logger.debug(
                        f"  {info['stream_id']}: connected={info['is_connected']}, "
                        f"frames={info['frame_count']}, queue={info['queue_size']}{decode_str}"
                    )
                    if decode_avg is not None and infer_avg_ms is not None:
                        e2e_ms = decode_avg + infer_avg_ms
                        e2e_fps = 1000 / e2e_ms if e2e_ms > 0 else 0
                        e2e_summaries.append(
                            f"{stream_id}: {e2e_fps:.1f} FPS (dec {decode_avg:.1f} ms, inf {infer_avg_ms:.1f} ms)"
                        )
                    elif infer_avg_ms is not None:
                        e2e_summaries.append(
                            f"{stream_id}: inf {infer_avg_ms:.1f} ms, decode n/a"
                        )

                if decode_summaries:
                    logger.info("Decode latency (ms): " + " | ".join(decode_summaries))
                    decode_last = info.get('decode_last_ms')
                    decode_avg = info.get('decode_avg_ms')
                    decode_str = ""
                    if decode_avg is not None:
                        decode_str = f", decode last/avg={decode_last:.1f}/{decode_avg:.1f} ms"
                    logger.debug(
                        f"  {info['stream_id']}: connected={info['is_connected']}, "
                        f"frames={info['frame_count']}, queue={info['queue_size']}{decode_str}"
                    )
                if e2e_summaries:
                    logger.info("End-to-end FPS (decode+infer): " + " | ".join(e2e_summaries))

            loop_count += 1

    except KeyboardInterrupt:
        logger.info("\nInterrupted by user")
    except Exception as e:
        logger.error(f"Error in multistream detection: {e}", exc_info=True)
    finally:
        if stream_manager is not None:
            metrics_path = os.getenv("MULTISTREAM_METRICS_CSV", "multistream_metrics.csv")
            try:
                stream_infos = stream_manager.get_stream_info()
                with open(metrics_path, "w", newline="") as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerow(["stream_id", "decode_avg_ms", "infer_avg_ms", "e2e_fps"])
                    for info in stream_infos:
                        stream_id = info.get("stream_id")
                        decode_avg_ms = info.get("decode_avg_ms")
                        infer_times = per_stream_infer_s.get(stream_id)
                        infer_avg_ms = None
                        if infer_times:
                            infer_avg_ms = (sum(infer_times) / len(infer_times)) * 1000
                        e2e_fps = None
                        if decode_avg_ms is not None and infer_avg_ms is not None:
                            e2e_ms = decode_avg_ms + infer_avg_ms
                            e2e_fps = 1000 / e2e_ms if e2e_ms > 0 else 0
                        writer.writerow([stream_id, decode_avg_ms, infer_avg_ms, e2e_fps])
                logger.info("Wrote multistream metrics CSV to %s", metrics_path)
            except Exception as exc:
                logger.warning("Failed to write multistream metrics CSV: %s", exc)

        if executor is not None:
            executor.shutdown(wait=True)
        if encoders:
            for encoder in encoders.values():
                encoder.stop()
        if stream_manager is not None:
            stream_manager.stop()

        if use_popup:
            cv2.destroyAllWindows()

        logger.info(f"\nProcessed {frame_count} total frames across all streams")


# ============================================================================
# Main Object Detection Function
# ============================================================================

def run_object_detection(
    source: Union[str, int] = 0,
    flip: bool = False,
    use_popup: bool = False,
    skip_first_frames: int = 0,
    model = None,
    device: str = "AUTO",
    video_width: Optional[int] = None,
    use_rtsp: bool = False,
    rtsp_output: Optional[str] = None,
    rtsp_transport: str = "tcp",
):
    """
    Main processing function to run object detection.

    Args:
        source: Video source (0 for webcam, or path to video file)
        flip: Flip video horizontally
        use_popup: Use popup window for display
        skip_first_frames: Number of frames to skip at start
        model: YOLO model instance
        device: Device to run inference on (CPU, AUTO, GPU)
        video_width: Target width for video scaling (None for original size)
        use_rtsp: Use FFmpeg for RTSP/RTMP stream support (auto-selected for rtsp/rtmp URLs)
        rtsp_output: RTSP/RTMP output URL for streaming results
        rtsp_transport: RTSP transport protocol (tcp or udp)
    """
    player = None
    encoder = None

    try:
        # Create a video player to play with target fps
        print(f"Creating video player for source: {source}", flush=True)

        # Use FFmpegVideoPlayer for RTSP/RTMP or when hardware decode is requested for file inputs
        use_ffmpeg_player = use_rtsp or is_ffmpeg_stream(source) or (
            USE_HWACCEL and USE_FFMPEG_FOR_FILE and isinstance(source, str)
        )
        if use_ffmpeg_player:
            print("Using FFmpeg-based video player for RTSP/RTMP support")
            player = FFmpegVideoPlayer(
                source=source,
                flip=flip,
                fps=0 if LOW_LATENCY_DECODE else 30,
                skip_first_frames=skip_first_frames,
                rtsp_transport=rtsp_transport,
                use_hwaccel=USE_HWACCEL,
                hwaccel_device=VAAPI_DEVICE,
            )
        else:
            player = VideoPlayer(
                source=source,
                flip=flip,
                fps=0 if LOW_LATENCY_DECODE else 30,
                skip_first_frames=skip_first_frames,
            )

        # Start capturing
        print(f"Starting video player...", flush=True)
        player.start()
        print(f"Video player started", flush=True)

        if use_popup:
            title = "Press ESC to Exit"
            cv2.namedWindow(winname=title, flags=cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_AUTOSIZE)

        # Initialize stream encoder if output URL is provided
        if rtsp_output:
            # Get first frame to determine dimensions
            first_frame = player.next()
            if first_frame is None:
                raise RuntimeError("Cannot get first frame to initialize stream encoder")

            # Get frame dimensions
            frame_height, frame_width = first_frame.shape[:2]

            # Apply video_width scaling if specified
            if video_width:
                scale = video_width / max(first_frame.shape)
                frame_width = int(frame_width * scale)
                frame_height = int(frame_height * scale)

            print(f"Initializing stream encoder for output: {rtsp_output}")
            print(f"Output resolution: {frame_width}x{frame_height}")

            encoder = FFmpegStreamEncoder(
                output_url=rtsp_output,
                width=frame_width,
                height=frame_height,
                fps=30,
            )
            encoder.start()
            print("Output encoder started")

        processing_times = collections.deque()
        frame_count = 0
        profile_data = {"grab": [], "resize": [], "infer": [], "plot": []} if PROFILE_LATENCY else None

        print(f"Starting object detection on {source}", flush=True)
        print(f"Device: {device}", flush=True)
        print(f"Use popup: {use_popup}", flush=True)
        print(f"Stream output: {rtsp_output if rtsp_output else 'None'}", flush=True)

        while True:
            # Grab the frame
            t_grab_start = time.time()
            frame = player.next()
            t_grab_end = time.time()
            if frame is None:
                print("Source ended", flush=True)
                break

            if frame_count == 0:
                print(f"First frame received! Shape: {frame.shape}", flush=True)

            if video_width:
                # If the frame is larger than video_width, reduce size to improve performance
                # If more, increase size for better demo experience
                scale = video_width / max(frame.shape)
                t_resize_start = time.time()
                frame = cv2.resize(
                    src=frame,
                    dsize=None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA,
                )
                t_resize_end = time.time()
            else:
                t_resize_start = t_resize_end = t_grab_end

            # Get the results
            input_image = np.array(frame)

            if frame_count == 0:
                print(f"Running first inference...", flush=True)

            start_time = time.time()
            detections = model(input_image, verbose=False, device=f"intel:{device.lower()}")
            stop_time = time.time()
            infer_time = stop_time - start_time

            if frame_count == 0:
                print(f"First inference completed in {(stop_time - start_time)*1000:.1f}ms", flush=True)

            t_plot_start = time.time()
            frame = detections[0].plot()
            t_plot_end = time.time()

            processing_times.append(stop_time - start_time)
            # Use processing times from last 200 frames
            if len(processing_times) > 200:
                processing_times.popleft()

            _, f_width = frame.shape[:2]
            # Mean processing time [ms]
            processing_time = np.mean(processing_times) * 1000
            fps = 1000 / processing_time
            cv2.putText(
                img=frame,
                text=f"Inference time: {processing_time:.1f}ms ({fps:.1f} FPS)",
                org=(20, 40),
                fontFace=cv2.FONT_HERSHEY_COMPLEX,
                fontScale=f_width / 1000,
                color=(0, 0, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

            # Write frame to stream output if encoder is active
            if encoder is not None:
                encoder.write_frame(frame)

            # Use this workaround if there is flickering
            if use_popup:
                cv2.imshow(winname=title, mat=frame)
                key = cv2.waitKey(1)
                # escape = 27
                if key == 27:
                    break
            else:
                # For non-popup mode, save frames to output (only if not using stream output)
                if encoder is None and SAVE_FRAMES:
                    output_dir = Path("output_frames")
                    output_dir.mkdir(exist_ok=True)
                    cv2.imwrite(str(output_dir / f"frame_{frame_count:06d}.jpg"), frame)

                # Print progress every 30 frames
                if frame_count % 30 == 0:
                    decode_last = decode_avg = None
                    if hasattr(player, "get_decode_latency_stats"):
                        decode_last, decode_avg = player.get_decode_latency_stats()
                    msg = f"Processed {frame_count} frames | FPS: {fps:.1f}"
                    if decode_avg is not None:
                        msg += f" | Decode last/avg: {decode_last:.1f}/{decode_avg:.1f} ms"
                    print(msg)

            if profile_data is not None:
                # Stage timing in seconds
                profile_data["grab"].append(t_grab_end - t_grab_start)
                profile_data["resize"].append(t_resize_end - t_resize_start)
                profile_data["infer"].append(infer_time)
                profile_data["plot"].append(t_plot_end - t_plot_start)

            frame_count += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except RuntimeError as e:
        print(f"Error: {e}")
    finally:
        if encoder is not None:
            # Stop stream encoder
            print("Stopping stream encoder...")
            encoder.stop()

        if player is not None:
            # Stop capturing
            player.stop()

        if use_popup:
            cv2.destroyAllWindows()

        if profile_data is not None and profile_data["infer"]:
            def _ms(vals):
                return np.mean(vals) * 1000
            print("\nStage latency (average, ms):")
            print(f"  grab   : {_ms(profile_data['grab']):.2f}")
            print(f"  resize : {_ms(profile_data['resize']):.2f}")
            print(f"  infer  : {_ms(profile_data['infer']):.2f}")
            print(f"  plot   : {_ms(profile_data['plot']):.2f}")

        print(f"\nProcessed {frame_count} frames total")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main function"""
    print("="*60)
    print("YOLOv11 Object Detection with OpenVINO")
    if USE_MULTISTREAM:
        print("MULTISTREAM MODE")
    print("="*60)
    print()

    # Display current configuration
    print_configuration()

    # Optional VAAPI hardware decode smoke test using provided ffmpeg command
    if RUN_HWACCEL_TEST:
        run_vaapi_hwaccel_test(
            test_video=HWACCEL_TEST_VIDEO,
            hwaccel_device=VAAPI_DEVICE,
            conda_env=FFMPEG_CONDA_ENV,
            ffmpeg_binary=FFMPEG_BINARY_PATH,
            extra_ld_paths=FFMPEG_LD_LIBRARY_PATH,
        )

    # Fast path to emulate benchmark_app semantics
    if THROUGHPUT_MODE:
        run_throughput_benchmark(
            source=VIDEO_SOURCE,
            device=DEVICE,
            input_size=THROUGHPUT_INPUT_SIZE,
            duration_sec=THROUGHPUT_DURATION,
            num_requests_override=THROUGHPUT_NUM_REQUESTS,
        )
        return

    # Load model
    det_model = load_model(MODEL_PATH, DEVICE)
    # Apply OpenVINO runtime overrides (e.g., THROUGHPUT + NUM_STREAMS) if requested
    maybe_recompile_openvino(det_model, DEVICE, video_width=VIDEO_WIDTH or 640)

    # Check if multistream mode is enabled
    if USE_MULTISTREAM:
        # Load stream configurations
        stream_configs = load_stream_config(STREAM_CONFIG_FILE)

        if not stream_configs:
            logger.error("No stream configurations loaded. Please check STREAM_CONFIG_FILE.")
            logger.info("Creating example stream_config.json file...")

            # Create example config file
            example_config = {
                "streams": [
                    {
                        "stream_id": "camera1",
                        "url": "rtsp://10.101.8.102:8554/stream1",
                        "sequence": 0,
                        "name": "Front Camera",
                        "enabled": True,
                        "rtsp_transport": "tcp",
                        "flip": False
                    },
                    {
                        "stream_id": "video1",
                        "url": "people.mp4",
                        "sequence": 1,
                        "name": "Video File",
                        "enabled": True,
                        "flip": False
                    }
                ]
            }

            config_path = SCRIPT_DIR / STREAM_CONFIG_FILE
            with open(config_path, 'w') as f:
                json.dump(example_config, f, indent=4)

            logger.info(f"Example config created at: {config_path}")
            logger.info("Please edit the file and run again.")
            return

        # Run multistream detection
        run_multistream_detection(
            stream_configs=stream_configs,
            model=det_model,
            device=DEVICE,
            video_width=VIDEO_WIDTH,
            use_popup=USE_POPUP,
        )
    else:
        # Single stream mode (original behavior)
        # Download video file if needed
        if not USE_WEBCAM and isinstance(VIDEO_SOURCE, str):
            if not Path(VIDEO_SOURCE).exists():
                download_file(VIDEO_URL, VIDEO_SOURCE)

        # Determine video source based on RTSP configuration
        source = RTSP_INPUT if USE_RTSP else VIDEO_SOURCE
        rtsp_output = RTSP_OUTPUT if USE_RTSP else None

        # Run object detection
        run_object_detection(
            source=source,
            flip=FLIP_VIDEO,
            use_popup=USE_POPUP,
            model=det_model,
            device=DEVICE,
            video_width=VIDEO_WIDTH,
            use_rtsp=USE_RTSP,
            rtsp_output=rtsp_output,
            rtsp_transport=RTSP_TRANSPORT,
        )


if __name__ == "__main__":
    main()
