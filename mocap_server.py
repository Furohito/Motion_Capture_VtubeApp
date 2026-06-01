"""
================================================================================
  REAL-TIME MARKERLESS MOTION CAPTURE SERVER
  Architecture  : WebSocket Server (asyncio + websockets)
  Pose Model    : YOLOv12-Pose via Ultralytics
  Capture       : OpenCV (cv2.VideoCapture)
  Output Format : JSON — COCO-17 keypoints, normalized coords,
                  bone vectors & rotation hints for React Three Fiber / GLB / VRM
================================================================================

Dependencies (pip install):
    pip install ultralytics opencv-python websockets numpy

Usage:
    python mocap_server.py

WebSocket endpoint:
    ws://localhost:8765

JSON payload schema (per frame):
    {
      "frame_id"   : int,
      "timestamp"  : float,          # Unix epoch (seconds)
      "fps_actual" : float,          # measured throughput
      "persons"    : [               # list — supports multi-person
        {
          "person_id"         : int,
          "detection_conf"    : float,
          "bounding_box"      : { x, y, w, h },  # normalised 0-1
          "keypoints"         : { <anatomical_name>: { x, y, conf } },
          "bone_vectors"      : { <bone_name>: { dx, dy, length } },
          "rotation_hints"    : { <bone_name>: { angle_deg, axis_2d } }
        }
      ]
    }
================================================================================
"""

import asyncio
import json
import logging
import math
import time
from collections import deque
from typing import Any

import cv2
import numpy as np
import websockets
from ultralytics import YOLO


# ──────────────────────────────────────────────────────────────────────────────
#  GLOBAL CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

WS_HOST        = "0.0.0.0"
WS_PORT        = 8765
CAMERA_INDEX   = 0               # change to RTSP string for IP cams
MODEL_PATH     = "yolo12n-pose.pt"   # auto-downloaded on first run

# ┌─────────────────────────────────────────────────────────────────────┐
# │                    10 FPS LOCK CONFIGURATION                        │
# │  TARGET_FPS  : hard ceiling for inference loop                      │
# │  FRAME_BUDGET: minimum seconds that must elapse between frames      │
# │  Purpose     : prevent CPU/GPU thermal throttling on server-class   │
# │                hardware while still producing smooth skeleton data  │
# └─────────────────────────────────────────────────────────────────────┘
TARGET_FPS    = 10
FRAME_BUDGET  = 1.0 / TARGET_FPS    # = 0.100 seconds  (100 ms)

# Visual debug window (set False for headless / production servers)
SHOW_DEBUG_WINDOW = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("mocap_server")


# ──────────────────────────────────────────────────────────────────────────────
#  COCO-17 KEYPOINT INDEX → ANATOMICAL NAME MAPPING
#
#  Index order defined by COCO body-part convention used by YOLOv8/v12-Pose.
#  Reference: https://cocodataset.org/#keypoints-2017
# ──────────────────────────────────────────────────────────────────────────────

COCO_KEYPOINT_MAP: dict[int, str] = {
    0:  "nose",
    1:  "left_eye",
    2:  "right_eye",
    3:  "left_ear",
    4:  "right_ear",
    5:  "left_shoulder",
    6:  "right_shoulder",
    7:  "left_elbow",
    8:  "right_elbow",
    9:  "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
}

# ──────────────────────────────────────────────────────────────────────────────
#  BONE DEFINITIONS
#  Each entry: (parent_joint, child_joint) — used to compute bone vectors
#  and 2-D rotation angles for React Three Fiber avatar rigging.
#  Maps directly to typical GLB/VRM humanoid armature hierarchy.
# ──────────────────────────────────────────────────────────────────────────────

BONE_DEFINITIONS: dict[str, tuple[str, str]] = {
    # ── Head / neck
    "head":             ("nose",           "left_eye"),       # proxy
    "neck_to_nose":     ("left_shoulder",  "nose"),

    # ── Torso
    "spine":            ("left_hip",       "left_shoulder"),  # left side proxy
    "left_collar":      ("left_shoulder",  "left_hip"),
    "right_collar":     ("right_shoulder", "right_hip"),

    # ── Left arm chain
    "left_upper_arm":   ("left_shoulder",  "left_elbow"),
    "left_lower_arm":   ("left_elbow",     "left_wrist"),

    # ── Right arm chain
    "right_upper_arm":  ("right_shoulder", "right_elbow"),
    "right_lower_arm":  ("right_elbow",    "right_wrist"),

    # ── Left leg chain
    "left_thigh":       ("left_hip",       "left_knee"),
    "left_shin":        ("left_knee",      "left_ankle"),

    # ── Right leg chain
    "right_thigh":      ("right_hip",      "right_knee"),
    "right_shin":       ("right_knee",     "right_ankle"),

    # ── Hip / shoulder girdle
    "hip_width":        ("left_hip",       "right_hip"),
    "shoulder_width":   ("left_shoulder",  "right_shoulder"),
}


# ──────────────────────────────────────────────────────────────────────────────
#  KEYPOINT EXTRACTION & NORMALISATION
# ──────────────────────────────────────────────────────────────────────────────

def extract_keypoints(
    raw_kps: np.ndarray,
    frame_w: int,
    frame_h: int,
) -> dict[str, dict[str, float]]:
    """
    Convert a (17, 3) YOLOv12-Pose keypoint array into a named dictionary.

    Parameters
    ----------
    raw_kps : np.ndarray  shape (17, 3)  — columns: pixel_x, pixel_y, conf
    frame_w : int         frame width  in pixels
    frame_h : int         frame height in pixels

    Returns
    -------
    dict  { anatomical_name: { "x": float, "y": float, "conf": float } }
          x, y are normalised to [0.0 – 1.0]  (top-left origin)
          conf is raw model confidence [0.0 – 1.0]
    """
    keypoints: dict[str, dict[str, float]] = {}

    for idx, name in COCO_KEYPOINT_MAP.items():
        if idx >= len(raw_kps):
            continue

        px, py, conf = float(raw_kps[idx][0]), float(raw_kps[idx][1]), float(raw_kps[idx][2])

        keypoints[name] = {
            "x":    round(px / frame_w, 6),   # normalised X ∈ [0, 1]
            "y":    round(py / frame_h, 6),   # normalised Y ∈ [0, 1]
            "conf": round(conf, 4),
        }

    return keypoints


# ──────────────────────────────────────────────────────────────────────────────
#  BONE VECTOR & ROTATION COMPUTATION
#  Provides the raw 2-D vectors and angles that a React Three Fiber consumer
#  can use to derive quaternion rotations for each bone in a humanoid rig.
# ──────────────────────────────────────────────────────────────────────────────

def compute_bone_data(
    keypoints: dict[str, dict[str, float]],
    conf_threshold: float = 0.3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Derive bone vectors and rotation hints from normalised keypoints.

    Returns
    -------
    bone_vectors   : { bone_name: { "dx", "dy", "length", "valid" } }
    rotation_hints : { bone_name: { "angle_deg", "axis_2d", "valid" } }

    Notes for RTF / Three.js consumers
    ───────────────────────────────────
    • angle_deg  – signed angle (degrees) of the bone relative to the
                   positive Y-axis (pointing up), measured clockwise.
                   Pass to THREE.Euler or quaternion rotation.
    • axis_2d    – unit vector { x, y } pointing from parent → child.
    • 'valid'    – False when either endpoint has conf < threshold;
                   consumer should fall back to bind pose.
    """
    bone_vectors:   dict[str, Any] = {}
    rotation_hints: dict[str, Any] = {}

    for bone_name, (parent, child) in BONE_DEFINITIONS.items():
        p_kp = keypoints.get(parent)
        c_kp = keypoints.get(child)

        # Mark invalid when joints are missing or low-confidence
        if (
            p_kp is None or c_kp is None
            or p_kp["conf"] < conf_threshold
            or c_kp["conf"] < conf_threshold
        ):
            bone_vectors[bone_name]   = {"dx": 0.0, "dy": 0.0, "length": 0.0, "valid": False}
            rotation_hints[bone_name] = {"angle_deg": 0.0, "axis_2d": {"x": 0.0, "y": 1.0}, "valid": False}
            continue

        dx = c_kp["x"] - p_kp["x"]
        dy = c_kp["y"] - p_kp["y"]
        length = math.hypot(dx, dy)

        bone_vectors[bone_name] = {
            "dx":     round(dx, 6),
            "dy":     round(dy, 6),
            "length": round(length, 6),
            "valid":  True,
        }

        # Angle relative to +Y axis (straight up) — clockwise positive
        # atan2 gives angle from +X axis; subtract 90° to get from +Y
        if length > 1e-6:
            axis_x = dx / length
            axis_y = dy / length
            angle_rad = math.atan2(dx, -dy)   # clockwise from +Y
            angle_deg = math.degrees(angle_rad)
        else:
            axis_x, axis_y, angle_deg = 0.0, 1.0, 0.0

        rotation_hints[bone_name] = {
            "angle_deg": round(angle_deg, 4),
            "axis_2d":   {"x": round(axis_x, 6), "y": round(axis_y, 6)},
            "valid":     True,
        }

    return bone_vectors, rotation_hints


# ──────────────────────────────────────────────────────────────────────────────
#  JSON PAYLOAD BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def build_payload(
    frame_id:   int,
    fps_actual: float,
    result,                   # ultralytics Results object
    frame_w:    int,
    frame_h:    int,
) -> dict[str, Any]:
    """
    Assemble the full JSON-serialisable payload for one captured frame.

    JSON Schema (top level)
    ───────────────────────
    {
      "frame_id"   : int,
      "timestamp"  : float,       # epoch seconds (UTC)
      "fps_actual" : float,       # real measured FPS (≤ TARGET_FPS)
      "frame_size" : { "w": int, "h": int },
      "persons"    : [ PersonObject, ... ]
    }

    PersonObject
    ────────────
    {
      "person_id"      : int,
      "detection_conf" : float,       # YOLO bounding-box confidence
      "bounding_box"   : { "x": float, "y": float, "w": float, "h": float },
      "keypoints"      : {
          "<anatomical_name>": { "x": float, "y": float, "conf": float },
          ...  (17 entries)
      },
      "bone_vectors"   : {
          "<bone_name>": { "dx": float, "dy": float, "length": float, "valid": bool },
          ...
      },
      "rotation_hints" : {
          "<bone_name>": { "angle_deg": float, "axis_2d": {"x":float,"y":float}, "valid": bool },
          ...
      }
    }

    RTF / GLB / VRM consumer notes
    ───────────────────────────────
    • keypoints[*].x/y   → project onto screen-space plane (z=0).
    • rotation_hints[*].angle_deg → THREE.Euler Z rotation for 2-D rigs;
      combine left/right limb angles for 3-D shoulder / hip quaternions.
    • bone_vectors[*].length → scale factor for procedural IK chains.
    • 'valid' flag → blend to bind-pose when joints are occluded.
    """
    persons = []

    # result.boxes  : bounding boxes  (N, 4+conf+cls)
    # result.keypoints.data : tensor  (N, 17, 3)
    boxes     = result.boxes
    kps_batch = result.keypoints.data if result.keypoints is not None else []

    for person_id, (box, raw_kps) in enumerate(zip(boxes, kps_batch)):
        # ── Detection confidence
        det_conf = float(box.conf[0]) if box.conf is not None else 0.0

        # ── Bounding box (normalised)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        bb = {
            "x": round(x1 / frame_w, 6),
            "y": round(y1 / frame_h, 6),
            "w": round((x2 - x1) / frame_w, 6),
            "h": round((y2 - y1) / frame_h, 6),
        }

        # ── Keypoints
        keypoints = extract_keypoints(raw_kps.cpu().numpy(), frame_w, frame_h)

        # ── Bone data
        bone_vectors, rotation_hints = compute_bone_data(keypoints)

        persons.append({
            "person_id":      person_id,
            "detection_conf": round(det_conf, 4),
            "bounding_box":   bb,
            "keypoints":      keypoints,
            "bone_vectors":   bone_vectors,
            "rotation_hints": rotation_hints,
        })

    return {
        "frame_id":   frame_id,
        "timestamp":  round(time.time(), 6),
        "fps_actual": round(fps_actual, 2),
        "frame_size": {"w": frame_w, "h": frame_h},
        "persons":    persons,
    }


# ──────────────────────────────────────────────────────────────────────────────
#  SHARED STATE — thread-safe latest payload + connected WebSocket clients
# ──────────────────────────────────────────────────────────────────────────────

class MocapState:
    def __init__(self):
        self.latest_payload:  dict[str, Any] | None = None
        self.connected_clients: set = set()
        self.lock = asyncio.Lock()


# ──────────────────────────────────────────────────────────────────────────────
#  CAPTURE + INFERENCE LOOP  (runs in a separate thread via asyncio executor)
# ──────────────────────────────────────────────────────────────────────────────

def capture_and_infer(state: MocapState, loop: asyncio.AbstractEventLoop) -> None:
    """
    Blocking worker — capture frames, run YOLOv12-Pose, throttle to TARGET_FPS,
    push payloads to state for the WebSocket broadcaster.
    """
    log.info("Loading YOLOv12-Pose model: %s", MODEL_PATH)
    model = YOLO(MODEL_PATH)

    log.info("Opening camera index %d", CAMERA_INDEX)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log.error("Cannot open camera %d. Exiting capture thread.", CAMERA_INDEX)
        return

    # ── Native camera resolution (used for normalisation)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info("Camera resolution: %dx%d", frame_w, frame_h)

    frame_id = 0

    # ── FPS measurement ring buffer (last 30 processed frames)
    ts_ring: deque[float] = deque(maxlen=30)

    # ┌──────────────────────────────────────────────────────────────────┐
    # │              10 FPS THROTTLE — IMPLEMENTATION DETAIL            │
    # │                                                                  │
    # │  Strategy: "sleep-to-budget"                                     │
    # │  ─────────────────────────────────────────────────────────────── │
    # │  1. Record `t_frame_start` at the top of every iteration.       │
    # │  2. After inference + serialisation, compute elapsed time.       │
    # │  3. If elapsed < FRAME_BUDGET (0.100 s), sleep the remainder.   │
    # │  4. This ensures ≤ 10 inferences/second regardless of how fast  │
    # │     the model runs, protecting CPU/GPU thermal headroom.         │
    # │                                                                  │
    # │  Why NOT a simple time.sleep(0.1)?                               │
    # │  ─────────────────────────────────────────────────────────────── │
    # │  Inference itself takes variable time (5–80 ms depending on HW). │
    # │  A fixed sleep would compound with inference time, drifting the  │
    # │  actual rate well below 10 FPS.  The difference-based approach   │
    # │  subtracts actual processing time from the budget, keeping the   │
    # │  loop precisely at the target ceiling.                           │
    # └──────────────────────────────────────────────────────────────────┘

    log.info(
        "Inference loop starting — target: %d FPS  (budget: %.1f ms/frame)",
        TARGET_FPS, FRAME_BUDGET * 1000,
    )

    while True:
        # ── ① Timestamp the start of this iteration
        t_frame_start = time.time()

        # ── ② Grab raw frame from camera
        ret, frame = cap.read()
        if not ret:
            log.warning("Frame grab failed — retrying…")
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)

        # ── ③ Run YOLOv12-Pose inference (blocking)
        results = model(frame, verbose=False)

        # ── ④ Compute actual throughput (fps_actual)
        ts_ring.append(t_frame_start)
        if len(ts_ring) >= 2:
            fps_actual = (len(ts_ring) - 1) / (ts_ring[-1] - ts_ring[0])
        else:
            fps_actual = 0.0

        # ── ⑤ Build JSON payload
        payload = build_payload(
            frame_id   = frame_id,
            fps_actual = fps_actual,
            result     = results[0],
            frame_w    = frame_w,
            frame_h    = frame_h,
        )

        # ── ⑥ Push payload to shared state (thread-safe via asyncio loop)
        asyncio.run_coroutine_threadsafe(
            _update_and_broadcast(state, payload),
            loop,
        )

        # ── ⑦ Optional debug window
        if SHOW_DEBUG_WINDOW:
            annotated = results[0].plot()
            cv2.putText(
                annotated,
                f"FPS: {fps_actual:.1f} / {TARGET_FPS}  |  Frame: {frame_id}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 80), 2,
            )
            cv2.imshow("MoCap Server — Debug View (press Q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                log.info("Debug window closed by user.")
                break

        frame_id += 1

        # ┌──────────────────────────────────────────────────────────────┐
        # │                  10 FPS THROTTLE — CORE LOGIC               │
        # │                                                              │
        # │  elapsed   = time spent on capture + inference + serial.    │
        # │  remainder = FRAME_BUDGET − elapsed                         │
        # │  If remainder > 0 → sleep exactly that long.                │
        # │  If remainder ≤ 0 → hardware is already slower than 10 FPS  │
        # │                     so we skip the sleep entirely.          │
        # └──────────────────────────────────────────────────────────────┘
        elapsed   = time.time() - t_frame_start        # seconds
        remainder = FRAME_BUDGET - elapsed             # target: 0.100 s total

        if remainder > 0:
            time.sleep(remainder)   # ← THE ACTUAL RATE LIMITER

        # ── Per-frame timing log (debug verbosity)
        log.debug(
            "frame=%d  inference=%.1fms  sleep=%.1fms  fps=%.1f",
            frame_id - 1,
            elapsed * 1000,
            max(remainder, 0) * 1000,
            fps_actual,
        )

    cap.release()
    cv2.destroyAllWindows()
    log.info("Capture thread terminated.")


# ──────────────────────────────────────────────────────────────────────────────
#  ASYNC HELPERS
# ──────────────────────────────────────────────────────────────────────────────

async def _update_and_broadcast(state: MocapState, payload: dict[str, Any]) -> None:
    """Store latest payload and fan-out to all connected WebSocket clients."""
    async with state.lock:
        state.latest_payload = payload
        clients = state.connected_clients.copy()

    if not clients:
        return

    serialised = json.dumps(payload, ensure_ascii=False)
    # Fire-and-forget to all clients; ignore disconnected ones
    await asyncio.gather(
        *(_safe_send(ws, serialised) for ws in clients),
        return_exceptions=True,
    )


async def _safe_send(ws, data: str) -> None:
    try:
        await ws.send(data)
    except websockets.exceptions.ConnectionClosed:
        pass


# ──────────────────────────────────────────────────────────────────────────────
#  WEBSOCKET HANDLER
# ──────────────────────────────────────────────────────────────────────────────

async def ws_handler(websocket, state: MocapState) -> None:
    """
    Handles one WebSocket connection lifetime.
    • Registers client on connect.
    • Immediately sends the latest available payload (if any).
    • Waits until the client disconnects, then deregisters.
    """
    addr = websocket.remote_address
    log.info("Client connected: %s", addr)

    async with state.lock:
        state.connected_clients.add(websocket)
        latest = state.latest_payload

    # Send current frame immediately so the frontend doesn't wait one cycle
    if latest:
        await _safe_send(websocket, json.dumps(latest, ensure_ascii=False))

    try:
        # Keep the handler alive until client disconnects
        async for _ in websocket:
            pass   # ignore any inbound messages from client
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        async with state.lock:
            state.connected_clients.discard(websocket)
        log.info("Client disconnected: %s", addr)


# ──────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

async def main() -> None:
    state = MocapState()
    loop  = asyncio.get_running_loop()

    # Launch blocking capture + inference in a thread pool executor
    # so it does not block the asyncio event loop
    executor_future = loop.run_in_executor(
        None,                       # default ThreadPoolExecutor
        capture_and_infer,
        state,
        loop,
    )

    log.info("WebSocket server listening on ws://%s:%d", WS_HOST, WS_PORT)

    async with websockets.serve(
        lambda ws: ws_handler(ws, state),
        WS_HOST,
        WS_PORT,
        max_size       = 2 ** 20,   # 1 MB max message
        ping_interval  = 20,
        ping_timeout   = 10,
    ):
        await executor_future       # block until capture thread ends


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Server shut down by keyboard interrupt.")
