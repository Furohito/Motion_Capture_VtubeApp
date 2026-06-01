"""
================================================================================
  REAL-TIME MARKERLESS MOTION CAPTURE SERVER  [v2 — PERF FIX]
  Architecture  : WebSocket Server (asyncio + websockets)
  Pose Model    : YOLOv12n-Pose via Ultralytics  (Nano)
  Capture       : OpenCV (cv2.VideoCapture) + FrameGrabber background thread
  Output Format : JSON — COCO-17 keypoints, normalized coords,
                  bone vectors & rotation hints for React Three Fiber / GLB / VRM

  Root-cause fixes in v2 (mengapa tetap < 10 FPS di versi sebelumnya):
  ─────────────────────────────────────────────────────────────────────
  [FIX-A] DOUBLE RESIZE dihapus.
          Sebelumnya: cv2.resize(320×240) → YOLO resize lagi internal.
          Akibat: 2× resize overhead + BUG koordinat (keypoints dinorm
          pakai resolusi asli tapi pixel-nya dari frame kecil → posisi
          sendi di JSON salah). Sekarang: pass frame asli, YOLO handle
          resize via imgsz=320 (letterboxing), koordinat otomatis benar.

  [FIX-B] FrameGrabber — kamera berjalan di background thread terpisah.
          Sebelumnya: cap.read() BLOCKING ~33 ms per frame di hot-path
          inference. Jika kamera 30fps, loop inference maksimal ikut 30fps
          SEBELUM inferensi dijalankan. Dengan FrameGrabber, frame selalu
          siap di slot memori → zero-wait capture, inference langsung jalan.

  [FIX-C] SHOW_DEBUG_WINDOW = False default.
          cv2.waitKey(1) + imshow menambah ~3–8 ms per frame di thread
          yang sama. Default mati untuk menjalankan server tanpa overhead
          display; nyalakan hanya saat debugging lokal.

  [FIX-D] conf=0.45 ditambahkan ke model call.
          Memangkas kandidat NMS lebih agresif → inference lebih cepat
          pada scene ramai atau background kompleks.
================================================================================

Dependencies (pip install):
    pip install ultralytics opencv-python websockets numpy

Usage:
    python mocap_server.py

    Debug window (tampilkan skeleton):
    SHOW_DEBUG_WINDOW = True  (baris konfigurasi di bawah)

WebSocket endpoint:
    ws://localhost:8765

JSON payload schema (per frame — detection present):
    {
      "status"           : "ok",
      "frame_id"         : int,
      "timestamp"        : float,
      "fps_actual"       : float,
      "inference_time_ms": float,
      "frame_size"       : { "w": int, "h": int },
      "person"           : {
          "detection_conf" : float,
          "bounding_box"   : { x, y, w, h },   # normalised 0–1, NATIVE resolution
          "keypoints"      : { <name>: { x, y, conf } },
          "bone_vectors"   : { <name>: { dx, dy, length, valid } },
          "rotation_hints" : { <name>: { angle_deg, axis_2d, valid } }
      }
    }

JSON payload schema (no detection / kamera offline):
    { "status": "no_detection", "frame_id": int, "timestamp": float }
================================================================================
"""

import asyncio
import json
import logging
import math
import threading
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
CAMERA_INDEX   = 0               # ganti ke string RTSP untuk IP cam
MODEL_PATH     = "yolo12n-pose.pt"

# ┌─────────────────────────────────────────────────────────────────────┐
# │  [FIX-A] YOLO inference size — bukan manual resize!                │
# │  Pass ke argumen imgsz model(), bukan cv2.resize() terpisah.       │
# │  YOLO letterbox + resize internal jauh lebih efisien.              │
# │  Koordinat yang dikembalikan otomatis dalam ruang frame ASLI.      │
# │  320 = sweet spot CPU; naikkan ke 416/640 jika pakai GPU.          │
# └─────────────────────────────────────────────────────────────────────┘
YOLO_IMGSZ     = 320

# Threshold minimum confidence deteksi (memangkas kandidat NMS)
YOLO_CONF      = 0.45

# Camera reconnect back-off awal (detik)
CAM_RECONNECT_DELAY = 2.0

# ┌─────────────────────────────────────────────────────────────────────┐
# │                    10 FPS LOCK CONFIGURATION                        │
# └─────────────────────────────────────────────────────────────────────┘
TARGET_FPS    = 10
FRAME_BUDGET  = 1.0 / TARGET_FPS    # = 0.100 detik

# ┌─────────────────────────────────────────────────────────────────────┐
# │  [FIX-C] Debug window OFF secara default                           │
# │  Set True untuk melihat skeleton overlay di window OpenCV lokal.   │
# │  Matikan di server headless — waitKey(1)+imshow tambah ~5 ms/frame │
# └─────────────────────────────────────────────────────────────────────┘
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
#  JSON PAYLOAD BUILDER  [OPT-4 — single PersonObject, no iteration]
# ──────────────────────────────────────────────────────────────────────────────

def build_no_detection_payload(frame_id: int) -> dict[str, Any]:
    """
    [ROBUSTNESS] Lightweight payload sent when YOLO finds no person.
    Frontend consumers check payload["status"] before reading person data.
    """
    return {
        "status":    "no_detection",
        "frame_id":  frame_id,
        "timestamp": round(time.time(), 6),
    }


def build_payload(
    frame_id:         int,
    fps_actual:       float,
    inference_time_ms: float,      # NEW — ms spent inside model()
    result,                        # ultralytics Results object (single item)
    frame_w:          int,
    frame_h:          int,
) -> dict[str, Any]:
    """
    Assemble the full JSON-serialisable payload for one captured frame.

    [OPT-4] max_det=1 guarantees at most one detection in result.boxes.
    We extract exactly index [0] — no loop, no list overhead.

    JSON Schema
    ───────────
    {
      "status"           : "ok",
      "frame_id"         : int,
      "timestamp"        : float,
      "fps_actual"       : float,
      "inference_time_ms": float,   ← bottleneck diagnostic field
      "frame_size"       : { "w": int, "h": int },
      "person"           : PersonObject   ← single object, NOT a list
    }

    PersonObject — identical structure to original, renamed from persons[0]:
    {
      "detection_conf" : float,
      "bounding_box"   : { "x", "y", "w", "h" },   # normalised 0–1
      "keypoints"      : { <anatomical_name>: { "x", "y", "conf" } },
      "bone_vectors"   : { <bone_name>: { "dx", "dy", "length", "valid" } },
      "rotation_hints" : { <bone_name>: { "angle_deg", "axis_2d", "valid" } }
    }

    RTF / GLB / VRM consumer notes (unchanged):
    ────────────────────────────────────────────
    • keypoints[*].x/y         → screen-space plane projection (z=0)
    • rotation_hints[*].angle_deg → THREE.Euler Z rotation (degToRad)
    • bone_vectors[*].length   → IK chain scale factor
    • rotation_hints[*].valid  → False means fall back to bind pose
    • inference_time_ms        → if routinely > 80 ms, switch to 320×240
                                  or upgrade to GPU inference
    """
    boxes     = result.boxes
    kps_batch = result.keypoints.data if result.keypoints is not None else None

    # ── Guard: no detection (should be pre-filtered, but belt-and-suspenders)
    if boxes is None or len(boxes) == 0 or kps_batch is None or len(kps_batch) == 0:
        return build_no_detection_payload(frame_id)

    # ── [OPT-4] Direct index [0] — max_det=1 ensures this is the best person
    box     = boxes[0]
    raw_kps = kps_batch[0]

    det_conf = float(box.conf[0]) if box.conf is not None else 0.0

    x1, y1, x2, y2 = box.xyxy[0].tolist()
    bb = {
        "x": round(x1 / frame_w, 6),
        "y": round(y1 / frame_h, 6),
        "w": round((x2 - x1) / frame_w, 6),
        "h": round((y2 - y1) / frame_h, 6),
    }

    keypoints               = extract_keypoints(raw_kps.cpu().numpy(), frame_w, frame_h)
    bone_vectors, rot_hints = compute_bone_data(keypoints)

    return {
        "status":            "ok",
        "frame_id":          frame_id,
        "timestamp":         round(time.time(), 6),
        "fps_actual":        round(fps_actual, 2),
        "inference_time_ms": round(inference_time_ms, 2),   # [OPT-5] bottleneck field
        "frame_size":        {"w": frame_w, "h": frame_h},
        "person": {
            "detection_conf": round(det_conf, 4),
            "bounding_box":   bb,
            "keypoints":      keypoints,
            "bone_vectors":   bone_vectors,
            "rotation_hints": rot_hints,
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
#  FRAME GRABBER  [FIX-B — kamera berjalan di thread terpisah]
#
#  Masalah sebelumnya:
#  ─────────────────────
#  cap.read() adalah panggilan BLOCKING. Kamera fisik 30fps menghasilkan
#  satu frame setiap ~33 ms. Dalam loop inference serial:
#
#    [nunggu kamera 33ms] → [inference 60ms] → [nunggu kamera 33ms] → ...
#                                               ↑ total ~96ms = ~10.4 FPS maksimal teori
#                                                 tapi praktiknya lebih lambat karena
#                                                 overhead scheduling OS
#
#  Solusi — FrameGrabber:
#  ─────────────────────────
#  Thread terpisah terus-menerus memanggil cap.grab() (atau cap.read())
#  dan menyimpan frame terbaru ke slot bersama yang dilindungi Lock.
#  Loop inference tinggal ambil slot tersebut — TIDAK pernah menunggu kamera.
#
#    Thread kamera  : [grab][grab][grab][grab][grab]...  (jalan terus 30fps)
#    Thread inference:   [ambil][infer 60ms][ambil][infer 60ms]...
#                                 ↑ TIDAK ada jeda nunggu kamera
#
#  Hasilnya: throughput inference terikat HANYA pada kecepatan model,
#  bukan pada frame-rate kamera.
# ──────────────────────────────────────────────────────────────────────────────

class FrameGrabber:
    """
    Kamera berjalan di daemon thread; slot `frame` selalu berisi frame terbaru.

    Atribut publik:
        frame  : np.ndarray | None  — frame terbaru (BGR, resolusi asli)
        width  : int                — resolusi asli kamera (px)
        height : int                — resolusi asli kamera (px)
        alive  : bool               — False jika kamera tidak bisa dibuka
    """

    def __init__(self, index: int | str):
        self._lock   = threading.Lock()
        self._frame: np.ndarray | None = None
        self.width   = 0
        self.height  = 0
        self.alive   = False

        cap = self._try_open(index)
        if cap is None:
            log.critical("FrameGrabber: tidak bisa membuka kamera %s", index)
            return

        self.width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.alive  = True

        t = threading.Thread(
            target=self._reader_loop,
            args=(cap, index),
            daemon=True,   # thread mati otomatis jika proses utama berhenti
            name="FrameGrabber",
        )
        t.start()
        log.info(
            "FrameGrabber: kamera %s dibuka, resolusi %dx%d, thread started",
            index, self.width, self.height,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    @property
    def frame(self) -> np.ndarray | None:
        """Ambil frame terbaru tanpa menunggu — thread-safe."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _try_open(index) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(index)
        return cap if cap.isOpened() else None

    def _reader_loop(self, cap: cv2.VideoCapture, index) -> None:
        """
        Terus membaca frame dari kamera dan menyimpan ke self._frame.
        Jika kamera terputus, coba reconnect dengan exponential back-off.
        """
        wait = CAM_RECONNECT_DELAY

        while True:
            ret, frame = cap.read()

            if ret:
                frame = cv2.flip(frame, 1)   # mirror horizontal
                with self._lock:
                    self._frame = frame
                wait = CAM_RECONNECT_DELAY   # reset back-off setelah sukses
            else:
                # ── Kamera terputus: reconnect
                log.warning("FrameGrabber: frame gagal, reconnect dalam %.1f s…", wait)
                cap.release()
                time.sleep(wait)

                cap = self._try_open(index)
                if cap is not None and cap.isOpened():
                    self.width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    log.info("FrameGrabber: reconnect berhasil, resolusi %dx%d",
                             self.width, self.height)
                    wait = CAM_RECONNECT_DELAY
                else:
                    wait = min(wait * 2, 30.0)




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
    Blocking worker: ambil frame dari FrameGrabber, jalankan YOLO, throttle 10 FPS.

    [FIX-A] Tidak ada cv2.resize() manual — YOLO handle via imgsz=YOLO_IMGSZ
    [FIX-B] cap.read() tidak ada di sini — FrameGrabber sudah menanganinya
    [FIX-C] plot() hanya dipanggil jika SHOW_DEBUG_WINDOW = True
    """
    log.info("Loading YOLOv12-Pose model: %s", MODEL_PATH)
    model = YOLO(MODEL_PATH)

    # ── [FIX-B] Inisialisasi FrameGrabber (kamera berjalan di background)
    grabber = FrameGrabber(CAMERA_INDEX)
    if not grabber.alive:
        log.critical("Kamera tidak tersedia. Capture thread berhenti.")
        return

    frame_id = 0
    ts_ring: deque[float] = deque(maxlen=30)

    log.info(
        "Inference loop starting — target: %d FPS (budget: %.0f ms/frame) | imgsz=%d",
        TARGET_FPS, FRAME_BUDGET * 1000, YOLO_IMGSZ,
    )

    while True:
        # ── ① Catat waktu awal iterasi
        t_frame_start = time.time()

        # ── ② [FIX-B] Ambil frame dari grabber — TIDAK BLOCKING
        frame = grabber.frame
        if frame is None:
            # Grabber belum punya frame (baru start) atau sedang reconnect
            no_det = build_no_detection_payload(frame_id)
            asyncio.run_coroutine_threadsafe(_update_and_broadcast(state, no_det), loop)
            time.sleep(0.05)
            continue

        # Baca resolusi live (bisa berubah setelah reconnect)
        frame_w = grabber.width
        frame_h = grabber.height

        # ── ③ [FIX-A] Inference — imgsz=YOLO_IMGSZ, YOLO handle resize internal
        #   Keypoints yang dikembalikan sudah dalam koordinat pixel frame ASLI,
        #   jadi normalisasi frame_w/frame_h di bawah tetap benar.
        t_infer = time.time()
        results = model(
            frame,
            imgsz   = YOLO_IMGSZ,    # ← YOLO resize, bukan kita
            conf    = YOLO_CONF,     # [FIX-D] potong NMS lebih agresif
            max_det = 1,             # hanya 1 orang
            verbose = False,
        )
        inference_time_ms = (time.time() - t_infer) * 1000

        # ── ④ FPS aktual
        ts_ring.append(t_frame_start)
        fps_actual = (
            (len(ts_ring) - 1) / (ts_ring[-1] - ts_ring[0])
            if len(ts_ring) >= 2 else 0.0
        )

        # ── ⑤ Cek deteksi & bangun payload
        result = results[0]
        has_det = (
            result.boxes is not None
            and len(result.boxes) > 0
            and result.keypoints is not None
            and len(result.keypoints.data) > 0
        )

        payload = (
            build_payload(frame_id, fps_actual, inference_time_ms, result, frame_w, frame_h)
            if has_det
            else build_no_detection_payload(frame_id)
        )

        # ── ⑥ Broadcast ke WebSocket
        asyncio.run_coroutine_threadsafe(_update_and_broadcast(state, payload), loop)

        # ── ⑦ [FIX-C] Debug window — hanya jika aktif, tidak pernah di hot-path
        if SHOW_DEBUG_WINDOW:
            annotated = result.plot()    # ~8–15 ms; skip di production
            cv2.putText(
                annotated,
                f"FPS:{fps_actual:.1f}/{TARGET_FPS}  Infer:{inference_time_ms:.0f}ms  "
                f"{'DET' if has_det else 'NO_DET'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 80), 2,
            )
            cv2.imshow("MoCap Debug (Q=quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                log.info("Debug window ditutup.")
                break

        frame_id += 1

        # ┌──────────────────────────────────────────────────────────────┐
        # │  10 FPS THROTTLE — sleep sisa budget                        │
        # │  elapsed   = waktu capture + inference + serial             │
        # │  remainder = FRAME_BUDGET − elapsed (0.100 s)               │
        # │  Jika remainder > 0 → tidur selisihnya                      │
        # │  Jika remainder ≤ 0 → CPU sudah lebih lambat dari 10 FPS   │
        # └──────────────────────────────────────────────────────────────┘
        elapsed   = time.time() - t_frame_start
        remainder = FRAME_BUDGET - elapsed
        if remainder > 0:
            time.sleep(remainder)

        # ── Log bottleneck per frame
        # Baca panduan:
        #   infer  > 80 ms  → naikkan YOLO_IMGSZ ke 256 atau pakai GPU
        #   total  > 100 ms → CPU terlalu lambat, pertimbangkan NCNN export
        #   sleep  = 0 ms   → sudah CPU bound penuh (tidak ada headroom)
        log.info(
            "frame=%-4d | infer=%5.1fms | total=%5.1fms | sleep=%5.1fms | fps=%4.1f | %s",
            frame_id - 1,
            inference_time_ms,
            elapsed * 1000,
            max(remainder, 0) * 1000,
            fps_actual,
            "DET" if has_det else "NO_DET",
        )

    cv2.destroyAllWindows()
    log.info("Capture thread selesai.")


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