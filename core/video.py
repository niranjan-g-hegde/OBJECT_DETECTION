"""
core/video.py — Threaded Video I/O & Runtime Config
====================================================
Background-threaded video capture and writing, plus CPU/GPU thread tuning.

Interview explanation:
  "I separated video I/O into its own module with threading so the main
   detection loop never blocks on camera reads or disk writes. This is
   a standard producer-consumer pattern."
"""

import os
import queue
import threading

import cv2
import torch


# ── Thread Configuration ─────────────────────────────────────────────────────
# Tunes OpenCV and PyTorch thread pools for optimal CPU utilization.
# Default: (cpu_count - 2) threads to leave headroom for OS/other tasks.

def configure_runtime_threads(use_gpu: bool, requested_threads: int | None = None):
    """
    Tune OpenCV and PyTorch thread counts.
    Keeps headroom by default (cpu_count - 2) unless overridden.
    """
    cpu_count = os.cpu_count() or 4
    default_threads = max(1, cpu_count - 2)
    threads = requested_threads if requested_threads and requested_threads > 0 else default_threads
    threads = max(1, min(threads, cpu_count))

    # Enable OpenCV optimizations (SSE, AVX, etc.) and set thread count
    cv2.setUseOptimized(True)
    cv2.setNumThreads(threads)

    effective_gpu = use_gpu and torch.cuda.is_available()

    if not effective_gpu:
        # On CPU: set PyTorch intra-op threads (matrix ops) and inter-op threads
        torch.set_num_threads(threads)
        interop = max(1, min(4, threads // 2))
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError:
            pass  # Already set — can only be configured once per process

    print(f"[INFO] Runtime threads configured -> OpenCV:{threads} | Torch:{threads if not effective_gpu else 'GPU mode'}")
    return threads


# ── Threaded Video Capture ───────────────────────────────────────────────────
# PRODUCER-CONSUMER PATTERN: A background thread continuously grabs frames
# from the camera/file and puts them into a queue. The main thread (inference)
# reads from the queue — so it never blocks waiting for camera I/O.
#
# Without threading: read(50ms) + inference(100ms) = 150ms/frame = 6.6 FPS
# With threading:    inference(100ms) only          = 100ms/frame = 10 FPS

class ThreadedVideoCapture:
    """
    Read frames in a background thread so inference does not block camera I/O.

    Without threading: loop waits for cap.read() THEN waits for inference.
    With threading: frame grabbing continues in parallel with model inference.
    """

    def __init__(self, source, queue_size: int = 8):
        self.cap = cv2.VideoCapture(source)
        self.queue = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self._reader = None
        self._release_lock = threading.Lock()

    def isOpened(self):
        return self.cap.isOpened()

    def start(self):
        """Start the background frame-reading thread."""
        self._reader = threading.Thread(target=self._update, daemon=True)
        self._reader.start()
        return self

    def _update(self):
        """Background thread: continuously read frames into the queue."""
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                break
            # If queue is full, drop the oldest frame to keep up with real-time
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put((ret, frame))

    def read(self):
        """Get the next frame from the queue (called by main thread)."""
        if self.stopped and self.queue.empty():
            return False, None
        try:
            return self.queue.get(timeout=1.0)
        except queue.Empty:
            return False, None

    def get(self, prop_id):
        """Pass-through to cv2.VideoCapture.get() for frame properties."""
        return self.cap.get(prop_id)

    def release(self):
        """Stop the background thread and release the camera resource."""
        with self._release_lock:
            if self.stopped:
                if self.cap.isOpened():
                    self.cap.release()
                return
            self.stopped = True
            if self._reader is not None and self._reader.is_alive():
                self._reader.join(timeout=2.0)
            if self.cap.isOpened():
                self.cap.release()


# ── Threaded Video Writer ────────────────────────────────────────────────────
# Same producer-consumer pattern but for OUTPUT: the main thread puts
# annotated frames into a queue, and a background thread writes them to disk.
# This prevents slow disk I/O from reducing detection FPS.

class ThreadedVideoWriter:
    """
    Write frames on a background thread so disk I/O does not block inference.
    Uses a producer-consumer queue pattern.
    """

    def __init__(self, path: str, fourcc: int, fps: float, size: tuple[int, int], queue_size: int = 32):
        self.writer = cv2.VideoWriter(path, fourcc, fps, size)
        self.queue = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.dropped_frames = 0
        if not self.writer.isOpened():
            self.stopped = True
            raise RuntimeError(f"Cannot open video writer for: {path}")
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self):
        """Background thread: continuously write queued frames to disk."""
        while not self.stopped or not self.queue.empty():
            try:
                frame = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self.writer.write(frame)

    def write(self, frame):
        """Queue a frame for writing (called by main thread)."""
        if self.stopped:
            return
        # If disk can't keep up, drop oldest frame and warn periodically
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            self.dropped_frames += 1
            if self.dropped_frames % 50 == 1:
                print(f"[WARN] VideoWriter queue full -- dropped {self.dropped_frames} frames total")
        self.queue.put(frame.copy())  # copy() because main thread reuses the frame buffer

    def release(self):
        """Flush remaining frames and release the video file."""
        if self.stopped:
            if self.writer.isOpened():
                self.writer.release()
            return
        self.stopped = True
        self._thread.join(timeout=5.0)  # wait for queue to drain
        if self._thread.is_alive():
            print("[WARN] VideoWriter thread did not finish within timeout — some frames may be lost")
        self.writer.release()
        if self.dropped_frames:
            print(f"[WARN] VideoWriter total dropped frames: {self.dropped_frames}")
