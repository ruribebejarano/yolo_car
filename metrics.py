import csv
import time
from collections import deque
from pathlib import Path

import cv2
import psutil


class PerformanceMonitor:
    """Tracks FPS, inference time, RAM and CPU for the car counter pipeline."""

    def __init__(self, window=30, log_path="metrics/session.csv"):
        self.process = psutil.Process()
        self.process.cpu_percent()  # prime first reading
        self.window = window
        self.frame_times = deque(maxlen=window)
        self.inference_times = deque(maxlen=window)
        self.samples = []
        self.log_path = Path(log_path)
        self._frame_start = None
        self._inference_start = None

    def start_frame(self):
        self._frame_start = time.perf_counter()

    def start_inference(self):
        self._inference_start = time.perf_counter()

    def end_inference(self):
        if self._inference_start is not None:
            self.inference_times.append(time.perf_counter() - self._inference_start)
            self._inference_start = None

    def end_batch_inference(self, batch_size):
        """Record total batch time and attribute equal share to each frame."""
        if self._inference_start is None:
            return
        elapsed = time.perf_counter() - self._inference_start
        self._inference_start = None
        per_frame = elapsed / max(batch_size, 1)
        for _ in range(batch_size):
            self.inference_times.append(per_frame)
        self._last_batch_ms = elapsed * 1000
        self._last_batch_size = batch_size

    def end_frame(self, frame_idx=0, **extra):
        if self._frame_start is None:
            return None

        elapsed = time.perf_counter() - self._frame_start
        self.frame_times.append(elapsed)
        self._frame_start = None

        inference_s = self.inference_times[-1] if self.inference_times else 0.0
        ram_mb = self.process.memory_info().rss / (1024 * 1024)
        cpu_pct = self.process.cpu_percent()

        sample = {
            "frame": frame_idx,
            "fps": 1.0 / elapsed if elapsed > 0 else 0.0,
            "frame_ms": elapsed * 1000,
            "inference_ms": inference_s * 1000,
            "ram_mb": ram_mb,
            "cpu_pct": cpu_pct,
            "batch_size": extra.pop("batch_size", 1),
            **extra,
        }
        self.samples.append(sample)
        return sample

    def avg_fps(self):
        if not self.frame_times:
            return 0.0
        avg_s = sum(self.frame_times) / len(self.frame_times)
        return 1.0 / avg_s if avg_s > 0 else 0.0

    def draw_overlay(self, img, sample):
        if sample is None:
            return
        batch = sample.get("batch_size", 1)
        lines = [
            f"FPS: {sample['fps']:.1f} (avg {self.avg_fps():.1f}) | batch: {batch}",
            f"Frame: {sample['frame_ms']:.0f} ms | YOLO: {sample['inference_ms']:.0f} ms",
            f"RAM: {sample['ram_mb']:.0f} MB | CPU: {sample['cpu_pct']:.0f}%",
        ]
        y = 28
        for line in lines:
            cv2.putText(
                img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
            y += 26

    def save_report(self):
        if not self.samples:
            print("No metrics collected.")
            return

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.samples[0].keys())

        with self.log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.samples)

        fps_vals = [s["fps"] for s in self.samples]
        ram_vals = [s["ram_mb"] for s in self.samples]
        cpu_vals = [s["cpu_pct"] for s in self.samples]
        inf_vals = [s["inference_ms"] for s in self.samples]

        print("\n--- Performance summary ---")
        print(f"Frames:     {len(self.samples)}")
        print(f"FPS avg:    {sum(fps_vals) / len(fps_vals):.2f}")
        print(f"FPS min:    {min(fps_vals):.2f}")
        print(f"FPS max:    {max(fps_vals):.2f}")
        print(f"YOLO avg:   {sum(inf_vals) / len(inf_vals):.0f} ms")
        print(f"RAM avg:    {sum(ram_vals) / len(ram_vals):.0f} MB (peak {max(ram_vals):.0f} MB)")
        print(f"CPU avg:    {sum(cpu_vals) / len(cpu_vals):.0f}%")
        print(f"Log saved:  {self.log_path.resolve()}")
