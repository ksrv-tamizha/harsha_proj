"""
Automated Lumbar Spine MRI Segmentation & Morphometric Extraction Module
========================================================================
Implements three selectable 2D segmentation algorithms for LocalizationAgent:
  1. `otsu_morph`         : Gaussian denoising + Otsu thresholding + morphological ROI refinement
  2. `kmeans`             : Unsupervised K-Means intensity clustering (k=4) + component filtering
  3. `adaptive_watershed` : Adaptive thresholding + distance transform + OpenCV Watershed

From the segmented vertebral bodies, intervertebral discs (L1/L2 - L5/S1),
and spinal canal mask, this module extracts quantitative morphometry
(`ap_canal_diameter_mm`, `dural_sac_area_mm2`, `csf_to_rootlet_ratio`, etc.)
and per-level segmentation confidence scores (quality gate).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import cv2
import numpy as np

DISC_LEVELS = ["L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1"]
AlgorithmName = Literal["otsu_morph", "kmeans", "adaptive_watershed"]


@dataclass
class LevelSegmentationMetrics:
    """Quantitative morphometry & quality metrics extracted at one disc level."""

    level: str
    y_start: int
    y_end: int
    canal_width_px: float
    canal_mean_intensity: float
    ap_canal_diameter_mm: float
    dural_sac_area_mm2: float
    csf_to_rootlet_ratio: float
    rootlets_individualized: bool
    posterior_epidural_fat_present: bool
    subarticular_recess_mm: float
    left_foramen_fat_oblit_dirs: int
    left_nerve_root_collapsed: bool
    right_foramen_fat_oblit_dirs: int
    right_nerve_root_collapsed: bool
    confidence: float


@dataclass
class SegmentationResult:
    """Complete output of the segmentation & morphometry extraction stage."""

    image_path: str
    algorithm: str
    image_shape: Tuple[int, int]
    vertebra_count_detected: int
    overall_confidence: float
    quality_gate_passed: bool
    quality_notes: str
    runtime_ms: float
    level_metrics: List[LevelSegmentationMetrics] = field(default_factory=list)
    canal_mask: np.ndarray | None = field(default=None, repr=False)
    vertebra_mask: np.ndarray | None = field(default=None, repr=False)


class SpineSegmentationEngine:
    """
    Multi-algorithm 2D lumbar spine segmentation & morphometric extractor.

    Designed to plug seamlessly into `LocalizationAgent` without altering
    downstream grading agents (`CentralStenosisAgent`, `ForaminalStenosisAgent`).
    """

    # Calibration constants for 384x256 sagittal lumbar spine images
    PX_TO_MM = 0.48
    MIN_CONFIDENCE_GATE = 0.65

    def __init__(self, algorithm: AlgorithmName = "otsu_morph") -> None:
        if algorithm not in ("otsu_morph", "kmeans", "adaptive_watershed"):
            raise ValueError(f"Unsupported segmentation algorithm: {algorithm}")
        self.algorithm = algorithm

    @staticmethod
    def _load_and_denoise(image_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Unable to read MRI image at: {image_path}")
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        return img, blurred

    @staticmethod
    def _find_vertebral_column_bounds(blurred: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Locate the vertebral body column (left/center bright blocks) to establish
        the anatomical anchor for disc levels and the posterior spinal canal ROI.
        """
        _, h_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        col_profile = (h_thresh > 0).sum(axis=0)
        # Vertebral bodies form a dense vertical block > 35% of image height
        active_cols = np.where(col_profile > blurred.shape[0] * 0.35)[0]
        if len(active_cols) == 0:
            return 35, 220, 20, blurred.shape[0] - 40

        # Find the widest contiguous horizontal run (the vertebral bodies, excluding thin canal)
        splits = np.where(np.diff(active_cols) > 3)[0] + 1
        runs = np.split(active_cols, splits)
        vert_run = max(runs, key=len)
        x_left = int(vert_run[0])
        x_right = min(int(vert_run[-1]), int(blurred.shape[1] * 0.87))

        row_profile = (h_thresh[:, x_left:x_right] > 0).mean(axis=1)
        active_rows = np.where(row_profile > 0.45)[0]
        y_top = int(active_rows[0]) if len(active_rows) > 0 else 20
        y_bot = int(active_rows[-1]) if len(active_rows) > 0 else blurred.shape[0] - 40
        return x_left, x_right, y_top, y_bot

    @staticmethod
    def _localize_disc_bands(
        blurred: np.ndarray, x_left: int, x_right: int, y_top: int, y_bot: int
    ) -> Tuple[List[Tuple[int, int]], int]:
        """
        Detect the 6 vertebral bodies along Y and derive the 5 intervertebral disc bands
        (L1/L2 through L5/S1). Falls back to uniform anatomical spacing if noisy.
        """
        vert_strip = blurred[y_top:y_bot, x_left:x_right]
        row_means = vert_strip.mean(axis=1)
        # Vertebral bodies are noticeably brighter than intervertebral discs
        mid_thresh = float(np.percentile(row_means, 38))
        is_vert = row_means > mid_thresh

        # Find contiguous vertebral body segments
        padded = np.concatenate([[False], is_vert, [False]])
        starts = np.where(~padded[:-1] & padded[1:])[0] + y_top
        ends = np.where(padded[:-1] & ~padded[1:])[0] + y_top
        vert_segments = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= 12]

        if len(vert_segments) >= 6:
            # Keep the 6 largest segments sorted top-to-bottom
            vert_segments = sorted(vert_segments, key=lambda se: se[1] - se[0], reverse=True)[:6]
            vert_segments.sort(key=lambda se: se[0])
            disc_bands: List[Tuple[int, int]] = []
            for i in range(5):
                d_start = max(y_top, vert_segments[i][1] - 4)
                d_end = min(y_bot, vert_segments[i + 1][0] + 4)
                if d_end <= d_start:
                    mid = (vert_segments[i][1] + vert_segments[i + 1][0]) // 2
                    d_start, d_end = mid - 6, mid + 6
                disc_bands.append((d_start, d_end))
            return disc_bands, len(vert_segments)

        # Fallback: uniform 5-level anatomical division
        span = max(50, y_bot - y_top)
        step = span / 6.0
        disc_bands = [
            (int(y_top + (i + 0.75) * step), int(y_top + (i + 1.25) * step))
            for i in range(5)
        ]
        return disc_bands, len(vert_segments)

    def _segment_otsu_morph(
        self, blurred: np.ndarray, canal_x0: int, canal_x1: int, y_top: int, y_bot: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Algorithm 1: Background-calibrated Otsu thresholding + morphological cleanup."""
        bg_mean = float(blurred[:, : max(15, canal_x0 // 10)].mean())
        roi = blurred[y_top:y_bot, canal_x0:canal_x1]

        # Local Otsu on canal ROI combined with background-relative floor
        otsu_val, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        effective_thresh = max(bg_mean + 16.0, min(float(otsu_val), bg_mean + 35.0))
        canal_roi_mask = (roi > effective_thresh).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
        canal_roi_mask = cv2.morphologyEx(canal_roi_mask, cv2.MORPH_CLOSE, kernel)
        canal_roi_mask = cv2.morphologyEx(canal_roi_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        canal_mask = np.zeros_like(blurred, dtype=np.uint8)
        canal_mask[y_top:y_bot, canal_x0:canal_x1] = canal_roi_mask

        _, vert_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return canal_mask, vert_mask

    def _segment_kmeans(
        self, blurred: np.ndarray, canal_x0: int, canal_x1: int, y_top: int, y_bot: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Algorithm 2: Unsupervised K-Means clustering (k=4) on image intensities."""
        pixels = blurred.reshape(-1, 1).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, centers = cv2.kmeans(
            pixels, 4, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )
        centers_flat = centers.flatten()
        bg_cluster = int(np.argmin(centers_flat))
        vert_cluster = int(np.argmax(centers_flat))

        label_img = labels.reshape(blurred.shape)
        fg_mask = (label_img != bg_cluster).astype(np.uint8) * 255
        vert_mask = (label_img == vert_cluster).astype(np.uint8) * 255

        canal_mask = np.zeros_like(blurred, dtype=np.uint8)
        roi_fg = fg_mask[y_top:y_bot, canal_x0:canal_x1]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
        roi_fg = cv2.morphologyEx(roi_fg, cv2.MORPH_CLOSE, kernel)
        canal_mask[y_top:y_bot, canal_x0:canal_x1] = roi_fg
        return canal_mask, vert_mask

    def _segment_adaptive_watershed(
        self, blurred: np.ndarray, canal_x0: int, canal_x1: int, y_top: int, y_bot: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Algorithm 3: Adaptive thresholding + Distance Transform + OpenCV Watershed."""
        bg_mean = float(blurred[:, : max(15, canal_x0 // 10)].mean())
        roi = blurred[y_top:y_bot, canal_x0:canal_x1]

        # Initial foreground seed via background-aware adaptive gate
        fg_binary = (roi > (bg_mean + 16.0)).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN, kernel, iterations=1)
        sure_bg = cv2.dilate(opening, kernel, iterations=2)

        dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        max_dist = float(dist.max()) if dist.size > 0 else 0.0
        _, sure_fg = cv2.threshold(dist, 0.35 * max_dist, 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        roi_bgr = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(roi_bgr, markers)
        ws_mask = np.where(markers > 1, 255, 0).astype(np.uint8)

        canal_mask = np.zeros_like(blurred, dtype=np.uint8)
        canal_mask[y_top:y_bot, canal_x0:canal_x1] = ws_mask
        _, vert_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return canal_mask, vert_mask

    def segment_and_extract(self, image_path: str | Path) -> SegmentationResult:
        """
        Run the configured segmentation algorithm on an MRI image and extract
        disc-level morphometric features compatible with `DiscLevelMorphometry`.
        """
        t0 = time.perf_counter()
        raw_img, blurred = self._load_and_denoise(image_path)
        x_left, x_right, y_top, y_bot = self._find_vertebral_column_bounds(blurred)
        disc_bands, vert_count = self._localize_disc_bands(blurred, x_left, x_right, y_top, y_bot)

        # Posterior spinal canal sits immediately to the right of the vertebral bodies
        canal_x0 = max(x_right - 2, int(blurred.shape[1] * 0.82))
        canal_x1 = min(blurred.shape[1] - 4, canal_x0 + 34)

        if self.algorithm == "otsu_morph":
            canal_mask, vert_mask = self._segment_otsu_morph(blurred, canal_x0, canal_x1, y_top, y_bot)
        elif self.algorithm == "kmeans":
            canal_mask, vert_mask = self._segment_kmeans(blurred, canal_x0, canal_x1, y_top, y_bot)
        else:
            canal_mask, vert_mask = self._segment_adaptive_watershed(blurred, canal_x0, canal_x1, y_top, y_bot)

        # Reference intensities for CSF normalization
        bg_mean = float(blurred[:, : max(15, x_left // 2)].mean())
        vert_mean = float(blurred[y_top:y_bot, x_left:x_right].mean())
        intensity_span = max(25.0, vert_mean - bg_mean)

        level_metrics: List[LevelSegmentationMetrics] = []
        confidences: List[float] = []

        for idx, level_name in enumerate(DISC_LEVELS):
            ys, ye = disc_bands[idx]
            band_mask = canal_mask[ys:ye, canal_x0:canal_x1] > 0
            band_img = blurred[ys:ye, canal_x0:canal_x1]

            row_widths = band_mask.sum(axis=1)
            width_px = float(np.mean(row_widths)) if len(row_widths) > 0 else 0.0
            mean_intensity = float(band_img[band_mask].mean()) if band_mask.any() else bg_mean

            # Physical morphometry conversion (circular dural sac cross-section: pi/4 * d^2)
            ap_mm = round(max(2.5, width_px * self.PX_TO_MM), 2)
            area_mm2 = round((math.pi / 4.0) * (ap_mm ** 2), 1)
            csf_floor = bg_mean + 22.0
            csf_span = max(25.0, vert_mean - csf_floor)
            csf_ratio = round(
                float(np.clip((mean_intensity - csf_floor) / csf_span, 0.0, 1.0)), 2
            )

            # Derive Schizas & Lee supporting morphological indicators from segmented canal
            rootlets_individualized = csf_ratio >= 0.28 and ap_mm >= 8.5
            posterior_fat_present = csf_ratio >= 0.14 or ap_mm >= 6.5
            subarticular_mm = round(max(1.0, ap_mm * 0.34), 2)

            if ap_mm < 7.5 and csf_ratio < 0.20:
                fat_oblit, collapsed = 4, True
            elif ap_mm < 11.8 or csf_ratio < 0.45:
                fat_oblit, collapsed = 2, False
            else:
                fat_oblit, collapsed = 0, False

            # Confidence / Quality gate: mask continuity + contrast SNR
            continuity = float(np.mean(row_widths > 0)) if len(row_widths) > 0 else 0.0
            snr = float(np.clip((mean_intensity - bg_mean) / 60.0, 0.2, 1.0))
            conf = round(0.55 * continuity + 0.45 * snr, 3)
            confidences.append(conf)

            level_metrics.append(
                LevelSegmentationMetrics(
                    level=level_name,
                    y_start=ys,
                    y_end=ye,
                    canal_width_px=round(width_px, 2),
                    canal_mean_intensity=round(mean_intensity, 1),
                    ap_canal_diameter_mm=ap_mm,
                    dural_sac_area_mm2=area_mm2,
                    csf_to_rootlet_ratio=csf_ratio,
                    rootlets_individualized=rootlets_individualized,
                    posterior_epidural_fat_present=posterior_fat_present,
                    subarticular_recess_mm=subarticular_mm,
                    left_foramen_fat_oblit_dirs=fat_oblit,
                    left_nerve_root_collapsed=collapsed,
                    right_foramen_fat_oblit_dirs=fat_oblit,
                    right_nerve_root_collapsed=collapsed,
                    confidence=conf,
                )
            )

        overall_conf = round(float(np.mean(confidences)) if confidences else 0.0, 3)
        gate_passed = overall_conf >= self.MIN_CONFIDENCE_GATE and vert_count >= 4
        quality_notes = (
            f"Quality gate PASSED (confidence={overall_conf:.3f}, vertebrae={vert_count})."
            if gate_passed
            else f"Quality gate FLAGGED for radiologist review (confidence={overall_conf:.3f}, vertebrae={vert_count})."
        )
        runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return SegmentationResult(
            image_path=str(image_path),
            algorithm=self.algorithm,
            image_shape=(int(raw_img.shape[0]), int(raw_img.shape[1])),
            vertebra_count_detected=vert_count,
            overall_confidence=overall_conf,
            quality_gate_passed=gate_passed,
            quality_notes=quality_notes,
            runtime_ms=runtime_ms,
            level_metrics=level_metrics,
            canal_mask=canal_mask,
            vertebra_mask=vert_mask,
        )


def compare_algorithms(image_path: str | Path) -> Dict[str, SegmentationResult]:
    """Run all three segmentation algorithms on a single MRI slice for side-by-side comparison."""
    results: Dict[str, SegmentationResult] = {}
    for algo in ("otsu_morph", "kmeans", "adaptive_watershed"):
        engine = SpineSegmentationEngine(algorithm=algo)  # type: ignore[arg-type]
        results[algo] = engine.segment_and_extract(image_path)
    return results
