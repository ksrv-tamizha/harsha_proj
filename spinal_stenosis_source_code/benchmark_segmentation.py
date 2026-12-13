"""
Benchmark & End-to-End Verification Script
==========================================
Evaluates all three segmentation algorithms (`otsu_morph`, `kmeans`,
`adaptive_watershed`) integrated into `LocalizationAgent` across all
180 MRI images in `DataSet/{mild, moderate, severe}` through the full
6-agent `SpinalStenosisOrchestrator` pipeline.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, List

from spinal_stenosis_multi_agent import PatientCase, SpinalStenosisOrchestrator

EXPECTED_MAP = {
    "mild": "Normal/Mild",
    "moderate": "Moderate",
    "severe": "Severe",
}


def run_benchmark(dataset_root: Path) -> None:
    orchestrator = SpinalStenosisOrchestrator()
    algorithms = ["otsu_morph", "kmeans", "adaptive_watershed"]

    print("=" * 78)
    print("SEGMENTATION ALGORITHM BENCHMARK ON 180 DATASET IMAGES (FULL 6-AGENT PIPELINE)")
    print("=" * 78)

    for algo in algorithms:
        correct = 0
        total = 0
        gate_passed = 0
        runtimes: List[float] = []
        confs: List[float] = []
        ap_by_class: Dict[str, List[float]] = {k: [] for k in EXPECTED_MAP}

        for cls_name, expected_sev in EXPECTED_MAP.items():
            files = sorted(glob.glob(str(dataset_root / cls_name / "*.png")))
            for idx, img_path in enumerate(files):
                case = PatientCase(
                    patient_id=f"{cls_name.upper()}-{idx+1:03d}",
                    age=55,
                    sex="M",
                    chief_complaint="Lower back pain evaluation",
                    vas_pain_score=5,
                    odi_score=30,
                    neurogenic_claudication=(cls_name != "mild"),
                    radiculopathy_side="None",
                    red_flags=[],
                    mri_sequences=["T2_AXIAL", "T2_SAGITTAL"],
                    mri_image_path=img_path,
                    segmentation_algorithm=algo,
                )
                bb = orchestrator.diagnose(case)
                pred = bb.final_diagnosis["overall_severity"]
                if pred == expected_sev:
                    correct += 1
                total += 1

                seg_sum = bb.segmentation_summary
                if seg_sum.get("quality_gate_passed"):
                    gate_passed += 1
                runtimes.append(float(seg_sum.get("runtime_ms", 0.0)))
                confs.append(float(seg_sum.get("overall_confidence", 0.0)))

                mean_ap = sum(f["ap_mm"] for f in bb.roi_features.values()) / max(1, len(bb.roi_features))
                ap_by_class[cls_name].append(mean_ap)

        acc = (correct / total) * 100.0 if total else 0.0
        avg_ms = sum(runtimes) / len(runtimes) if runtimes else 0.0
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        print(f"\nAlgorithm: {algo}")
        print(f"  End-to-End 3-Class Accuracy : {correct}/{total} ({acc:.1f}%)")
        print(f"  Quality Gate Pass Rate      : {gate_passed}/{total} ({(gate_passed/total)*100:.1f}%)")
        print(f"  Mean Confidence             : {avg_conf:.3f}")
        print(f"  Mean Runtime / Image        : {avg_ms:.2f} ms")
        for cls_name in EXPECTED_MAP:
            vals = ap_by_class[cls_name]
            print(f"    {cls_name:8s} mean AP diameter : {sum(vals)/len(vals):.2f} mm")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "DataSet"
    run_benchmark(root)
