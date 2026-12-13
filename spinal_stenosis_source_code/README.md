# Multi-Agent RAG AI for Lumbar Spinal Stenosis Diagnosis

## Included Files
- `spinal_stenosis_multi_agent.py` — 6-agent Python implementation (`TriageAgent`, `LocalizationAgent`, `CentralStenosisAgent`, `ForaminalStenosisAgent`, `GuidelineRAGAgent`, `ClinicalSynthesisAgent`) with `DiagnosticBlackboard` and TF-IDF RAG retrieval.
- `segmentation_module.py` — Automated 2D lumbar spine segmentation & morphometric extractor (`otsu_morph`, `kmeans`, `adaptive_watershed`) integrated into `LocalizationAgent`.
- `benchmark_segmentation.py` — End-to-end 180-image benchmark comparing all three segmentation algorithms across the full 6-agent pipeline.
- `spinal_stenosis_ai.html` — Self-contained interactive web application (dashboard, editable MRI inputs, X-ray/MRI upload & scan, downloadable HTML medical report, and RAG clinical chatbot).

## Quick Start
- **Python (Core Pipeline):** Run `python spinal_stenosis_multi_agent.py`
- **Python (Segmentation Benchmark):** Run `python benchmark_segmentation.py` (requires `numpy`, `opencv-python`, `pillow`)
- **Web App:** Double-click `spinal_stenosis_ai.html` to open it in any modern browser.
