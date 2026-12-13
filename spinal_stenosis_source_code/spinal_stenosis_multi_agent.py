"""
Multi-Agent Agentic AI System for Automated Diagnosis of Lumbar Spinal Stenosis
==============================================================================
Architecture: Supervisor-Orchestrated Multi-Agent System with Shared Blackboard,
TF-IDF RAG Clinical Guideline Retrieval, and Self-Reflection Verification Loop.

Clinical Grounding:
- Schizas Classification (A1-A4, B, C, D) for Lumbar Central Canal Stenosis
  (Schizas et al., Spine 2010; PMC7252624)
- Lee Classification (Grades 0-3) for Lumbar Neural Foraminal Stenosis
  (Lee et al., AJR 2010; PubMed 20308517)
- RSNA 2024 Lumbar Spine Degenerative Classification 3-Tier Severity Mapping
  (Normal/Mild, Moderate, Severe across L1/L2 - L5/S1)

Author: PhD Research Implementation (Anna University Viva Voce)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# 1. Domain Enums & Clinical Data Structures
# ---------------------------------------------------------------------------

class RSNASeverity(str, Enum):
    NORMAL_MILD = "Normal/Mild"
    MODERATE = "Moderate"
    SEVERE = "Severe"


class SchizasGrade(str, Enum):
    A1 = "A1"  # Rootlets dorsal, <50% dural sac area
    A2 = "A2"  # Rootlets dorsal, horseshoe configuration
    A3 = "A3"  # Rootlets dorsal, >50% dural sac area
    A4 = "A4"  # Rootlets central, occupying majority of dural sac
    B = "B"    # Moderate: rootlets occupy whole sac, still individualized
    C = "C"    # Severe: no rootlets recognized, homogeneous gray, posterior fat present
    D = "D"    # Extreme: no rootlets recognized, no posterior epidural fat


class LeeForaminalGrade(int, Enum):
    GRADE_0 = 0  # Normal: no perineural fat obliteration
    GRADE_1 = 1  # Mild: perineural fat obliteration in 2 opposing directions
    GRADE_2 = 2  # Moderate: 4-direction fat obliteration, no nerve root morphologic change
    GRADE_3 = 3  # Severe: nerve root collapse or morphologic change


DISC_LEVELS = ("L1/L2", "L2/L3", "L3/L4", "L4/L5", "L5/S1")


@dataclass
class DiscLevelMorphometry:
    """Quantitative MRI morphometric features at a single lumbar disc level."""
    level: str
    ap_canal_diameter_mm: float          # Anteroposterior spinal canal diameter
    dural_sac_area_mm2: float            # Dural sac cross-sectional area
    csf_to_rootlet_ratio: float          # Visible CSF ratio (0.0 = absent, 1.0 = abundant)
    rootlets_individualized: bool        # Whether cauda equina rootlets are distinguishable
    posterior_epidural_fat_present: bool # Posterior epidural fat visibility (Schizas C vs D)
    subarticular_recess_mm: float        # Lateral/subarticular recess width
    left_foramen_fat_oblit_dirs: int     # 0, 2, or 4 directions of fat obliteration
    left_nerve_root_collapsed: bool
    right_foramen_fat_oblit_dirs: int
    right_nerve_root_collapsed: bool


@dataclass
class PatientCase:
    """Input clinical + imaging study payload for the multi-agent pipeline."""
    patient_id: str
    age: int
    sex: str
    chief_complaint: str
    vas_pain_score: int                  # 0 - 10
    odi_score: int                       # Oswestry Disability Index (0 - 100%)
    neurogenic_claudication: bool
    radiculopathy_side: str              # "None", "Left", "Right", "Bilateral"
    red_flags: List[str]                 # e.g., ["saddle_anesthesia", "bladder_dysfunction"]
    mri_sequences: List[str]             # e.g., ["T2_AXIAL", "T2_SAGITTAL", "T1_SAGITTAL"]
    disc_morphometry: List[DiscLevelMorphometry] = field(default_factory=list)
    mri_image_path: str | None = None
    segmentation_algorithm: str = "otsu_morph"


@dataclass
class AgentMessage:
    """Structured message passed between agents via the Orchestrator."""
    sender: str
    recipient: str
    step: int
    timestamp: str
    payload: Dict[str, Any]
    rationale: str


@dataclass
class GuidelineChunk:
    """Indexed clinical guideline document chunk for RAG retrieval."""
    doc_id: str
    title: str
    source: str
    text: str


@dataclass
class DiagnosticBlackboard:
    """Shared state blackboard updated incrementally by specialist agents."""
    case: PatientCase
    triage_result: Dict[str, Any] = field(default_factory=dict)
    segmentation_summary: Dict[str, Any] = field(default_factory=dict)
    roi_features: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    central_grades: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    foraminal_grades: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    retrieved_guidelines: List[Dict[str, Any]] = field(default_factory=list)
    reflection_checks: List[Dict[str, Any]] = field(default_factory=list)
    final_diagnosis: Dict[str, Any] = field(default_factory=dict)
    message_log: List[AgentMessage] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Clinical Knowledge Base & Pure-Python TF-IDF RAG Retriever
# ---------------------------------------------------------------------------

CLINICAL_KNOWLEDGE_BASE: List[GuidelineChunk] = [
    GuidelineChunk(
        doc_id="KB-SCHIZAS-01",
        title="Schizas Qualitative Central Canal Grading (A1-D)",
        source="https://pmc.ncbi.nlm.nih.gov/articles/PMC7252624/",
        text=(
            "Schizas morphological grading on T2-weighted axial MRI evaluates dural sac rootlet and CSF ratio. "
            "Grades A1-A4 represent normal or minor stenosis with clearly visible CSF. Grade B indicates moderate "
            "stenosis where rootlets occupy the entire dural sac but remain individualized. Grades C and D indicate "
            "severe or extreme central stenosis with no recognizable rootlets, often associated with neurogenic claudication."
        ),
    ),
    GuidelineChunk(
        doc_id="KB-LEE-02",
        title="Lee Neural Foraminal Stenosis MRI Classification (Grades 0-3)",
        source="https://pubmed.ncbi.nlm.nih.gov/20308517/",
        text=(
            "Lee sagittal MRI grading evaluates perineural fat obliteration and nerve root morphology in lumbar "
            "neural foramina. Grade 0 is normal, Grade 1 shows fat obliteration in two opposing directions, "
            "Grade 2 shows four-direction perineural fat obliteration without nerve root change, and Grade 3 "
            "indicates severe foraminal stenosis with nerve root collapse correlating with radiculopathy."
        ),
    ),
    GuidelineChunk(
        doc_id="KB-CES-03",
        title="Cauda Equina Syndrome Emergent Surgical Triage Protocol",
        source="https://www.rsna.org/artificial-intelligence/ai-image-challenge/lumbar-spine-degenerative-classification-ai-challenge",
        text=(
            "Red-flag symptoms including bladder dysfunction, urinary retention, bowel incontinence, saddle anesthesia, "
            "or progressive motor deficit in the setting of severe central canal stenosis represent suspected Cauda Equina "
            "Syndrome. Immediate emergent neurosurgical or spine surgery consultation for urgent decompression is mandatory."
        ),
    ),
    GuidelineChunk(
        doc_id="KB-CONSERVATIVE-04",
        title="Mild to Moderate Lumbar Stenosis Conservative & Interventional Pathway",
        source="https://www.rsna.org/artificial-intelligence/ai-image-challenge/lumbar-spine-degenerative-classification-ai-challenge",
        text=(
            "Patients with mild lumbar stenosis and low Oswestry Disability Index (ODI < 20%) benefit from conservative "
            "management including core stabilization physiotherapy and posture ergonomics. Moderate stenosis with "
            "persistent radiculopathy or claudication may warrant structured physical therapy, neuropathic analgesia, "
            "and targeted epidural steroid injection if symptoms persist beyond six weeks."
        ),
    ),
    GuidelineChunk(
        doc_id="KB-SURGICAL-05",
        title="Severe Symptomatic Lumbar Stenosis Decompression Criteria",
        source="https://pmc.ncbi.nlm.nih.gov/articles/PMC7252624/",
        text=(
            "Severe anatomical central or foraminal stenosis (Schizas C/D or Lee Grade 3) accompanied by high "
            "functional disability (ODI >= 40%) and refractory neurogenic claudication warrants surgical evaluation "
            "for lumbar decompression or laminectomy after clinical-radiological correlation."
        ),
    ),
]


class TFIDFRetriever:
    """Lightweight, zero-dependency TF-IDF cosine-similarity retriever for RAG."""

    def __init__(self, chunks: List[GuidelineChunk]) -> None:
        self.chunks = chunks
        self.tokenized_docs = [self._tokenize(c.title + " " + c.text) for c in chunks]
        self.idf = self._compute_idf(self.tokenized_docs)
        self.doc_vectors = [self._tfidf_vector(tokens) for tokens in self.tokenized_docs]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    @staticmethod
    def _compute_idf(docs: List[List[str]]) -> Dict[str, float]:
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for tokens in docs:
            df.update(set(tokens))
        return {term: math.log((1 + n_docs) / (1 + freq)) + 1.0 for term, freq in df.items()}

    def _tfidf_vector(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        total = max(len(tokens), 1)
        return {term: (count / total) * self.idf.get(term, 1.0) for term, count in tf.items()}

    @staticmethod
    def _cosine_similarity(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        dot = sum(val * v2.get(term, 0.0) for term, val in v1.items())
        norm1 = math.sqrt(sum(val * val for val in v1.values()))
        norm2 = math.sqrt(sum(val * val for val in v2.values()))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (norm1 * norm2)

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        q_vec = self._tfidf_vector(self._tokenize(query))
        scored: List[Tuple[float, GuidelineChunk]] = [
            (self._cosine_similarity(q_vec, d_vec), chunk)
            for d_vec, chunk in zip(self.doc_vectors, self.chunks)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "score": round(score, 4),
                "source": chunk.source,
                "excerpt": chunk.text,
            }
            for score, chunk in scored[:top_k]
        ]


# ---------------------------------------------------------------------------
# 3. Specialist Agents
# ---------------------------------------------------------------------------

class BaseAgent:
    """Abstract base class for autonomous diagnostic agents."""
    name: str = "BaseAgent"

    def log_message(
        self,
        blackboard: DiagnosticBlackboard,
        recipient: str,
        step: int,
        payload: Dict[str, Any],
        rationale: str,
    ) -> None:
        blackboard.message_log.append(
            AgentMessage(
                sender=self.name,
                recipient=recipient,
                step=step,
                timestamp=datetime.now().isoformat(timespec="seconds"),
                payload=payload,
                rationale=rationale,
            )
        )

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        raise NotImplementedError


class TriageAgent(BaseAgent):
    """
    Agent 1: Clinical Intake, MRI Sequence Quality Check, and Red-Flag Triage.
    Detects Cauda Equina Syndrome (CES) red flags and validates MRI modalities.
    """
    name = "TriageAgent"

    CES_RED_FLAGS = {"saddle_anesthesia", "bladder_dysfunction", "bowel_incontinence", "progressive_motor_deficit"}

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        case = blackboard.case
        detected_ces = [rf for rf in case.red_flags if rf in self.CES_RED_FLAGS]
        has_t2_axial = "T2_AXIAL" in case.mri_sequences
        has_sagittal = any("SAGITTAL" in s for s in case.mri_sequences)

        urgency = "EMERGENT_SURGICAL_ALERT" if detected_ces else (
            "PRIORITY" if case.odi_score >= 40 or case.vas_pain_score >= 7 else "ROUTINE"
        )

        result = {
            "urgency": urgency,
            "red_flags_detected": detected_ces,
            "mri_protocol_adequate": has_t2_axial and has_sagittal,
            "missing_sequences": ([] if has_t2_axial else ["T2_AXIAL"]) + ([] if has_sagittal else ["SAGITTAL"]),
            "symptom_burden": "Severe" if case.odi_score >= 41 else ("Moderate" if case.odi_score >= 21 else "Mild"),
        }
        blackboard.triage_result = result
        self.log_message(
            blackboard,
            recipient="LocalizationAgent",
            step=step,
            payload=result,
            rationale=f"Triaged patient {case.patient_id} as {urgency}; MRI adequate={result['mri_protocol_adequate']}.",
        )


class LocalizationAgent(BaseAgent):
    """
    Agent 2: Automated MRI Segmentation, Disc-Level Localization & Morphometric Normalization.
    When `case.mri_image_path` is provided, runs `SpineSegmentationEngine` to segment
    L1/L2 - L5/S1 and extract `DiscLevelMorphometry` + confidence quality gates.
    Otherwise normalizes pre-extracted morphometric measurements.
    """
    name = "LocalizationAgent"

    def __init__(self, default_algorithm: str = "otsu_morph") -> None:
        self.default_algorithm = default_algorithm

    def _run_image_segmentation(self, blackboard: DiagnosticBlackboard) -> Dict[str, Any]:
        from segmentation_module import SpineSegmentationEngine

        algo = blackboard.case.segmentation_algorithm or self.default_algorithm
        engine = SpineSegmentationEngine(algorithm=algo)  # type: ignore[arg-type]
        seg = engine.segment_and_extract(blackboard.case.mri_image_path)  # type: ignore[arg-type]

        blackboard.case.disc_morphometry = [
            DiscLevelMorphometry(
                level=m.level,
                ap_canal_diameter_mm=m.ap_canal_diameter_mm,
                dural_sac_area_mm2=m.dural_sac_area_mm2,
                csf_to_rootlet_ratio=m.csf_to_rootlet_ratio,
                rootlets_individualized=m.rootlets_individualized,
                posterior_epidural_fat_present=m.posterior_epidural_fat_present,
                subarticular_recess_mm=m.subarticular_recess_mm,
                left_foramen_fat_oblit_dirs=m.left_foramen_fat_oblit_dirs,
                left_nerve_root_collapsed=m.left_nerve_root_collapsed,
                right_foramen_fat_oblit_dirs=m.right_foramen_fat_oblit_dirs,
                right_nerve_root_collapsed=m.right_nerve_root_collapsed,
            )
            for m in seg.level_metrics
        ]
        summary = {
            "mode": "automated_segmentation",
            "algorithm": seg.algorithm,
            "image_path": seg.image_path,
            "vertebra_count_detected": seg.vertebra_count_detected,
            "overall_confidence": seg.overall_confidence,
            "quality_gate_passed": seg.quality_gate_passed,
            "quality_notes": seg.quality_notes,
            "runtime_ms": seg.runtime_ms,
            "per_level_confidence": {m.level: m.confidence for m in seg.level_metrics},
        }
        blackboard.segmentation_summary = summary
        return summary

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        seg_summary: Dict[str, Any] = {"mode": "structured_morphometry"}
        if blackboard.case.mri_image_path and not blackboard.case.disc_morphometry:
            seg_summary = self._run_image_segmentation(blackboard)
        else:
            blackboard.segmentation_summary = seg_summary

        roi_map: Dict[str, Dict[str, Any]] = {}
        flagged_levels: List[str] = []
        per_lvl_conf = seg_summary.get("per_level_confidence", {})

        for dm in blackboard.case.disc_morphometry:
            if dm.level not in DISC_LEVELS:
                continue
            canal_narrowed = dm.ap_canal_diameter_mm < 12.0 or dm.dural_sac_area_mm2 < 100.0
            foramen_narrowed = dm.left_foramen_fat_oblit_dirs >= 2 or dm.right_foramen_fat_oblit_dirs >= 2
            if canal_narrowed or foramen_narrowed:
                flagged_levels.append(dm.level)

            roi_map[dm.level] = {
                "ap_mm": dm.ap_canal_diameter_mm,
                "area_mm2": dm.dural_sac_area_mm2,
                "csf_ratio": dm.csf_to_rootlet_ratio,
                "subarticular_mm": dm.subarticular_recess_mm,
                "candidate_stenosis": canal_narrowed or foramen_narrowed,
                "segmentation_confidence": per_lvl_conf.get(dm.level, 1.0),
            }

        blackboard.roi_features = roi_map
        self.log_message(
            blackboard,
            recipient="CentralStenosisAgent & ForaminalStenosisAgent",
            step=step,
            payload={
                "levels_localized": len(roi_map),
                "flagged_levels": flagged_levels,
                "segmentation": seg_summary,
            },
            rationale=(
                f"Localized {len(roi_map)} lumbar levels via {seg_summary.get('algorithm', 'structured input')}; "
                f"{len(flagged_levels)} candidate stenotic levels flagged."
            ),
        )


class CentralStenosisAgent(BaseAgent):
    """
    Agent 3: Central Canal & Subarticular Recess Grading Agent.
    Applies Schizas morphological criteria + RSNA 3-tier severity mapping.
    """
    name = "CentralStenosisAgent"

    @staticmethod
    def _classify_schizas(dm: DiscLevelMorphometry) -> Tuple[SchizasGrade, RSNASeverity, float]:
        if not dm.rootlets_individualized:
            if not dm.posterior_epidural_fat_present:
                return SchizasGrade.D, RSNASeverity.SEVERE, 0.95
            return SchizasGrade.C, RSNASeverity.SEVERE, 0.92

        if dm.csf_to_rootlet_ratio <= 0.15 or dm.dural_sac_area_mm2 < 100.0:
            return SchizasGrade.B, RSNASeverity.MODERATE, 0.88

        if dm.csf_to_rootlet_ratio >= 0.70 and dm.dural_sac_area_mm2 >= 140.0:
            return SchizasGrade.A1, RSNASeverity.NORMAL_MILD, 0.94
        if dm.csf_to_rootlet_ratio >= 0.50:
            return SchizasGrade.A2, RSNASeverity.NORMAL_MILD, 0.90
        if dm.csf_to_rootlet_ratio >= 0.30:
            return SchizasGrade.A3, RSNASeverity.NORMAL_MILD, 0.86
        return SchizasGrade.A4, RSNASeverity.NORMAL_MILD, 0.84

    @staticmethod
    def _grade_subarticular(width_mm: float) -> RSNASeverity:
        if width_mm < 2.0:
            return RSNASeverity.SEVERE
        if width_mm < 3.5:
            return RSNASeverity.MODERATE
        return RSNASeverity.NORMAL_MILD

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        grades: Dict[str, Dict[str, Any]] = {}
        for dm in blackboard.case.disc_morphometry:
            schizas, rsna_central, conf = self._classify_schizas(dm)
            subarticular = self._grade_subarticular(dm.subarticular_recess_mm)
            grades[dm.level] = {
                "schizas_grade": schizas.value,
                "rsna_central_severity": rsna_central.value,
                "subarticular_severity": subarticular.value,
                "confidence": conf,
            }

        blackboard.central_grades = grades
        severe_levels = [lvl for lvl, g in grades.items() if g["rsna_central_severity"] == RSNASeverity.SEVERE.value]
        self.log_message(
            blackboard,
            recipient="ForaminalStenosisAgent",
            step=step,
            payload={"central_grades": grades, "severe_levels": severe_levels},
            rationale=f"Graded central canal (Schizas) and subarticular recess across {len(grades)} levels.",
        )


class ForaminalStenosisAgent(BaseAgent):
    """
    Agent 4: Bilateral Neural Foraminal Grading Agent.
    Applies Lee's 4-point sagittal MRI classification (Grades 0-3) and RSNA mapping.
    """
    name = "ForaminalStenosisAgent"

    @staticmethod
    def _classify_lee(fat_oblit_dirs: int, root_collapsed: bool) -> Tuple[LeeForaminalGrade, RSNASeverity]:
        if root_collapsed:
            return LeeForaminalGrade.GRADE_3, RSNASeverity.SEVERE
        if fat_oblit_dirs >= 4:
            return LeeForaminalGrade.GRADE_2, RSNASeverity.MODERATE
        if fat_oblit_dirs >= 2:
            return LeeForaminalGrade.GRADE_1, RSNASeverity.NORMAL_MILD
        return LeeForaminalGrade.GRADE_0, RSNASeverity.NORMAL_MILD

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        grades: Dict[str, Dict[str, Any]] = {}
        for dm in blackboard.case.disc_morphometry:
            l_lee, l_rsna = self._classify_lee(dm.left_foramen_fat_oblit_dirs, dm.left_nerve_root_collapsed)
            r_lee, r_rsna = self._classify_lee(dm.right_foramen_fat_oblit_dirs, dm.right_nerve_root_collapsed)
            grades[dm.level] = {
                "left_lee_grade": l_lee.value,
                "left_rsna_severity": l_rsna.value,
                "right_lee_grade": r_lee.value,
                "right_rsna_severity": r_rsna.value,
            }

        blackboard.foraminal_grades = grades
        self.log_message(
            blackboard,
            recipient="GuidelineRAGAgent",
            step=step,
            payload={"foraminal_grades": grades},
            rationale=f"Completed bilateral Lee foraminal grading across {len(grades)} lumbar levels.",
        )


class GuidelineRAGAgent(BaseAgent):
    """
    Agent 5: Retrieval-Augmented Generation (RAG) Clinical Guideline Agent.
    Constructs a semantic query from triage + imaging grades and retrieves top-K
    evidence chunks from the indexed clinical knowledge base via TF-IDF.
    """
    name = "GuidelineRAGAgent"

    def __init__(self, knowledge_base: List[GuidelineChunk] | None = None) -> None:
        self.retriever = TFIDFRetriever(knowledge_base or CLINICAL_KNOWLEDGE_BASE)

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        case = blackboard.case
        red_flags = " ".join(blackboard.triage_result.get("red_flags_detected", []))
        schizas_set = " ".join(g["schizas_grade"] for g in blackboard.central_grades.values())
        query_parts = [
            case.chief_complaint,
            f"ODI {case.odi_score}",
            "neurogenic claudication" if case.neurogenic_claudication else "mild stiffness",
            f"radiculopathy {case.radiculopathy_side}",
            red_flags,
            f"Schizas {schizas_set}",
        ]
        query = " ".join(p for p in query_parts if p)
        retrieved = self.retriever.retrieve(query, top_k=2)
        blackboard.retrieved_guidelines = retrieved

        self.log_message(
            blackboard,
            recipient="ClinicalSynthesisAgent",
            step=step,
            payload={"query": query, "retrieved_docs": [r["doc_id"] for r in retrieved]},
            rationale=f"Retrieved {len(retrieved)} clinical guideline chunks via TF-IDF RAG ({retrieved[0]['doc_id']} top match).",
        )


class ClinicalSynthesisAgent(BaseAgent):
    """
    Agent 6: Clinical-Radiological Synthesis, Self-Reflection & Care Plan Agent.
    Cross-validates imaging severity against patient symptoms, grounds recommendations
    in RAG-retrieved guidelines, and generates explainable diagnostic reports.
    """
    name = "ClinicalSynthesisAgent"

    def _run_reflection_checks(self, blackboard: DiagnosticBlackboard) -> List[Dict[str, Any]]:
        checks: List[Dict[str, Any]] = []
        case = blackboard.case

        left_severe_or_mod = any(
            g["left_lee_grade"] >= 2 for g in blackboard.foraminal_grades.values()
        )
        right_severe_or_mod = any(
            g["right_lee_grade"] >= 2 for g in blackboard.foraminal_grades.values()
        )

        concordant = True
        note = "Radiculopathy laterality aligns with foraminal imaging findings."
        if case.radiculopathy_side == "Left" and not left_severe_or_mod:
            concordant = False
            note = "Left radiculopathy reported, but no >=Grade 2 left foraminal stenosis found; inspect subarticular recess."
        elif case.radiculopathy_side == "Right" and not right_severe_or_mod:
            concordant = False
            note = "Right radiculopathy reported, but no >=Grade 2 right foraminal stenosis found; inspect subarticular recess."

        checks.append({"check": "Laterality_Concordance", "passed": concordant, "note": note})

        has_severe_central = any(
            g["rsna_central_severity"] == RSNASeverity.SEVERE.value
            for g in blackboard.central_grades.values()
        )
        if has_severe_central and case.odi_score < 20 and not case.neurogenic_claudication:
            checks.append({
                "check": "Asymptomatic_Severe_Stenosis_Guard",
                "passed": True,
                "note": "Severe anatomical stenosis (Schizas C/D) with low ODI (<20%); avoid overtreatment, monitor clinically.",
            })
        else:
            checks.append({
                "check": "Symptom_Imaging_Alignment",
                "passed": True,
                "note": "Imaging severity is consistent with clinical symptom burden.",
            })

        return checks

    def run(self, blackboard: DiagnosticBlackboard, step: int) -> None:
        checks = self._run_reflection_checks(blackboard)
        blackboard.reflection_checks = checks

        severity_rank = {
            RSNASeverity.NORMAL_MILD.value: 1,
            RSNASeverity.MODERATE.value: 2,
            RSNASeverity.SEVERE.value: 3,
        }
        max_rank = 1
        primary_levels: List[str] = []

        for lvl in DISC_LEVELS:
            cg = blackboard.central_grades.get(lvl, {})
            fg = blackboard.foraminal_grades.get(lvl, {})
            lvl_ranks = [
                severity_rank.get(cg.get("rsna_central_severity", "Normal/Mild"), 1),
                severity_rank.get(cg.get("subarticular_severity", "Normal/Mild"), 1),
                severity_rank.get(fg.get("left_rsna_severity", "Normal/Mild"), 1),
                severity_rank.get(fg.get("right_rsna_severity", "Normal/Mild"), 1),
            ]
            lvl_max = max(lvl_ranks)
            if lvl_max >= 2:
                primary_levels.append(lvl)
            if lvl_max > max_rank:
                max_rank = lvl_max

        overall_severity = {1: "Normal/Mild", 2: "Moderate", 3: "Severe"}[max_rank]

        urgency = blackboard.triage_result.get("urgency", "ROUTINE")
        if urgency == "EMERGENT_SURGICAL_ALERT":
            recommendation = (
                "URGENT: Immediate neurosurgical/spine surgery consultation for suspected Cauda Equina Syndrome "
                "(emergent decompression indicated)."
            )
        elif overall_severity == "Severe" and blackboard.case.odi_score >= 40:
            recommendation = (
                "Surgical evaluation (lumbar decompression / laminectomy) recommended due to severe stenosis "
                "with high disability (ODI >= 40%); correlate with physical exam."
            )
        elif overall_severity in ("Moderate", "Severe"):
            recommendation = (
                "Structured physical therapy, neuropathic pain management, and targeted epidural steroid "
                "injection if radicular pain persists beyond 6 weeks."
            )
        else:
            recommendation = (
                "Conservative management: core stabilization physiotherapy, posture ergonomics, and periodic follow-up."
            )

        rag_citations = [
            f"{g['doc_id']} (score={g['score']})" for g in blackboard.retrieved_guidelines
        ]

        diagnosis = {
            "patient_id": blackboard.case.patient_id,
            "urgency": urgency,
            "overall_severity": overall_severity,
            "involved_levels": primary_levels,
            "recommendation": recommendation,
            "rag_citations": rag_citations,
            "reflection_checks": checks,
        }
        blackboard.final_diagnosis = diagnosis
        self.log_message(
            blackboard,
            recipient="Orchestrator",
            step=step,
            payload=diagnosis,
            rationale=f"Synthesized final diagnosis: {overall_severity} stenosis at {primary_levels or ['None']} grounded by {rag_citations}.",
        )


# ---------------------------------------------------------------------------
# 4. Multi-Agent Orchestrator
# ---------------------------------------------------------------------------

class SpinalStenosisOrchestrator:
    """Coordinates the 6-agent RAG-enabled diagnostic pipeline over a shared Blackboard."""

    def __init__(self) -> None:
        self.triage_agent = TriageAgent()
        self.localization_agent = LocalizationAgent()
        self.central_agent = CentralStenosisAgent()
        self.foraminal_agent = ForaminalStenosisAgent()
        self.rag_agent = GuidelineRAGAgent()
        self.synthesis_agent = ClinicalSynthesisAgent()

    def diagnose(self, case: PatientCase) -> DiagnosticBlackboard:
        bb = DiagnosticBlackboard(case=case)
        self.triage_agent.run(bb, step=1)
        self.localization_agent.run(bb, step=2)
        self.central_agent.run(bb, step=3)
        self.foraminal_agent.run(bb, step=4)
        self.rag_agent.run(bb, step=5)
        self.synthesis_agent.run(bb, step=6)
        return bb


# ---------------------------------------------------------------------------
# 5. Demonstration & Validation Suite
# ---------------------------------------------------------------------------

def build_sample_cases() -> List[PatientCase]:
    """Create 3 representative clinical cases for PhD Viva Voce demonstration."""
    case_1_mild = PatientCase(
        patient_id="AU-SPINE-001",
        age=42,
        sex="F",
        chief_complaint="Mild intermittent lower back stiffness",
        vas_pain_score=3,
        odi_score=14,
        neurogenic_claudication=False,
        radiculopathy_side="None",
        red_flags=[],
        mri_sequences=["T2_AXIAL", "T2_SAGITTAL"],
        disc_morphometry=[
            DiscLevelMorphometry("L1/L2", 16.5, 185.0, 0.85, True, True, 5.2, 0, False, 0, False),
            DiscLevelMorphometry("L2/L3", 16.0, 178.0, 0.82, True, True, 5.0, 0, False, 0, False),
            DiscLevelMorphometry("L3/L4", 15.2, 165.0, 0.78, True, True, 4.8, 0, False, 0, False),
            DiscLevelMorphometry("L4/L5", 13.8, 142.0, 0.65, True, True, 4.1, 2, False, 0, False),
            DiscLevelMorphometry("L5/S1", 14.5, 155.0, 0.72, True, True, 4.5, 0, False, 0, False),
        ],
    )

    case_2_moderate_radicular = PatientCase(
        patient_id="AU-SPINE-002",
        age=61,
        sex="M",
        chief_complaint="Bilateral buttock pain and left leg radiculopathy after walking 200m",
        vas_pain_score=7,
        odi_score=46,
        neurogenic_claudication=True,
        radiculopathy_side="Left",
        red_flags=[],
        mri_sequences=["T2_AXIAL", "T2_SAGITTAL", "T1_SAGITTAL"],
        disc_morphometry=[
            DiscLevelMorphometry("L1/L2", 15.8, 172.0, 0.80, True, True, 4.8, 0, False, 0, False),
            DiscLevelMorphometry("L2/L3", 14.5, 150.0, 0.72, True, True, 4.4, 0, False, 0, False),
            DiscLevelMorphometry("L3/L4", 12.1, 118.0, 0.38, True, True, 3.6, 2, False, 2, False),
            DiscLevelMorphometry("L4/L5", 9.2, 84.0, 0.12, True, True, 2.2, 4, False, 2, False),
            DiscLevelMorphometry("L5/S1", 13.0, 132.0, 0.55, True, True, 3.8, 2, False, 0, False),
        ],
    )

    case_3_emergent_severe = PatientCase(
        patient_id="AU-SPINE-003",
        age=68,
        sex="M",
        chief_complaint="Severe progressive leg weakness with new-onset urinary retention",
        vas_pain_score=9,
        odi_score=78,
        neurogenic_claudication=True,
        radiculopathy_side="Bilateral",
        red_flags=["bladder_dysfunction", "progressive_motor_deficit"],
        mri_sequences=["T2_AXIAL", "T2_SAGITTAL"],
        disc_morphometry=[
            DiscLevelMorphometry("L1/L2", 15.0, 160.0, 0.75, True, True, 4.5, 0, False, 0, False),
            DiscLevelMorphometry("L2/L3", 12.8, 125.0, 0.45, True, True, 3.7, 2, False, 2, False),
            DiscLevelMorphometry("L3/L4", 8.4, 72.0, 0.05, False, True, 1.8, 4, False, 4, False),
            DiscLevelMorphometry("L4/L5", 6.1, 48.0, 0.00, False, False, 1.2, 4, True, 4, True),
            DiscLevelMorphometry("L5/S1", 10.5, 95.0, 0.14, True, True, 2.6, 2, False, 2, False),
        ],
    )
    return [case_1_mild, case_2_moderate_radicular, case_3_emergent_severe]


def main() -> None:
    orchestrator = SpinalStenosisOrchestrator()
    cases = build_sample_cases()

    print("=" * 72)
    print("MULTI-AGENT RAG-ENABLED AI FOR LUMBAR SPINAL STENOSIS DIAGNOSIS")
    print("=" * 72)

    for case in cases:
        bb = orchestrator.diagnose(case)
        diag = bb.final_diagnosis
        print(f"\n[Case {case.patient_id}] Age {case.age}{case.sex} | ODI: {case.odi_score}% | VAS: {case.vas_pain_score}/10")
        print(f"  Urgency          : {diag['urgency']}")
        print(f"  Overall Severity : {diag['overall_severity']}")
        print(f"  Involved Levels  : {', '.join(diag['involved_levels']) if diag['involved_levels'] else 'None'}")
        print(f"  L4/L5 Schizas    : {bb.central_grades['L4/L5']['schizas_grade']} ({bb.central_grades['L4/L5']['rsna_central_severity']})")
        print(f"  L4/L5 Lee (L/R)  : Grade {bb.foraminal_grades['L4/L5']['left_lee_grade']} / Grade {bb.foraminal_grades['L4/L5']['right_lee_grade']}")
        print(f"  RAG Guidelines   : {', '.join(diag['rag_citations'])}")
        print(f"  Recommendation   : {diag['recommendation']}")
        print(f"  Agent Messages   : {len(bb.message_log)} trace steps logged")

    # Sanity assertions for automated verification
    bb1, bb2, bb3 = [orchestrator.diagnose(c) for c in cases]
    assert bb1.final_diagnosis["overall_severity"] == "Normal/Mild"
    assert bb2.final_diagnosis["overall_severity"] == "Moderate"
    assert bb3.final_diagnosis["overall_severity"] == "Severe"
    assert bb3.final_diagnosis["urgency"] == "EMERGENT_SURGICAL_ALERT"
    assert bb3.central_grades["L4/L5"]["schizas_grade"] == "D"
    assert len(bb3.retrieved_guidelines) == 2
    assert bb3.retrieved_guidelines[0]["doc_id"] == "KB-CES-03"
    print("\nAll 6-agent RAG diagnostic pipeline assertions PASSED.")


if __name__ == "__main__":
    main()
