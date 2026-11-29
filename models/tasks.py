"""Task definitions controlling output-token assumptions and recommendation weights."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    output_ratio: float
    min_output: int
    max_output: int
    default_manual_output: int
    weights: dict[str, float]  # sums to 1.0 across editorial dimensions
    prefers_multimodal: bool = False


TASKS: list[TaskSpec] = [
    TaskSpec(
        name="PDF Analysis",
        description="Analyze structure, key findings, tables, and insights across a PDF.",
        output_ratio=0.25,
        min_output=400,
        max_output=4_000,
        default_manual_output=1_200,
        weights={"Reasoning_Depth": 0.40, "Coding_Quality": 0.10, "Document_Multimodal": 0.35, "Speed_Latency": 0.15},
        prefers_multimodal=True,
    ),
    TaskSpec(
        name="Document Summarization",
        description="Condense documents into concise executive or section summaries.",
        output_ratio=0.18,
        min_output=250,
        max_output=2_500,
        default_manual_output=800,
        weights={"Reasoning_Depth": 0.35, "Coding_Quality": 0.05, "Document_Multimodal": 0.35, "Speed_Latency": 0.25},
    ),
    TaskSpec(
        name="Document Question Answering",
        description="Answer targeted questions grounded in uploaded text or documents.",
        output_ratio=0.12,
        min_output=150,
        max_output=1_500,
        default_manual_output=500,
        weights={"Reasoning_Depth": 0.40, "Coding_Quality": 0.05, "Document_Multimodal": 0.25, "Speed_Latency": 0.30},
    ),
    TaskSpec(
        name="Coding and Code Review",
        description="Inspect source code for bugs, security, refactoring, and complexity.",
        output_ratio=0.35,
        min_output=400,
        max_output=5_000,
        default_manual_output=1_500,
        weights={"Reasoning_Depth": 0.35, "Coding_Quality": 0.50, "Document_Multimodal": 0.05, "Speed_Latency": 0.10},
    ),
    TaskSpec(
        name="Code Generation",
        description="Generate new modules, tests, or implementations from specs or files.",
        output_ratio=0.60,
        min_output=600,
        max_output=8_000,
        default_manual_output=2_000,
        weights={"Reasoning_Depth": 0.30, "Coding_Quality": 0.55, "Document_Multimodal": 0.05, "Speed_Latency": 0.10},
    ),
    TaskSpec(
        name="Data Analysis",
        description="Interpret CSV/tabular datasets, trends, anomalies, and summary stats.",
        output_ratio=0.30,
        min_output=400,
        max_output=4_000,
        default_manual_output=1_200,
        weights={"Reasoning_Depth": 0.45, "Coding_Quality": 0.30, "Document_Multimodal": 0.10, "Speed_Latency": 0.15},
    ),
    TaskSpec(
        name="PDF Text Extraction",
        description="Clean, format, or restructure extracted PDF text into readable sections.",
        output_ratio=0.80,
        min_output=300,
        max_output=12_000,
        default_manual_output=1_500,
        weights={"Reasoning_Depth": 0.15, "Coding_Quality": 0.05, "Document_Multimodal": 0.40, "Speed_Latency": 0.40},
        prefers_multimodal=True,
    ),
    TaskSpec(
        name="Technical Documentation Analysis",
        description="Review specs, API docs, architecture notes, and compliance details.",
        output_ratio=0.30,
        min_output=400,
        max_output=4_500,
        default_manual_output=1_200,
        weights={"Reasoning_Depth": 0.40, "Coding_Quality": 0.25, "Document_Multimodal": 0.25, "Speed_Latency": 0.10},
    ),
    TaskSpec(
        name="Scanned Document Analysis",
        description="Analyze scanned PDFs or OCR-extracted pages where visual layout matters.",
        output_ratio=0.30,
        min_output=350,
        max_output=4_000,
        default_manual_output=1_000,
        weights={"Reasoning_Depth": 0.30, "Coding_Quality": 0.05, "Document_Multimodal": 0.55, "Speed_Latency": 0.10},
        prefers_multimodal=True,
    ),
    TaskSpec(
        name="PDF Report Generation",
        description="Draft structured reports, executive briefs, and formatted findings.",
        output_ratio=0.55,
        min_output=800,
        max_output=8_000,
        default_manual_output=2_500,
        weights={"Reasoning_Depth": 0.45, "Coding_Quality": 0.10, "Document_Multimodal": 0.30, "Speed_Latency": 0.15},
    ),
    TaskSpec(
        name="General Text Processing",
        description="General rewriting, classification, extraction, or editing of text.",
        output_ratio=0.25,
        min_output=200,
        max_output=3_000,
        default_manual_output=750,
        weights={"Reasoning_Depth": 0.30, "Coding_Quality": 0.15, "Document_Multimodal": 0.20, "Speed_Latency": 0.35},
    ),
]

TASK_MAP: dict[str, TaskSpec] = {t.name: t for t in TASKS}
TASK_NAMES: list[str] = [t.name for t in TASKS]


def get_task(name: str) -> TaskSpec:
    return TASK_MAP.get(name, TASK_MAP["General Text Processing"])


def estimate_output_tokens(task_name: str, input_tokens: int) -> int:
    """Compute a transparent, bounded output-token assumption from task + input size."""
    spec = get_task(task_name)
    if input_tokens <= 0:
        return spec.default_manual_output
    scaled = math.ceil(input_tokens * spec.output_ratio)
    return max(spec.min_output, min(spec.max_output, scaled))
