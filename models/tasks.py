"""Task specifications for File Analysis, Smart Recommendation, and Budget Optimization."""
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
    suitability_weights: dict[str, float]  # sums to 1.0 over benchmark dimensions
    recommended_tier: str                  # Budget Models | Balanced Models | Premium Models
    prefers_multimodal: bool = False


OUTPUT_LENGTH_MULTIPLIERS: dict[str, float] = {
    "Short": 0.6,
    "Medium": 1.0,
    "Detailed": 1.6,
}

TASKS: list[TaskSpec] = [
    TaskSpec(
        name="Summarization",
        description="Condense PDFs, reports, or long text into concise structured summaries.",
        output_ratio=0.18,
        min_output=200,
        max_output=3_000,
        default_manual_output=800,
        suitability_weights={"Accuracy_Score": 0.35, "Reasoning_Score": 0.25, "Document_Score": 0.30, "Speed_Score": 0.10},
        recommended_tier="Balanced Models",
    ),
    TaskSpec(
        name="Question Answering",
        description="Answer targeted questions grounded in uploaded files or knowledge bases.",
        output_ratio=0.12,
        min_output=120,
        max_output=1_500,
        default_manual_output=450,
        suitability_weights={"Accuracy_Score": 0.40, "Reasoning_Score": 0.20, "Document_Score": 0.15, "Speed_Score": 0.25},
        recommended_tier="Budget Models",
    ),
    TaskSpec(
        name="Data Analysis",
        description="Analyze CSV/XLSX tables, anomalies, patterns, and quantitative metrics.",
        output_ratio=0.28,
        min_output=350,
        max_output=4_000,
        default_manual_output=1_200,
        suitability_weights={"Accuracy_Score": 0.30, "Reasoning_Score": 0.40, "Coding_Score": 0.20, "Speed_Score": 0.10},
        recommended_tier="Balanced Models",
    ),
    TaskSpec(
        name="Code Analysis",
        description="Review Python, Java, JS, or config files for bugs, complexity, and security.",
        output_ratio=0.35,
        min_output=350,
        max_output=5_000,
        default_manual_output=1_500,
        suitability_weights={"Coding_Score": 0.55, "Reasoning_Score": 0.30, "Accuracy_Score": 0.10, "Speed_Score": 0.05},
        recommended_tier="Premium Models",
    ),
    TaskSpec(
        name="Information Extraction",
        description="Extract structured entities, fields, tables, or JSON from documents.",
        output_ratio=0.22,
        min_output=200,
        max_output=3_500,
        default_manual_output=700,
        suitability_weights={"Accuracy_Score": 0.40, "Document_Score": 0.30, "Speed_Score": 0.25, "Coding_Score": 0.05},
        recommended_tier="Budget Models",
    ),
    TaskSpec(
        name="Document Understanding",
        description="Deep cross-page reasoning over complex PDFs, scanned docs, and specs.",
        output_ratio=0.25,
        min_output=350,
        max_output=4_500,
        default_manual_output=1_200,
        suitability_weights={"Document_Score": 0.45, "Reasoning_Score": 0.35, "Accuracy_Score": 0.15, "Speed_Score": 0.05},
        recommended_tier="Premium Models",
        prefers_multimodal=True,
    ),
    TaskSpec(
        name="Content Generation",
        description="Draft structured articles, documentation, reports, or new code from prompts.",
        output_ratio=0.55,
        min_output=500,
        max_output=8_000,
        default_manual_output=2_000,
        suitability_weights={"Reasoning_Score": 0.35, "Accuracy_Score": 0.30, "Coding_Score": 0.20, "Speed_Score": 0.15},
        recommended_tier="Balanced Models",
    ),
]

TASK_MAP: dict[str, TaskSpec] = {t.name: t for t in TASKS}
TASK_NAMES: list[str] = [t.name for t in TASKS]


def get_task(name: str) -> TaskSpec:
    return TASK_MAP.get(name, TASK_MAP["Summarization"])


def estimate_output_tokens(task_name: str, input_tokens: int, length_setting: str = "Medium") -> int:
    """Compute bounded output-token estimate from task, input size, and output-length preset."""
    spec = get_task(task_name)
    mult = OUTPUT_LENGTH_MULTIPLIERS.get(length_setting, 1.0)
    if input_tokens <= 0:
        return max(50, int(round(spec.default_manual_output * mult)))
    scaled = math.ceil(input_tokens * spec.output_ratio * mult)
    return max(int(spec.min_output * mult), min(int(spec.max_output * mult), scaled))
