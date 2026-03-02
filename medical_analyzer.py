"""
Medical lab-value analyser.

Provides:
  - Structured extraction of lab values from OCR-scanned tables
  - Anomaly detection using reference ranges printed in the document
  - Severity classification (low / high vs normal)

All data shown comes directly from the scanned document.
"""

import re
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  REFERENCE RANGES
# ═══════════════════════════════════════════════════════════════════════════════

class ValueStatus(str, Enum):
    NORMAL = "normal"
    LOW = "low"
    HIGH = "high"
    CRITICAL_LOW = "critical_low"
    CRITICAL_HIGH = "critical_high"
    UNKNOWN = "unknown"


@dataclass
class ReferenceRange:
    """A single lab-test reference range."""
    test_name: str
    display_name: str
    unit: str
    low: Optional[float] = None
    high: Optional[float] = None
    critical_low: Optional[float] = None
    critical_high: Optional[float] = None
    category: str = "General"
    aliases: List[str] = field(default_factory=list)
    source: str = "Standard clinical ranges"
    notes: str = ""


# All reference ranges — adult, conventional units (with SI noted where helpful)
REFERENCE_RANGES: List[ReferenceRange] = [
    # ── Complete Blood Count (CBC) ────────────────────────────────────────────
    ReferenceRange("wbc", "White Blood Cells (WBC)", "10^3/µl",
                   low=4.5, high=11.0, critical_low=2.0, critical_high=30.0,
                   category="CBC",
                   aliases=["white blood cell", "leucocytes", "leukocytes", "wbc count",
                            "leucocytes", "globules blancs"]),
    ReferenceRange("rbc", "Red Blood Cells (RBC)", "10^6/µl",
                   low=4.0, high=5.5, critical_low=2.5, critical_high=7.5,
                   category="CBC",
                   aliases=["red blood cell", "erythrocytes", "rbc count",
                            "hématies", "hematies", "globules rouges"]),
    ReferenceRange("hemoglobin", "Hemoglobin (Hgb)", "g/dl",
                   low=12.0, high=17.5, critical_low=7.0, critical_high=20.0,
                   category="CBC",
                   aliases=["hgb", "hb", "haemoglobin",
                            "hémoglobine", "hemoglobine"]),
    ReferenceRange("hematocrit", "Hematocrit (Hct)", "%",
                   low=36.0, high=52.0, critical_low=20.0, critical_high=60.0,
                   category="CBC",
                   aliases=["hct", "packed cell volume", "pcv",
                            "hématocrite", "hematocrite"]),
    ReferenceRange("platelets", "Platelets", "10^3/µl",
                   low=150, high=400, critical_low=50, critical_high=1000,
                   category="CBC",
                   aliases=["plt", "thrombocytes", "platelet count",
                            "plaquettes"]),
    ReferenceRange("mcv", "Mean Corpuscular Volume (MCV)", "fl",
                   low=80, high=100, category="CBC",
                   aliases=["mean cell volume", "vgm",
                            "volume globulaire moyen"]),
    ReferenceRange("mch", "Mean Corpuscular Hemoglobin (MCH)", "pg",
                   low=27, high=33, category="CBC",
                   aliases=["tcmh",
                            "teneur corpusculaire moyenne en hémoglobine"]),
    ReferenceRange("mchc", "MCHC", "g/dl",
                   low=32, high=36, category="CBC",
                   aliases=["mean corpuscular hemoglobin concentration",
                            "ccmh", "concentration corpusculaire moyenne en hémoglobine"]),
    ReferenceRange("rdw", "Red Cell Distribution Width (RDW)", "%",
                   low=11.5, high=14.5, category="CBC",
                   aliases=["idr", "indice de distribution des globules rouges"]),
    ReferenceRange("mpv", "Mean Platelet Volume (MPV)", "fl",
                   low=7.5, high=11.5, category="CBC",
                   aliases=["vmp", "volume moyen plaquettaire"]),
    ReferenceRange("neutrophils", "Neutrophils", "%",
                   low=40, high=70, category="CBC Differential",
                   aliases=["neut", "neutrophil", "polynuclear neutrophils", "pnn"]),
    ReferenceRange("lymphocytes", "Lymphocytes", "%",
                   low=20, high=40, category="CBC Differential",
                   aliases=["lymph", "lymphocyte"]),
    ReferenceRange("monocytes", "Monocytes", "%",
                   low=2, high=8, category="CBC Differential",
                   aliases=["mono", "monocyte"]),
    ReferenceRange("eosinophils", "Eosinophils", "%",
                   low=1, high=4, category="CBC Differential",
                   aliases=["eos", "eosinophil"]),
    ReferenceRange("basophils", "Basophils", "%",
                   low=0, high=1, category="CBC Differential",
                   aliases=["baso", "basophil"]),

    # ── Basic / Comprehensive Metabolic Panel ─────────────────────────────────
    ReferenceRange("glucose", "Glucose (fasting)", "mg/dl",
                   low=70, high=100, critical_low=40, critical_high=500,
                   category="Metabolic",
                   aliases=["blood sugar", "glycemia", "glycémie", "fasting glucose", "glu"]),
    ReferenceRange("bun", "Blood Urea Nitrogen (BUN)", "mg/dl",
                   low=7, high=20, category="Metabolic",
                   aliases=["urea nitrogen", "urea", "urée"]),
    ReferenceRange("creatinine", "Creatinine", "mg/dl",
                   low=0.6, high=1.2, critical_low=None, critical_high=10.0,
                   category="Metabolic",
                   aliases=["creat", "créatinine", "creatinine"]),
    # French labs report creatinine in µmol/l
    ReferenceRange("creatinine_umol", "Creatinine (µmol/l)", "µmol/l",
                   low=44, high=80, critical_low=None, critical_high=1000,
                   category="Metabolic",
                   aliases=["créatinine (µmol)"]),
    # French labs report urée in mmol/l
    ReferenceRange("urea_mmol", "Urée (mmol/l)", "mmol/l",
                   low=2.5, high=7.5, critical_high=35.0,
                   category="Metabolic",
                   aliases=["urée"]),
    ReferenceRange("sodium", "Sodium (Na)", "mEq/l",
                   low=136, high=145, critical_low=120, critical_high=160,
                   category="Metabolic",
                   aliases=["na+", "na", "natremia", "natrémie"]),
    ReferenceRange("potassium", "Potassium (K)", "mEq/l",
                   low=3.5, high=5.0, critical_low=2.5, critical_high=6.5,
                   category="Metabolic",
                   aliases=["k+", "k", "kalemia", "kaliémie"]),
    ReferenceRange("chloride", "Chloride (Cl)", "mEq/l",
                   low=98, high=106, category="Metabolic",
                   aliases=["cl-", "cl", "chlorure"]),
    ReferenceRange("co2", "CO2 (Bicarbonate)", "mEq/l",
                   low=23, high=29, category="Metabolic",
                   aliases=["bicarbonate", "hco3", "tco2"]),
    ReferenceRange("calcium", "Calcium (Ca)", "mg/dl",
                   low=8.5, high=10.5, critical_low=6.0, critical_high=13.0,
                   category="Metabolic",
                   aliases=["ca", "ca2+", "calcemia"]),
    ReferenceRange("phosphorus", "Phosphorus", "mg/dl",
                   low=2.5, high=4.5, category="Metabolic",
                   aliases=["phosphate", "phos"]),
    ReferenceRange("magnesium", "Magnesium (Mg)", "mg/dl",
                   low=1.7, high=2.2, critical_low=1.0, critical_high=4.0,
                   category="Metabolic",
                   aliases=["mg2+", "magnésium"]),
    ReferenceRange("total_protein", "Total Protein", "g/dl",
                   low=6.0, high=8.3, category="Metabolic",
                   aliases=["protein total", "tp"]),
    # French labs report in g/L
    ReferenceRange("total_protein_gl", "Total Protein (g/L)", "g/L",
                   low=60, high=83, category="Metabolic",
                   aliases=["protéines sériques", "proteines seriques", "protéines"]),
    ReferenceRange("albumin", "Albumin", "g/dl",
                   low=3.5, high=5.5, category="Metabolic",
                   aliases=["alb"]),
    ReferenceRange("globulin", "Globulin", "g/dl",
                   low=2.0, high=3.5, category="Metabolic"),

    # ── Liver Panel ───────────────────────────────────────────────────────────
    ReferenceRange("alt", "ALT (SGPT)", "U/l",
                   low=7, high=56, category="Liver",
                   aliases=["sgpt", "alanine aminotransferase", "alanine transaminase", "gpt", "alat"]),
    ReferenceRange("ast", "AST (SGOT)", "U/l",
                   low=10, high=40, category="Liver",
                   aliases=["sgot", "aspartate aminotransferase", "aspartate transaminase", "got", "asat"]),
    ReferenceRange("alp", "Alkaline Phosphatase (ALP)", "U/l",
                   low=44, high=147, category="Liver",
                   aliases=["alkaline phosphatase", "pal"]),
    ReferenceRange("ggt", "GGT (Gamma-GT)", "U/l",
                   low=0, high=45, category="Liver",
                   aliases=["gamma gt", "gamma-glutamyl transferase", "γ-gt"]),
    ReferenceRange("total_bilirubin", "Total Bilirubin", "mg/dl",
                   low=0.1, high=1.2, critical_high=15.0,
                   category="Liver",
                   aliases=["bilirubin total", "tbil", "bilirubine totale"]),
    ReferenceRange("direct_bilirubin", "Direct Bilirubin", "mg/dl",
                   low=0.0, high=0.3, category="Liver",
                   aliases=["conjugated bilirubin", "dbil", "bilirubine directe"]),
    ReferenceRange("ldh", "LDH (Lactate Dehydrogenase)", "U/l",
                   low=140, high=280, category="Liver",
                   aliases=["lactate dehydrogenase"]),

    # ── Lipid Panel ───────────────────────────────────────────────────────────
    ReferenceRange("total_cholesterol", "Total Cholesterol", "mg/dl",
                   low=0, high=200, critical_high=300,
                   category="Lipids",
                   aliases=["cholesterol", "tc", "cholestérol total"]),
    ReferenceRange("ldl", "LDL Cholesterol", "mg/dl",
                   low=0, high=100, critical_high=190,
                   category="Lipids",
                   aliases=["ldl-c", "low density lipoprotein", "ldl cholestérol"]),
    ReferenceRange("hdl", "HDL Cholesterol", "mg/dl",
                   low=40, high=60, category="Lipids",
                   aliases=["hdl-c", "high density lipoprotein", "hdl cholestérol"],
                   notes="Higher is better; >60 considered protective"),
    ReferenceRange("triglycerides", "Triglycerides", "mg/dl",
                   low=0, high=150, critical_high=500,
                   category="Lipids",
                   aliases=["tg", "trigs", "triglycérides"]),

    # ── Thyroid ───────────────────────────────────────────────────────────────
    ReferenceRange("tsh", "TSH", "mIU/l",
                   low=0.4, high=4.0, category="Thyroid",
                   aliases=["thyroid stimulating hormone", "thyrotropin"]),
    ReferenceRange("free_t4", "Free T4", "ng/dl",
                   low=0.8, high=1.8, category="Thyroid",
                   aliases=["ft4", "free thyroxine", "t4 libre"]),
    ReferenceRange("free_t3", "Free T3", "pg/ml",
                   low=2.3, high=4.2, category="Thyroid",
                   aliases=["ft3", "free triiodothyronine", "t3 libre"]),

    # ── Coagulation ───────────────────────────────────────────────────────────
    ReferenceRange("pt", "Prothrombin Time (PT)", "seconds",
                   low=11, high=13.5, category="Coagulation",
                   aliases=["prothrombin time", "tp (temps de prothrombine)"]),
    ReferenceRange("inr", "INR", "",
                   low=0.8, high=1.1, critical_high=4.5,
                   category="Coagulation",
                   aliases=["international normalized ratio"]),
    ReferenceRange("aptt", "aPTT", "seconds",
                   low=25, high=35, category="Coagulation",
                   aliases=["activated partial thromboplastin time", "ptt", "tca"]),
    ReferenceRange("fibrinogen", "Fibrinogen", "mg/dl",
                   low=200, high=400, category="Coagulation",
                   aliases=["fibrinogène"]),

    # ── Iron Studies ──────────────────────────────────────────────────────────
    ReferenceRange("iron", "Serum Iron", "µg/dl",
                   low=60, high=170, category="Iron Studies",
                   aliases=["fer sérique", "fe"]),
    ReferenceRange("ferritin", "Ferritin", "ng/ml",
                   low=12, high=300, category="Iron Studies",
                   aliases=["ferritine"]),
    ReferenceRange("tibc", "TIBC", "µg/dl",
                   low=250, high=370, category="Iron Studies",
                   aliases=["total iron binding capacity"]),
    ReferenceRange("transferrin_saturation", "Transferrin Saturation", "%",
                   low=20, high=50, category="Iron Studies",
                   aliases=["tsat", "coefficient de saturation"]),

    # ── Inflammatory Markers ──────────────────────────────────────────────────
    ReferenceRange("crp", "C-Reactive Protein (CRP)", "mg/l",
                   low=0, high=10, critical_high=100,
                   category="Inflammation",
                   aliases=["c-reactive protein", "c reactive protein"]),
    ReferenceRange("esr", "ESR (Sed Rate)", "mm/hr",
                   low=0, high=20, category="Inflammation",
                   aliases=["erythrocyte sedimentation rate", "sed rate", "vs", "vitesse de sédimentation"]),

    # ── Kidney / Renal ────────────────────────────────────────────────────────
    ReferenceRange("gfr", "eGFR", "ml/min/1.73m²",
                   low=90, high=120, critical_low=15,
                   category="Renal",
                   aliases=["estimated glomerular filtration rate", "egfr", "dfg"]),
    ReferenceRange("uric_acid", "Uric Acid", "mg/dl",
                   low=3.0, high=7.0, category="Renal",
                   aliases=["urate", "acide urique"]),

    # ── Diabetes ──────────────────────────────────────────────────────────────
    ReferenceRange("hba1c", "HbA1c", "%",
                   low=4.0, high=5.6, critical_high=14.0,
                   category="Diabetes",
                   aliases=["glycated hemoglobin", "a1c", "hemoglobin a1c", "hba1c"]),

    # ── Vital Signs (for completeness) ────────────────────────────────────────
    ReferenceRange("systolic_bp", "Systolic Blood Pressure", "mmHg",
                   low=90, high=120, critical_low=70, critical_high=180,
                   category="Vitals",
                   aliases=["systolic", "sbp"]),
    ReferenceRange("diastolic_bp", "Diastolic Blood Pressure", "mmHg",
                   low=60, high=80, critical_low=40, critical_high=120,
                   category="Vitals",
                   aliases=["diastolic", "dbp"]),
    ReferenceRange("heart_rate", "Heart Rate", "bpm",
                   low=60, high=100, critical_low=40, critical_high=150,
                   category="Vitals",
                   aliases=["pulse", "hr", "fc", "fréquence cardiaque"]),
    ReferenceRange("temperature", "Temperature", "°C",
                   low=36.1, high=37.2, critical_low=35.0, critical_high=40.0,
                   category="Vitals",
                   aliases=["temp", "body temperature", "température"]),
    ReferenceRange("respiratory_rate", "Respiratory Rate", "breaths/min",
                   low=12, high=20, critical_low=8, critical_high=30,
                   category="Vitals",
                   aliases=["rr", "resp rate", "fr", "fréquence respiratoire"]),
    ReferenceRange("spo2", "SpO2 (Oxygen Saturation)", "%",
                   low=95, high=100, critical_low=90,
                   category="Vitals",
                   aliases=["oxygen saturation", "o2 sat", "sao2"]),
]

# Build lookup index
_RANGE_BY_NAME: Dict[str, ReferenceRange] = {}
for _rr in REFERENCE_RANGES:
    _RANGE_BY_NAME[_rr.test_name.lower()] = _rr
    _RANGE_BY_NAME[_rr.display_name.lower()] = _rr
    for _a in _rr.aliases:
        _RANGE_BY_NAME[_a.lower()] = _rr


def lookup_reference(test_name: str) -> Optional[ReferenceRange]:
    """Find a reference range by test name or alias (case-insensitive)."""
    return _RANGE_BY_NAME.get(test_name.strip().lower())


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  STRUCTURED EXTRACTION OF LAB VALUES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ExtractedValue:
    """A single lab value extracted from the scanned document."""
    test_name: str           # original name as printed in the document
    display_name: str        # same as test_name (from document)
    value: float
    unit: str
    status: ValueStatus = ValueStatus.UNKNOWN
    reference_range: str = ""        # cleaned reference string from document
    doc_ref_low: Optional[float] = None
    doc_ref_high: Optional[float] = None
    category: str = ""               # section heading from document
    page: int = 0
    source_text: str = ""


def _try_parse_number(s: str) -> Optional[float]:
    """Robustly parse a number from OCR text.

    Handles:
      - Standard numbers: '7.5', '332'
      - Comparators: '>100', '<5', '≥3.5'
      - Truncated OCR: '46...²', '47...³' → extract leading digits
      - European decimals: '3,5' → 3.5
    """
    s = s.strip().replace(" ", "")
    # Handle special cases like ">100", "<5", "≥3.5"
    s = re.sub(r"^[<>≤≥]=?\s*", "", s)
    # Normalise European comma-decimals: "3,5" → "3.5" (but not thousands "1,000")
    if re.match(r'^\d+,\d{1,2}$', s):
        s = s.replace(",", ".")
    elif re.match(r'^\d{1,3}(,\d{3})+$', s):
        s = s.replace(",", "")  # Thousands separator
    # Handle truncated OCR values like '46...²' or '47...³'
    # Extract leading integer or decimal number (digits with at most one dot)
    m = re.match(r'^(\d+(?:\.\d+)?)', s)
    if m:
        num_str = m.group(1)
        try:
            return float(num_str)
        except ValueError:
            pass
    # Fallback: try full string with comma→dot
    s = s.replace(",", ".")
    # Remove any trailing non-numeric chars
    s = re.sub(r'[^\d.]+$', '', s)
    try:
        return float(s)
    except ValueError:
        return None


def _parse_doc_reference(ref_str: str) -> Tuple[Optional[float], Optional[float]]:
    """Parse a document reference-range string into (low, high).

    Handles formats like:
      '4.0-10.0'  → (4.0, 10.0)
      '136-145'   → (136, 145)
      '<80'       → (None, 80)
      '>27'       → (27, None)
      '>= 90'     → (90, None)
      '22.0-29.0' → (22.0, 29.0)
      '- 4.2-5.4' → (4.2, 5.4)   (leading flag stripped)
      '+ <80'     → (None, 80)   (leading flag stripped)
    """
    if not ref_str:
        return None, None
    s = ref_str.strip()
    # Strip leading flag characters (-, +) used by the lab
    s = re.sub(r'^[\-\+]\s*', '', s)
    s = s.strip()
    if not s:
        return None, None

    # Range: "4.0-10.0" or "4.0 - 10.0" or "4,0-10,0"
    m = re.match(r'([\d.,]+)\s*[-–—]\s*([\d.,]+)', s)
    if m:
        lo = _try_parse_number(m.group(1))
        hi = _try_parse_number(m.group(2))
        return lo, hi

    # Upper bound only: "<80", "<=80", "≤80"
    m = re.match(r'[<≤]=?\s*([\d.,]+)', s)
    if m:
        return None, _try_parse_number(m.group(1))

    # Lower bound only: ">27", ">=90", "≥90"
    m = re.match(r'[>≥]=?\s*([\d.,]+)', s)
    if m:
        return _try_parse_number(m.group(1)), None

    return None, None


def classify_value(value: float, ref: ReferenceRange) -> ValueStatus:
    """Classify a lab value against its reference range."""
    if ref.critical_low is not None and value < ref.critical_low:
        return ValueStatus.CRITICAL_LOW
    if ref.critical_high is not None and value > ref.critical_high:
        return ValueStatus.CRITICAL_HIGH
    if ref.low is not None and value < ref.low:
        return ValueStatus.LOW
    if ref.high is not None and value > ref.high:
        return ValueStatus.HIGH
    if ref.low is not None or ref.high is not None:
        return ValueStatus.NORMAL
    return ValueStatus.UNKNOWN


def classify_value_from_doc(
    value: float,
    doc_low: Optional[float],
    doc_high: Optional[float],
) -> ValueStatus:
    """Classify a value against the document's own reference range."""
    if doc_low is not None and value < doc_low:
        return ValueStatus.LOW
    if doc_high is not None and value > doc_high:
        return ValueStatus.HIGH
    if doc_low is not None or doc_high is not None:
        return ValueStatus.NORMAL
    return ValueStatus.UNKNOWN


def _find_section_heading(text: str, match_start: int) -> str:
    """Find the nearest markdown heading above a match position."""
    preceding = text[:match_start]
    # Look for the last #### or ### heading before this position
    headings = re.findall(r'^(#{1,4})\s+(.+)$', preceding, re.MULTILINE)
    if headings:
        return headings[-1][1].strip()
    return "Lab Results"


def _parse_markdown_tables_with_context(text: str) -> List[Dict]:
    """
    Parse markdown tables from text, keeping track of:
      - The section heading above each table
      - Header row (if any)
      - Data rows
      - Character position (for heading lookup fallback)
    Returns list of dicts with keys: heading, headers, rows, start_pos
    """
    tables: List[Dict] = []
    lines = text.split("\n")
    current_table_lines: List[str] = []
    current_heading = "Lab Results"
    table_start_char = 0
    char_pos = 0
    in_table = False

    for line in lines:
        stripped = line.strip()

        # Track headings
        heading_match = re.match(r'^#{1,4}\s+(.+)$', stripped)
        if heading_match:
            current_heading = heading_match.group(1).strip()

        if stripped.startswith("|") and stripped.endswith("|"):
            if not in_table:
                current_table_lines = [stripped]
                table_start_char = char_pos
                in_table = True
            else:
                current_table_lines.append(stripped)
        else:
            if in_table and current_table_lines:
                table_info = _process_table_block(
                    current_table_lines, current_heading, table_start_char
                )
                if table_info:
                    tables.append(table_info)
                current_table_lines = []
            in_table = False

        char_pos += len(line) + 1  # +1 for newline

    # Flush trailing table
    if current_table_lines:
        table_info = _process_table_block(
            current_table_lines, current_heading, table_start_char
        )
        if table_info:
            tables.append(table_info)

    return tables


def _process_table_block(
    lines: List[str], heading: str, start_pos: int
) -> Optional[Dict]:
    """Process a block of markdown table lines into structured table info."""
    data_rows: List[List[str]] = []
    header_row: Optional[List[str]] = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        # Skip separator rows
        if re.match(r'^\|[\s\-:|]+\|$', stripped):
            continue

        cells = [c.strip() for c in stripped.split("|")[1:-1]]
        # Filter out completely empty cells (from double-pipe OCR artefacts)
        cells = [c for c in cells if c]

        if not cells:
            continue

        # Detect header row: first non-separator row with known header keywords
        if i == 0 and _is_header_row(cells):
            header_row = cells
            continue

        data_rows.append(cells)

    if not data_rows:
        return None

    return {
        "heading": heading,
        "headers": header_row,
        "rows": data_rows,
        "start_pos": start_pos,
    }


# Known header keywords (case-insensitive) for column detection
_HEADER_KEYWORDS = {
    "name": {"test", "nom", "examen", "analyse", "paramètre", "parametre", "désignation"},
    "value": {"valeur", "résultat", "resultat", "value", "result"},
    "unit": {"unité", "unite", "unit", "units"},
    "reference": {"référence", "reference", "ref", "valeurs de référence", "normes",
                   "valeurs usuelles", "intervalle"},
}


def _is_header_row(cells: List[str]) -> bool:
    """Check if a row looks like a header row."""
    lower_cells = [c.lower().strip() for c in cells]
    all_keywords = set()
    for kw_set in _HEADER_KEYWORDS.values():
        all_keywords.update(kw_set)

    matches = sum(1 for c in lower_cells if c in all_keywords or c.rstrip("s") in all_keywords)
    # Also match separator-like cells (---)
    sep_matches = sum(1 for c in lower_cells if re.match(r'^[\-:]+$', c))
    return matches >= 2 or (matches >= 1 and sep_matches >= 1)


def _detect_column_roles(headers: Optional[List[str]], sample_rows: List[List[str]]) -> Dict[str, int]:
    """
    Detect which column index maps to name, value, unit, reference.

    Strategy (iterative):
      1. If headers exist, match by keyword
      2. If no headers, infer from cell content patterns
      3. Try multiple column orders and pick best match
    """
    roles: Dict[str, int] = {}

    # Strategy 1: Header-based detection
    if headers:
        for idx, h in enumerate(headers):
            h_lower = h.lower().strip()
            for role, keywords in _HEADER_KEYWORDS.items():
                if h_lower in keywords or h_lower.rstrip("s") in keywords:
                    roles[role] = idx
                    break
        if len(roles) >= 2:
            return roles

    # Strategy 2: Content-based detection (iterative over sample rows)
    if not sample_rows:
        return roles

    ncols = max(len(r) for r in sample_rows)
    if ncols < 3:
        return roles

    # Score each column for each role based on content patterns
    col_scores: Dict[str, List[float]] = {
        "name": [0.0] * ncols,
        "value": [0.0] * ncols,
        "unit": [0.0] * ncols,
        "reference": [0.0] * ncols,
    }

    unit_pattern = re.compile(
        r'^(g/[dlL]|mg/[dlL]|mmol/l|µmol/l|μmol/l|umol/l|%|fl|pg|'
        r'Giga/l|Téra/l|Tera/l|mL/min|mm/h|UI/[lL]|U/[lL]|ng/[mlL]|'
        r'µg/[dlL]|mEq/[lL]|mmHg|bpm|°C|10\^|cells|mIU|g/L)$',
        re.IGNORECASE,
    )
    ref_pattern = re.compile(
        r'(\d+\.?\d*\s*[-–—]\s*\d+\.?\d*|[<>≤≥]=?\s*\d+)',
    )

    for row in sample_rows[:10]:  # Sample up to 10 rows
        for col_idx, cell in enumerate(row):
            if col_idx >= ncols:
                continue
            cell_stripped = cell.strip()

            # Name: mostly alphabetic, 3+ chars
            if (len(cell_stripped) >= 3 and
                    re.search(r'[A-Za-zÀ-ÿ]{3,}', cell_stripped) and
                    not re.match(r'^[\d.,]+$', cell_stripped)):
                # But not if it looks like a unit
                if not unit_pattern.match(cell_stripped):
                    col_scores["name"][col_idx] += 1

            # Value: purely numeric
            if re.match(r'^[\d.,]+$', cell_stripped):
                col_scores["value"][col_idx] += 2

            # Unit: matches known unit patterns
            if unit_pattern.match(cell_stripped):
                col_scores["unit"][col_idx] += 3

            # Reference: contains range patterns
            if ref_pattern.search(cell_stripped):
                col_scores["reference"][col_idx] += 3

    # Assign roles greedily (highest score first, no column reuse)
    assigned_cols: set = set()
    # Sort roles by their max score descending for stable assignment
    role_priority = sorted(
        col_scores.keys(),
        key=lambda r: max(col_scores[r]),
        reverse=True,
    )

    for role in role_priority:
        scores = col_scores[role]
        # Find best unassigned column
        best_col = -1
        best_score = 0
        for ci in range(ncols):
            if ci not in assigned_cols and scores[ci] > best_score:
                best_score = scores[ci]
                best_col = ci
        if best_col >= 0 and best_score > 0:
            roles[role] = best_col
            assigned_cols.add(best_col)

    return roles


def extract_lab_values_from_doc(text: str, page_index: int = 0) -> List[ExtractedValue]:
    """
    Extract lab values from markdown tables using iterative multi-strategy parsing.

    Strategies (tried in order):
      1. Structural: parse tables, detect column roles from headers/content
      2. Regex pattern A: | name | unit | value | reference |
      3. Regex pattern B: | name | value | unit | reference |

    Uses the document's own reference ranges for status classification.
    """
    results: List[ExtractedValue] = []
    seen_names: set = set()

    # ── Strategy 1: Structural table parsing ──────────────────────────────
    tables = _parse_markdown_tables_with_context(text)
    for table_info in tables:
        heading = table_info["heading"]
        headers = table_info["headers"]
        rows = table_info["rows"]

        roles = _detect_column_roles(headers, rows)
        logger.debug("Table '%s': detected roles %s from %d rows",
                      heading, roles, len(rows))

        name_col = roles.get("name")
        value_col = roles.get("value")
        unit_col = roles.get("unit")
        ref_col = roles.get("reference")

        if name_col is None or value_col is None:
            # Fall back: try common fixed layouts
            ncols = max((len(r) for r in rows), default=0)
            if ncols == 4:
                # Try: name, unit, value, ref  OR  name, value, unit, ref
                for layout in [(0, 2, 1, 3), (0, 1, 2, 3)]:
                    n, v, u, r = layout
                    # Validate: check if layout[v] column has numbers
                    num_count = sum(
                        1 for row in rows
                        if len(row) > v and re.match(r'^[\d.,]+$', row[v].strip())
                    )
                    if num_count >= len(rows) * 0.5:
                        name_col, value_col, unit_col, ref_col = n, v, u, r
                        break
            elif ncols == 3:
                # Try: name, value, ref  (unit might be embedded in name)
                for layout in [(0, 1, 2), (0, 2, 1)]:
                    n, v, r = layout
                    num_count = sum(
                        1 for row in rows
                        if len(row) > v and re.match(r'^[\d.,]+$', row[v].strip())
                    )
                    if num_count >= len(rows) * 0.5:
                        name_col, value_col, ref_col = n, v, r
                        unit_col = None
                        break

        if name_col is None or value_col is None:
            continue

        for row in rows:
            if len(row) <= max(c for c in [name_col, value_col] if c is not None):
                continue

            name = row[name_col].strip() if name_col is not None and name_col < len(row) else ""
            value_str = row[value_col].strip() if value_col is not None and value_col < len(row) else ""
            unit = row[unit_col].strip() if unit_col is not None and unit_col < len(row) else ""
            ref_raw = row[ref_col].strip() if ref_col is not None and ref_col < len(row) else ""

            # Skip header-like rows
            if name.lower() in ('test', 'nom', 'examen', '---', 'analyse', 'paramètre', 'désignation'):
                continue
            if unit.lower() in ('unité', 'unite', 'unit', '---'):
                continue

            # Must parse as a number
            value = _try_parse_number(value_str)
            if value is None:
                continue

            # Skip if name is too short or purely numeric
            if len(name) < 2 or re.match(r'^[\d.,]+$', name):
                continue

            # Parse reference range from document
            doc_low, doc_high = _parse_doc_reference(ref_raw)

            # Deduplicate by name
            name_key = name.lower()
            if name_key in seen_names:
                continue
            seen_names.add(name_key)

            # Classify using document's own reference range
            if doc_low is not None or doc_high is not None:
                status = classify_value_from_doc(value, doc_low, doc_high)
            else:
                # Fallback: try built-in reference ranges
                ref = lookup_reference(name)
                if ref:
                    status = classify_value(value, ref)
                    if not ref_raw:
                        # Build reference display from built-in ranges
                        parts = []
                        if ref.low is not None:
                            parts.append(str(ref.low))
                        if ref.high is not None:
                            parts.append(str(ref.high))
                        ref_raw = "-".join(parts) if parts else ""
                        doc_low, doc_high = ref.low, ref.high
                else:
                    status = ValueStatus.UNKNOWN

            ref_display = re.sub(r'^[\-\+]\s*', '', ref_raw)

            results.append(ExtractedValue(
                test_name=name,
                display_name=name,
                value=value,
                unit=unit,
                status=status,
                reference_range=ref_display,
                doc_ref_low=doc_low,
                doc_ref_high=doc_high,
                category=heading,
                page=page_index,
                source_text="| " + " | ".join(row) + " |",
            ))

    # ── Strategy 2: Regex fallback for rows not caught by structural parsing ──
    # Pattern A: | name | unit | value | reference |  (value allows truncated OCR like 46...²)
    _extract_with_regex(
        text, page_index, results, seen_names,
        re.compile(
            r"\|\s*([^|]{2,40}?)\s*\|\s*([A-Za-zÀ-ÿµ°/%²³][^|]*?)\s*\|\s*([\d.,]+[^|]*?)\s*\|\s*([^|]+?)\s*\|",
            re.IGNORECASE,
        ),
        col_order=("name", "unit", "value", "reference"),
    )
    # Pattern B: | name | value | unit | reference |
    _extract_with_regex(
        text, page_index, results, seen_names,
        re.compile(
            r"\|\s*([^|]{2,40}?)\s*\|\s*([\d.,]+[^|]*?)\s*\|\s*([A-Za-zÀ-ÿµ°/%²³][^|]*?)\s*\|\s*([^|]+?)\s*\|",
            re.IGNORECASE,
        ),
        col_order=("name", "value", "unit", "reference"),
    )

    return results


def _extract_with_regex(
    text: str,
    page_index: int,
    results: List[ExtractedValue],
    seen_names: set,
    pattern: re.Pattern,
    col_order: tuple,
) -> None:
    """Regex-based fallback extraction. Mutates results and seen_names in place."""
    col_map = {role: idx for idx, role in enumerate(col_order)}

    for m in pattern.finditer(text):
        groups = [m.group(i + 1).strip() for i in range(4)]
        name = groups[col_map["name"]]
        unit = groups[col_map["unit"]]
        value_str = groups[col_map["value"]]
        ref_raw = groups[col_map["reference"]]

        # Skip header rows
        if name.lower() in ('test', 'nom', 'examen', '---', 'analyse', 'paramètre'):
            continue
        if unit.lower() in ('unité', 'unite', 'unit', '---'):
            continue

        value = _try_parse_number(value_str)
        if value is None:
            continue

        name_key = name.lower()
        if name_key in seen_names:
            continue

        doc_low, doc_high = _parse_doc_reference(ref_raw)
        if doc_low is None and doc_high is None:
            # Try built-in reference
            ref = lookup_reference(name)
            if ref:
                doc_low, doc_high = ref.low, ref.high
            else:
                continue  # No reference at all — skip in regex fallback

        seen_names.add(name_key)

        if doc_low is not None or doc_high is not None:
            status = classify_value_from_doc(value, doc_low, doc_high)
        else:
            status = ValueStatus.UNKNOWN

        ref_display = re.sub(r'^[\-\+]\s*', '', ref_raw)
        category = _find_section_heading(text, m.start())

        results.append(ExtractedValue(
            test_name=name,
            display_name=name,
            value=value,
            unit=unit,
            status=status,
            reference_range=ref_display,
            doc_ref_low=doc_low,
            doc_ref_high=doc_high,
            category=category,
            page=page_index,
            source_text=m.group(0).strip(),
        ))


def extract_from_all_pages(pages_markdown: List[str]) -> List[ExtractedValue]:
    """
    Extract lab values from all OCR pages with iterative processing.

    Keeps ALL values including repeat tests on different pages (e.g. blood
    tests done on admission day 1 and day 3).  Only deduplicates exact
    same-name + same-page duplicates.

    Pass 1: Extract from each page independently (within-page dedup only).
    Pass 2: Cross-validate — if a value has UNKNOWN status, re-check
            against built-in reference ranges.
    """
    all_values: List[ExtractedValue] = []
    seen_keys: set = set()  # (name_lower, page_index)

    # Pass 1: Extract per page — allow same test name on different pages
    for idx, md in enumerate(pages_markdown):
        page_values = extract_lab_values_from_doc(md, page_index=idx)
        for v in page_values:
            key = (v.test_name.lower(), idx)
            if key not in seen_keys:
                all_values.append(v)
                seen_keys.add(key)

    # Pass 2: Cross-validate UNKNOWN values against built-in references
    for v in all_values:
        if v.status == ValueStatus.UNKNOWN:
            ref = lookup_reference(v.test_name)
            if ref:
                v.status = classify_value(v.value, ref)
                if not v.reference_range:
                    parts = []
                    if ref.low is not None:
                        parts.append(str(ref.low))
                    if ref.high is not None:
                        parts.append(str(ref.high))
                    v.reference_range = "-".join(parts)
                    v.doc_ref_low = ref.low
                    v.doc_ref_high = ref.high

    logger.info("Extracted %d lab values across %d pages", len(all_values), len(pages_markdown))
    return all_values


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  ANALYSIS REPORT
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnalysisReport:
    """Summary of medical value analysis."""
    values: List[ExtractedValue] = field(default_factory=list)

    @property
    def abnormal_values(self) -> List[ExtractedValue]:
        return [v for v in self.values if v.status not in (ValueStatus.NORMAL, ValueStatus.UNKNOWN)]

    @property
    def critical_values(self) -> List[ExtractedValue]:
        return [v for v in self.values if v.status in (ValueStatus.CRITICAL_LOW, ValueStatus.CRITICAL_HIGH)]

    @property
    def normal_values(self) -> List[ExtractedValue]:
        return [v for v in self.values if v.status == ValueStatus.NORMAL]

    def values_by_category(self) -> Dict[str, List[ExtractedValue]]:
        cats: Dict[str, List[ExtractedValue]] = {}
        for v in self.values:
            cats.setdefault(v.category, []).append(v)
        return cats

    def summary_text(self) -> str:
        lines = [f"Extracted {len(self.values)} lab values:"]
        lines.append(f"  ✅ Normal: {len(self.normal_values)}")
        lines.append(f"  ⚠️  Abnormal: {len(self.abnormal_values)}")
        lines.append(f"  🚨 Critical: {len(self.critical_values)}")
        if self.critical_values:
            lines.append("\nCRITICAL VALUES:")
            for v in self.critical_values:
                lines.append(f"  🚨 {v.display_name}: {v.value} {v.unit} (ref: {v.reference_range})")
        if self.abnormal_values:
            lines.append("\nABNORMAL VALUES:")
            for v in self.abnormal_values:
                icon = "🔻" if "low" in v.status.value else "🔺"
                lines.append(f"  {icon} {v.display_name}: {v.value} {v.unit} [{v.status.value}] (ref: {v.reference_range})")
        return "\n".join(lines)


def analyse(pages_markdown: List[str]) -> AnalysisReport:
    """Run full analysis on OCR-extracted pages."""
    values = extract_from_all_pages(pages_markdown)
    return AnalysisReport(values=values)


def get_doc_reference_ranges_table(report: AnalysisReport) -> str:
    """Return a markdown table of reference ranges found in the scanned document."""
    if not report.values:
        return "*No lab values found in this document.*"
    lines = [
        "| Test | Unit | Document Range | Value | Status | Section |",
        "|------|------|---------------|-------|--------|----------|",
    ]
    for v in report.values:
        status_icon = {
            ValueStatus.NORMAL: "✅",
            ValueStatus.LOW: "🔻",
            ValueStatus.HIGH: "🔺",
            ValueStatus.CRITICAL_LOW: "🚨🔻",
            ValueStatus.CRITICAL_HIGH: "🚨🔺",
        }.get(v.status, "—")
        ref_display = v.reference_range or "—"
        lines.append(
            f"| {v.display_name} | {v.unit} | "
            f"{ref_display} | {v.value} | "
            f"{status_icon} {v.status.value.upper()} | {v.category} |"
        )
    return "\n".join(lines)
