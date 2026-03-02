"""
OCR documents using Azure Mistral Document AI and/or Mistral Large 3.

Modes:
  docai      - Mistral Document AI only (OCR)
  large      - Mistral Large 3 only (vision-based extraction)
  combined   - Document AI OCR then Mistral Large 3 correction
  all        - Run all 3 modes for comparison

Usage:
  python ocr.py --mode all
  python ocr.py --mode combined
"""

import argparse
import base64
import json
import glob
import os

import requests
from azure.identity import DefaultAzureCredential

# --- Endpoints ----------------------------------------------------------
DOCAI_ENDPOINT = "https://aphp-demo-resource.services.ai.azure.com/providers/mistral/azure/ocr"
DOCAI_MODEL = "mistral-document-ai-2512"

LARGE_ENDPOINT = "https://aphp-demo-resource.services.ai.azure.com/models/chat/completions"
LARGE_MODEL = "Mistral-Large-3"

SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# --- Prompts -------------------------------------------------------------

LARGE_ONLY_PROMPT = """\
Tu es un système d'OCR. Extrais fidèlement tout le texte visible dans \
les images fournies. Restitue le contenu en markdown structuré \
(titres, paragraphes, listes, tableaux). Ne résume pas, n'interprète \
pas, ne commente pas. Reproduis le texte tel quel, y compris les \
éventuelles fautes d'orthographe présentes dans le document original."""

COMBINED_CORRECTION_PROMPT = """\
Tu es un vérificateur d'OCR. Ton UNIQUE rôle est de détecter les erreurs \
introduites par le processus d'OCR, PAS de modifier le contenu du document.

On te fournit :
1. Le texte brut extrait par OCR (en markdown).
2. L'image originale de la page.

CE QUE TU DOIS CORRIGER (erreurs d'OCR uniquement) :
- Caractères mal reconnus (ex: "1e" au lieu de "le", "rn" au lieu de "m", \
"0" au lieu de "O", "é" au lieu de "e" ou inversement)
- Mots fusionnés ou coupés par erreur (ex: "hospi talisation", "lepatient")
- Accents manquants ou erronés introduits par l'OCR
- Chiffres confondus avec des lettres et inversement
- Ponctuation parasite ou manquante due à l'OCR
- Espaces superflus ou manquants dus à l'OCR

CE QUE TU NE DOIS JAMAIS FAIRE :
- Ne reformule RIEN. Même si une phrase est mal écrite dans l'original, \
conserve-la telle quelle.
- Ne corrige PAS l'orthographe ou la grammaire du document original. \
Si le document contient une faute, c'est la faute de l'auteur, pas de l'OCR.
- N'ajoute RIEN qui ne soit pas visible dans l'image.
- Ne supprime RIEN qui soit visible dans l'image.
- N'embellis pas, ne restructure pas, ne résume pas.
- Ne touche pas à la structure markdown.

MÉTHODE : Pour chaque mot du texte OCR, vérifie qu'il correspond exactement \
à ce qui est écrit dans l'image. Si c'est identique, ne le signale pas. \
Signale UNIQUEMENT les cas où l'OCR a produit un texte différent de l'image.

Réponds UNIQUEMENT avec un tableau JSON de corrections.
Chaque correction : {"old": "texte OCR erroné exact", "new": "texte visible dans l'image"}
Si l'OCR est fidèle à l'image, réponds : []

Exemple :
[
  {"old": "1e patient", "new": "le patient"},
  {"old": "Mdecin", "new": "Médecin"},
  {"old": "hospi talisation", "new": "hospitalisation"}
]"""

DASHBOARD_PROMPT = """\
Tu es un assistant médical. On te fournit le texte OCR d'un document médical.

Génère un tableau de bord synthétique en markdown avec les sections suivantes \
(uniquement celles pertinentes pour le document) :

## 🏥 Informations patient
- Nom, prénom, date de naissance, sexe, n° dossier/IPP

## 📋 Motif & contexte
- Motif d'hospitalisation / de consultation / de courrier
- Service, établissement, dates de séjour

## 🩺 Diagnostic(s)
- Diagnostic principal et secondaires

## 💊 Traitements
- Médicaments, posologies, durées (sous forme de tableau si possible)

## 📊 Résultats clés
- Résultats biologiques, imagerie, examens notables

## ⚠️ Points d'attention
- Allergies, antécédents importants, alertes

## 📆 Suivi
- Consultations prévues, consignes, ordonnances

Règles :
- Extrais UNIQUEMENT les informations présentes dans le document.
- N'invente rien, ne complète pas avec des connaissances externes.
- Si une section n'a pas de données dans le document, ne l'inclus pas.
- Utilise un format markdown clair, avec des tableaux quand c'est pertinent.
- Sois concis : l'objectif est un aperçu rapide pour le médecin."""


# --- Auth ----------------------------------------------------------------

def get_token() -> str:
    credential = DefaultAzureCredential()
    token = credential.get_token("https://cognitiveservices.azure.com/.default")
    return token.token


def _headers(token: str) -> dict:
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }


# --- PDF helpers ---------------------------------------------------------

def pdf_to_base64(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode()


def pdf_to_page_images(filepath: str) -> list[str]:
    """Convert each page of a PDF to a base64 PNG using pdf2image."""
    from pdf2image import convert_from_path
    import io

    images = convert_from_path(filepath, dpi=200)
    b64_pages = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64_pages.append(base64.b64encode(buf.getvalue()).decode())
    return b64_pages


# --- Mode 1: Document AI only -------------------------------------------

def ocr_docai(filepath: str, token: str) -> dict:
    b64 = pdf_to_base64(filepath)
    payload = {
        "model": DOCAI_MODEL,
        "document": {
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{b64}",
        },
        "include_image_base64": True,
    }
    resp = requests.post(
        DOCAI_ENDPOINT, headers=_headers(token), json=payload, timeout=300
    )
    resp.raise_for_status()
    return resp.json()


def extract_docai_markdown(result: dict) -> str:
    pages = result.get("pages", [])
    parts = []
    for p in pages:
        page_parts = []
        # Header (separated from main content)
        header = p.get("header")
        if header:
            page_parts.append(f"<!-- header -->\n{header}\n<!-- /header -->")
        # Main content
        page_parts.append(p.get("markdown", ""))
        # Structured tables (extracted separately)
        for tbl in p.get("tables", []):
            tbl_md = tbl.get("markdown") or tbl.get("content", "")
            if tbl_md:
                page_parts.append(tbl_md)
        # Footer (separated from main content)
        footer = p.get("footer")
        if footer:
            page_parts.append(f"<!-- footer -->\n{footer}\n<!-- /footer -->")
        parts.append("\n\n".join(page_parts))
    return "\n\n---\n\n".join(parts)


def extract_docai_annotation(result: dict) -> dict | None:
    """Get document-level annotation returned by Document AI."""
    ann = result.get("document_annotation")
    if ann is None:
        return None
    if isinstance(ann, str):
        try:
            return json.loads(ann)
        except json.JSONDecodeError:
            return None
    return ann


def extract_docai_images(result: dict) -> list[str]:
    """Get base64 page images returned by Document AI."""
    pages = result.get("pages", [])
    return [p.get("image", {}).get("image_base64", "") for p in pages if p.get("image")]


# --- Mode 2: Mistral Large 3 only (vision) ------------------------------

def ocr_large_only(filepath: str, token: str) -> str:
    page_images = pdf_to_page_images(filepath)
    all_pages_md = []

    for i, img_b64 in enumerate(page_images):
        messages = [
            {"role": "system", "content": LARGE_ONLY_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                    {
                        "type": "text",
                        "text": f"Page {i + 1}. Extrais tout le texte visible.",
                    },
                ],
            },
        ]
        payload = {"model": LARGE_MODEL, "messages": messages, "max_tokens": 16384}
        resp = requests.post(
            LARGE_ENDPOINT, headers=_headers(token), json=payload, timeout=300
        )
        if not resp.ok:
            print(f"    [ERROR] {resp.status_code}: {resp.text[:500]}")
        resp.raise_for_status()
        page_md = resp.json()["choices"][0]["message"]["content"]
        all_pages_md.append(page_md)

    return "\n\n---\n\n".join(all_pages_md)


# --- Mode 3: Combined (DocAI + Large 3 correction) ----------------------

def apply_corrections(text: str, corrections: list[dict]) -> tuple[str, list[dict]]:
    """Apply a list of {old, new} corrections to text. Returns (corrected_text, applied)."""
    applied = []
    for c in corrections:
        old = c.get("old", "")
        new = c.get("new", "")
        if old and old in text:
            text = text.replace(old, new, 1)
            applied.append(c)
    return text, applied


def ocr_combined(filepath: str, token: str) -> tuple[str, str, list[dict]]:
    """Returns (docai_markdown, corrected_markdown, all_corrections)."""
    # Step 1 – Document AI OCR
    docai_result = ocr_docai(filepath, token)
    docai_md = extract_docai_markdown(docai_result)
    annotation = extract_docai_annotation(docai_result)

    # Build context string from document annotation
    context_str = ""
    if annotation:
        context_str = (
            f"\n\nContexte du document :\n"
            f"- Langue : {annotation.get('language', 'inconnue')}\n"
            f"- Type : {annotation.get('document_type', 'inconnu')}\n"
            f"- Résumé : {annotation.get('summary', '')}\n"
        )

    # Get page images – prefer DocAI images, fallback to pdf2image
    docai_images = extract_docai_images(docai_result)
    if not docai_images or not docai_images[0]:
        docai_images = pdf_to_page_images(filepath)
        img_prefix = "data:image/png;base64,"
    else:
        img_prefix = "data:image/png;base64,"

    pages_md = docai_md.split("\n\n---\n\n")
    corrected_pages = []
    all_corrections = []

    for i, (page_md, img_b64) in enumerate(
        zip(pages_md, docai_images, strict=False)
    ):
        if not img_b64:
            corrected_pages.append(page_md)
            continue

        system_prompt = COMBINED_CORRECTION_PROMPT + context_str

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"## Page {i + 1} – Texte OCR à corriger :\n\n"
                            f"{page_md}"
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"{img_prefix}{img_b64}"},
                    },
                ],
            },
        ]
        payload = {"model": LARGE_MODEL, "messages": messages, "max_tokens": 4096}
        resp = requests.post(
            LARGE_ENDPOINT, headers=_headers(token), json=payload, timeout=300
        )
        resp.raise_for_status()
        raw_answer = resp.json()["choices"][0]["message"]["content"]

        # Parse corrections JSON from LLM response
        try:
            # Strip markdown code fences if present
            answer = raw_answer.strip()
            if answer.startswith("```"):
                answer = answer.split("\n", 1)[1]
                answer = answer.rsplit("```", 1)[0]
            corrections = json.loads(answer)
        except (json.JSONDecodeError, IndexError):
            print(f"    [WARN] Page {i+1}: impossible de parser les corrections, page non modifiée")
            corrections = []

        corrected_page, applied = apply_corrections(page_md, corrections)
        corrected_pages.append(corrected_page)

        if applied:
            print(f"    Page {i+1}: {len(applied)} correction(s) appliquée(s)")
            for c in applied:
                print(f"      '{c['old']}' -> '{c['new']}'")
            all_corrections.extend(applied)
        else:
            print(f"    Page {i+1}: aucune correction")

    return docai_md, "\n\n---\n\n".join(corrected_pages), all_corrections


# --- Dashboard -----------------------------------------------------------

DASHBOARD_DISCLAIMER = """\
> **⚠️ Avertissement** : Ce tableau de bord a été généré automatiquement par un \
modèle de langage (LLM) à partir du texte OCR du document. Il peut contenir \
des erreurs, des omissions ou des inexactitudes. **Il ne se substitue en aucun \
cas à la lecture du document original** et ne doit pas être utilisé comme \
seule source pour une décision médicale. Vérifiez toujours les informations \
avec le document source.
"""


def generate_dashboard(ocr_markdown: str, token: str) -> str:
    """Generate a medical summary dashboard from OCR text."""
    messages = [
        {"role": "system", "content": DASHBOARD_PROMPT},
        {
            "role": "user",
            "content": f"Voici le document :\n\n{ocr_markdown}",
        },
    ]
    payload = {"model": LARGE_MODEL, "messages": messages, "max_tokens": 4096}
    resp = requests.post(
        LARGE_ENDPOINT, headers=_headers(token), json=payload, timeout=300
    )
    resp.raise_for_status()
    dashboard = resp.json()["choices"][0]["message"]["content"]
    return DASHBOARD_DISCLAIMER + "\n" + dashboard


# --- Output helpers ------------------------------------------------------

def save_text(filepath: str, text: str):
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)


def save_json(filepath: str, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# --- Main ----------------------------------------------------------------

def process_file(pdf_path: str, mode: str, token: str, dashboard: bool = False):
    name = os.path.splitext(os.path.basename(pdf_path))[0]
    print(f"Processing: {os.path.basename(pdf_path)}  [mode={mode}]")

    best_md = None  # track best available markdown for dashboard

    if mode in ("docai", "all"):
        out_dir = os.path.join(OUTPUT_DIR, "docai")
        os.makedirs(out_dir, exist_ok=True)
        print("  Running Document AI OCR ...")
        result = ocr_docai(pdf_path, token)
        md = extract_docai_markdown(result)
        save_json(os.path.join(out_dir, f"{name}.json"), result)
        save_text(os.path.join(out_dir, f"{name}.md"), md)
        print(f"  -> docai/{name}.md")
        best_md = md

    if mode in ("large", "all"):
        out_dir = os.path.join(OUTPUT_DIR, "large")
        os.makedirs(out_dir, exist_ok=True)
        print("  Running Mistral Large 3 vision OCR ...")
        md = ocr_large_only(pdf_path, token)
        save_text(os.path.join(out_dir, f"{name}.md"), md)
        print(f"  -> large/{name}.md")
        best_md = md

    if mode in ("combined", "all"):
        out_dir = os.path.join(OUTPUT_DIR, "combined")
        os.makedirs(out_dir, exist_ok=True)
        print("  Running Combined (DocAI + Large 3 correction) ...")
        docai_md, corrected_md, corrections = ocr_combined(pdf_path, token)
        # Also save raw docai for reference
        docai_dir = os.path.join(OUTPUT_DIR, "docai")
        os.makedirs(docai_dir, exist_ok=True)
        save_text(os.path.join(docai_dir, f"{name}.md"), docai_md)
        save_text(os.path.join(out_dir, f"{name}.md"), corrected_md)
        if corrections:
            save_json(os.path.join(out_dir, f"{name}_corrections.json"), corrections)
            print(f"  -> combined/{name}_corrections.json ({len(corrections)} corrections)")
        print(f"  -> combined/{name}.md")
        best_md = corrected_md

    if dashboard and best_md:
        out_dir = os.path.join(OUTPUT_DIR, "dashboard")
        os.makedirs(out_dir, exist_ok=True)
        print("  Generating medical dashboard ...")
        dash = generate_dashboard(best_md, token)
        save_text(os.path.join(out_dir, f"{name}.md"), dash)
        print(f"  -> dashboard/{name}.md")

    print()


def main():
    parser = argparse.ArgumentParser(description="OCR with Mistral Document AI / Large 3")
    parser.add_argument(
        "--mode",
        choices=["docai", "large", "combined", "all"],
        default="combined",
        help="docai=Document AI only | large=Mistral Large 3 vision | "
             "combined=DocAI+Large3 correction | all=run all 3 for comparison",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Génère un dashboard médical synthétique en markdown pour chaque document.",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    token = get_token()

    pdfs = glob.glob(os.path.join(SAMPLES_DIR, "*.pdf"))
    print(f"Found {len(pdfs)} PDF(s) to process.  Mode: {args.mode}")
    if args.dashboard:
        print("Dashboard generation: ON")
    print()

    for pdf_path in pdfs:
        process_file(pdf_path, args.mode, token, dashboard=args.dashboard)

    print("Done.")


if __name__ == "__main__":
    main()
