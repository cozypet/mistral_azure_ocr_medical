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
from dotenv import load_dotenv

load_dotenv()

# --- Endpoints (loaded from .env) ----------------------------------------
DOCAI_ENDPOINT = os.environ["DOCAI_ENDPOINT"]
DOCAI_MODEL = os.environ["DOCAI_MODEL"]

LARGE_ENDPOINT = os.environ["LARGE_ENDPOINT"]
LARGE_MODEL = os.environ["LARGE_MODEL"]

AZURE_TOKEN_SCOPE = os.environ.get("AZURE_TOKEN_SCOPE", "https://cognitiveservices.azure.com/.default")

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
Tu es un correcteur d'OCR spécialisé dans les documents médicaux \
(comptes-rendus, bilans biologiques, ordonnances, courriers médicaux).

On te fournit :
1. Le texte brut extrait par OCR (en markdown).
2. L'image originale de la page.

Ta tâche : renvoyer le texte OCR corrigé en ne modifiant QUE les erreurs \
d'OCR. Conserve la structure markdown intacte.

RÈGLE D'OR : compare le texte OCR mot par mot avec l'image. \
Corrige UNIQUEMENT ce que l'OCR a mal lu. Ne touche à rien d'autre.

Erreurs typiques d'OCR à corriger :
- Caractères confondus : 1/l (l minuscule confondu avec 1), 0/O, rn/m, c1/cl/d
- Mots coupés ("hospi talisation") ou fusionnés ("lepatient")
- Accents perdus par l'OCR ("Mdecin" → "Médecin")
- Unités médicales mal lues : "Téra/1" → "Téra/l" (l minuscule), \
"g/d1" → "g/dl", "umol/l" → "µmol/l", "mmo1/l" → "mmol/l", \
"U1/ml" → "Ul/ml", "109/l" → "10⁹/l"
- Valeurs biologiques : "l43" → "143", "O,85" → "0,85"
- Abréviations : "NES" → "NFS", "HbAlc" → "HbA1c"
- ATTENTION : dans les unités, le "l" est presque toujours un l \
minuscule (litre), pas un L majuscule. Si l'OCR écrit "1" (chiffre un) \
là où l'image montre "l" (lettre l minuscule), corrige en "l" minuscule.

Ce que tu ne dois JAMAIS faire :
- Ne corrige PAS l'orthographe ou la grammaire de l'auteur
- Ne reformule rien, n'embellis rien
- N'ajoute rien qui n'est pas dans l'image
- Ne supprime rien qui est dans l'image
- Si l'image dit "Tamoxifen", garde "Tamoxifen" (pas "Tamoxifène")
- Si l'image dit "3ème", garde "3ème" (pas "3e")
- Si l'image dit "Tel", garde "Tel" (pas "Tél")

Réponds UNIQUEMENT avec le texte corrigé en markdown. Rien d'autre."""

DASHBOARD_PROMPT = """\
Tu es un assistant médical. On te fournit le texte OCR d'un document médical.

Génère un tableau de bord synthétique en markdown pour qu'un médecin \
comprenne le dossier en 30 secondes. N'inclus que les sections pertinentes.

## 🔑 En bref
- Une phrase : qui, pourquoi, quand, conclusion principale
- Ex: "Mme X, 78 ans, hospitalisée du 10 au 15/04 en réa pour choc \
septique sur pneumopathie. Évolution favorable, sortie sous antibiothérapie."

## 👤 Patient
| Champ | Valeur |
|-------|--------|
| Nom | ... |
| Date de naissance | ... |
| Sexe | ... |
| N° dossier / IPP | ... |

## 📋 Motif & séjour
- Motif d'admission / consultation / courrier
- Établissement, service, médecin référent
- Dates clés (admission → événements importants → sortie)

## 🩺 Diagnostics
- **Principal** : ...
- Associés : ...

## ⚡ Conclusion / Conduite à tenir (CAT)
- C'est la section la plus importante. Extrais-la du document \
(souvent en fin de courrier). Restitue-la fidèlement.
- Consignes de sortie, recommandations, surveillance demandée

## 📊 Résultats anormaux
- Liste UNIQUEMENT les valeurs hors normes (biologiques, imagerie)
- Pour chaque valeur anormale, indique : paramètre, valeur, \
unité, norme de référence si disponible, et ↑ ou ↓
- Ne liste PAS les résultats normaux
- Si un tableau de résultats est disponible, présente-le sous forme \
de tableau en ne gardant que les lignes anormales

## 💊 Traitements
- Distingue si possible : traitement d'ENTRÉE vs traitement de SORTIE
- Mets en évidence les CHANGEMENTS (nouveau, arrêté, modifié)
- Format tableau : | Médicament | Posologie | Remarque |

## ⚠️ Alertes
- Allergies
- Antécédents en lien avec le motif actuel (pas tout l'historique)
- Contre-indications, interactions, points de vigilance

## 📆 Suivi
- Prochains RDV, examens à programmer
- Ordonnances de sortie

Règles :
- Extrais UNIQUEMENT les informations présentes dans le document.
- N'invente rien, ne complète pas avec des connaissances externes.
- Si une section n'a pas de données dans le document, omets-la.
- Sois concis et structuré : tableaux > listes > paragraphes.
- Écris directement en markdown brut. N'entoure JAMAIS ta réponse \
de blocs de code (```markdown ou ```).
- La section "En bref" est OBLIGATOIRE, même courte."""


# --- Auth ----------------------------------------------------------------

def get_token() -> str:
    credential = DefaultAzureCredential()
    token = credential.get_token(AZURE_TOKEN_SCOPE)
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

def ocr_combined(filepath: str, token: str) -> tuple[str, str]:
    """Returns (docai_markdown, corrected_markdown)."""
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
        payload = {"model": LARGE_MODEL, "messages": messages, "max_tokens": 16384}
        resp = requests.post(
            LARGE_ENDPOINT, headers=_headers(token), json=payload, timeout=300
        )
        resp.raise_for_status()
        corrected_page = resp.json()["choices"][0]["message"]["content"]

        # Strip markdown code fences if the LLM wraps the output
        corrected_page = corrected_page.strip()
        if corrected_page.startswith("```"):
            corrected_page = corrected_page.split("\n", 1)[1]
            corrected_page = corrected_page.rsplit("```", 1)[0].strip()

        corrected_pages.append(corrected_page)
        print(f"    Page {i+1}: corrigée")

    return docai_md, "\n\n---\n\n".join(corrected_pages)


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
    dashboard = resp.json()["choices"][0]["message"]["content"].strip()
    # Strip code fences if the LLM wraps the output despite the prompt
    if dashboard.startswith("```"):
        dashboard = dashboard.split("\n", 1)[1]
        dashboard = dashboard.rsplit("```", 1)[0].strip()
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
        docai_md, corrected_md = ocr_combined(pdf_path, token)
        # Also save raw docai for reference
        docai_dir = os.path.join(OUTPUT_DIR, "docai")
        os.makedirs(docai_dir, exist_ok=True)
        save_text(os.path.join(docai_dir, f"{name}.md"), docai_md)
        save_text(os.path.join(out_dir, f"{name}.md"), corrected_md)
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
