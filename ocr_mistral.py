"""
Script OCR amélioré utilisant Mistral Document AI (OCR 3) via Azure AI.

Utilise des appels HTTP directs pour compatibilité Azure AI Services.

Améliorations par rapport au premier test (ocr-playground) :
  - table_format="html"  : préserve la structure des tableaux (résultats labo, etc.)
  - Post-traitement     : réinsère les tables HTML converties en markdown propre
  - extract_header/footer : sépare en-têtes et pieds de page du contenu principal
  - include_image_base64  : extrait les images embarquées dans le PDF
  - Sauvegarde page par page + markdown complet + JSON brut pour analyse
"""

import base64
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import httpx
from azure.identity import DefaultAzureCredential

# ── Configuration Azure AI ───────────────────────────────────────────────────
# L'URL complète du endpoint OCR sur Azure AI
AZURE_OCR_ENDPOINT = "https://aphpdemo.services.ai.azure.com/providers/mistral/azure/ocr"
AZURE_SCOPE = "https://cognitiveservices.azure.com/.default"
OCR_MODEL = "mistral-document-ai-2512"

# ── Dossiers ─────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PDF_DIR = SCRIPT_DIR.parent / "sample_imagePDF"
OUTPUT_DIR = SCRIPT_DIR / "ocr_results"


def get_azure_token() -> str:
    """Obtient un token Entra ID pour Azure AI Services."""
    credential = DefaultAzureCredential()
    token = credential.get_token(AZURE_SCOPE)
    return token.token


# ── Conversion HTML Table → Markdown Table ───────────────────────────────────

class _TableHTMLParser(HTMLParser):
    """Parse un <table> HTML et extrait les lignes/cellules."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[dict]] = []      # list of rows, each row = list of cells
        self._current_row: list[dict] | None = None
        self._current_cell: dict | None = None
        self._capture = False

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == "tr":
            self._current_row = []
        elif tag in ("td", "th"):
            colspan = int(attrs_dict.get("colspan", 1))
            self._current_cell = {"text": "", "colspan": colspan, "is_header": tag == "th"}
            self._capture = True

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._current_cell is not None:
            self._capture = False
            if self._current_row is not None:
                self._current_row.append(self._current_cell)
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None:
            self.rows.append(self._current_row)
            self._current_row = None

    def handle_data(self, data):
        if self._capture and self._current_cell is not None:
            self._current_cell["text"] += data


def _clean_cell_text(text: str) -> str:
    """Nettoie le texte d'une cellule : retire les | parasites, espaces excessifs."""
    text = text.strip()
    # Retirer les | en début/fin de valeur (artéfact OCR courant sur documents scannés)
    text = re.sub(r'^\|+\s*', '', text)
    text = re.sub(r'\s*\|+$', '', text)
    # Supprimer les pipes internes sauf s'ils sont dans une plage de valeurs (ex: 4.0-10.0)
    # Remplacer les | isolés entourés d'espaces
    text = re.sub(r'\s*\|\s*', ' ', text)
    text = text.strip()
    # Escaper les | qui restent pour ne pas casser le tableau markdown
    text = text.replace("|", "\\|")
    return text


def html_table_to_markdown(html_content: str) -> str:
    """
    Convertit une table HTML en tableau Markdown propre.
    Gère les colspan et nettoie les artéfacts OCR.
    """
    parser = _TableHTMLParser()
    parser.feed(html_content)

    if not parser.rows:
        return html_content  # fallback: retourner tel quel

    # Déterminer le nombre max de colonnes
    max_cols = 0
    for row in parser.rows:
        cols = sum(cell["colspan"] for cell in row)
        max_cols = max(max_cols, cols)

    if max_cols == 0:
        return html_content

    # Construire les lignes markdown
    md_lines = []
    for row_idx, row in enumerate(parser.rows):
        cells = []
        for cell in row:
            clean_text = _clean_cell_text(cell["text"])
            if cell["colspan"] > 1:
                cells.append(clean_text)
                # Remplir les colonnes supplémentaires du colspan
                cells.extend([""] * (cell["colspan"] - 1))
            else:
                cells.append(clean_text)
        # Compléter si pas assez de colonnes
        while len(cells) < max_cols:
            cells.append("")
        md_lines.append("| " + " | ".join(cells) + " |")

        # Ajouter le séparateur après la première ligne
        if row_idx == 0:
            md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")

    return "\n".join(md_lines)


def _inline_tables_into_markdown(markdown: str, tables: list[dict]) -> str:
    """
    Remplace les placeholders [tbl-X.html](tbl-X.html) dans le markdown
    par le contenu réel des tables, converti en markdown.
    """
    if not tables:
        return markdown

    # Construire un mapping id -> contenu markdown
    table_map = {}
    for table in tables:
        tbl_id = table.get("id", "")
        content = table.get("content", "") or table.get("html", "") or table.get("markdown", "")
        if content and "<table" in content.lower():
            table_map[tbl_id] = html_table_to_markdown(content)
        elif content:
            table_map[tbl_id] = content

    # Remplacer les placeholders dans le markdown
    for tbl_id, md_table in table_map.items():
        # Patterns possibles : [tbl-0.html](tbl-0.html) ou juste la référence
        placeholder_link = f"[{tbl_id}]({tbl_id})"
        if placeholder_link in markdown:
            markdown = markdown.replace(placeholder_link, md_table)
        else:
            # Essayer aussi un pattern sans le lien
            placeholder_simple = f"[{tbl_id}]"
            if placeholder_simple in markdown:
                markdown = markdown.replace(placeholder_simple, md_table)

    return markdown


def encode_pdf_to_base64(pdf_path: Path) -> str:
    """Encode un fichier PDF en base64."""
    with open(pdf_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def call_ocr_api(token: str, payload: dict) -> dict:
    """
    Appelle l'API OCR Mistral via Azure AI Services.
    Essaie plusieurs patterns d'URL pour trouver le bon endpoint.
    """
    urls_to_try = [
        AZURE_OCR_ENDPOINT,                                                # /providers/mistral/azure/ocr
        AZURE_OCR_ENDPOINT.replace("/ocr", "/v1/ocr"),                     # /providers/mistral/azure/v1/ocr
        "https://aphpdemo.services.ai.azure.com/v1/ocr",                   # /v1/ocr directement
    ]

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    last_error = None
    for url in urls_to_try:
        print(f"    Essai URL: {url}")
        try:
            with httpx.Client(timeout=300.0) as client:
                response = client.post(url, json=payload, headers=headers)
                if response.status_code == 200:
                    print(f"    ✓ Succès avec {url}")
                    return response.json()
                else:
                    error_text = response.text[:300]
                    print(f"    → Erreur {response.status_code}: {error_text}")
                    last_error = f"{response.status_code}: {error_text}"
                    continue
        except Exception as e:
            last_error = str(e)
            print(f"    → Exception: {last_error}")
            continue

    raise RuntimeError(f"Toutes les URLs ont échoué. Dernière erreur: {last_error}")


def process_pdf(token: str, pdf_path: Path, output_folder: Path) -> dict:
    """
    Envoie un PDF à Mistral OCR et sauvegarde les résultats.
    """
    print(f"\n{'='*70}")
    print(f"  Traitement : {pdf_path.name}")
    print(f"{'='*70}")

    # Encoder le PDF en base64
    pdf_b64 = encode_pdf_to_base64(pdf_path)
    file_size_kb = pdf_path.stat().st_size / 1024
    print(f"  Taille du PDF : {file_size_kb:.1f} Ko")

    # Construire le payload avec options avancées
    payload = {
        "model": OCR_MODEL,
        "document": {
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{pdf_b64}",
        },
        "include_image_base64": True,
        "table_format": "html",
        "extract_header": True,
        "extract_footer": True,
    }

    print("  Envoi à Mistral OCR (avec options avancées)...")
    try:
        response_data = call_ocr_api(token, payload)
    except Exception as e1:
        # Fallback: essayer sans les options avancées
        print(f"  ⚠ Erreur avec options avancées, essai en mode basique...")
        payload_basic = {
            "model": OCR_MODEL,
            "document": {
                "type": "document_url",
                "document_url": f"data:application/pdf;base64,{pdf_b64}",
            },
            "include_image_base64": True,
        }
        response_data = call_ocr_api(token, payload_basic)

    # Créer le dossier de sortie
    output_folder.mkdir(parents=True, exist_ok=True)

    # ── Sauvegarder le JSON brut (version allégée sans images base64) ────
    json_path = output_folder / "response.json"
    response_light = json.loads(json.dumps(response_data))
    for page in response_light.get("pages", []):
        for img in page.get("images", []):
            if "image_base64" in img and img["image_base64"]:
                img["image_base64"] = f"[base64 data, {len(img['image_base64'])} chars]"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(response_light, f, ensure_ascii=False, indent=2)
    print(f"  ✓ JSON sauvegardé : {json_path.name}")

    # ── Traiter les pages ────────────────────────────────────────────────
    full_markdown_parts = []
    pages = response_data.get("pages", [])
    print(f"  Pages détectées : {len(pages)}")

    pages_dir = output_folder / "pages"
    pages_dir.mkdir(exist_ok=True)

    for page in pages:
        page_idx = page.get("index", 0)
        page_md_parts = []

        page_md_parts.append(f"<!-- ===== PAGE {page_idx + 1} ===== -->")

        # Récupérer les tables pour cette page
        tables = page.get("tables", [])

        # Header extrait
        header = page.get("header")
        if header:
            page_md_parts.append(f"<!-- HEADER -->\n{header}\n<!-- /HEADER -->")

        # Contenu principal (avec tables réinsérées)
        markdown_content = page.get("markdown", "")
        if markdown_content:
            # Réinsérer les tables extraites à leur emplacement original
            markdown_content = _inline_tables_into_markdown(markdown_content, tables)
            page_md_parts.append(markdown_content)

        # Footer extrait
        footer = page.get("footer")
        if footer:
            page_md_parts.append(f"<!-- FOOTER -->\n{footer}\n<!-- /FOOTER -->")

        # Sauvegarder le markdown de la page
        page_content = "\n\n".join(page_md_parts)
        page_file = pages_dir / f"page-{page_idx + 1}.md"
        with open(page_file, "w", encoding="utf-8") as f:
            f.write(page_content)

        # Sauvegarder les images extraites
        images = page.get("images", [])
        for img_idx, img in enumerate(images):
            img_b64 = img.get("image_base64", "")
            if img_b64:
                img_id = img.get("id", f"img-{img_idx}")
                ext = img_id.split(".")[-1] if "." in img_id else "png"
                img_filename = f"page-{page_idx + 1}_{img_id}"
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                try:
                    img_bytes = base64.b64decode(img_b64)
                    img_path = pages_dir / img_filename
                    with open(img_path, "wb") as f_img:
                        f_img.write(img_bytes)
                    print(f"    ✓ Image sauvegardée : {img_filename}")
                except Exception as img_err:
                    print(f"    ⚠ Erreur image {img_filename}: {img_err}")

        full_markdown_parts.append(page_content)

        # Stats par page
        n_images = len(images)
        n_tables = len(tables)
        n_links = len(page.get("hyperlinks", []))
        md_len = len(markdown_content)
        print(
            f"    Page {page_idx + 1}: "
            f"{md_len} chars, {n_tables} tables, {n_images} images, {n_links} liens"
        )

    # Sauvegarder le markdown complet
    full_md_path = output_folder / "markdown.md"
    with open(full_md_path, "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(full_markdown_parts))
    print(f"  ✓ Markdown complet sauvegardé : {full_md_path.name}")

    return response_data


def main():
    # Vérifier que le dossier PDF existe
    if not PDF_DIR.exists():
        print(f"ERREUR: Dossier PDF introuvable : {PDF_DIR}")
        sys.exit(1)

    # Lister les PDFs
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"ERREUR: Aucun PDF trouvé dans {PDF_DIR}")
        sys.exit(1)

    print(f"PDFs trouvés : {len(pdf_files)}")
    for p in pdf_files:
        print(f"  - {p.name}")

    # Obtenir le token Azure
    print("\nAuthentification Azure (Entra ID)...")
    token = get_azure_token()
    print("  ✓ Token obtenu")

    # Traiter chaque PDF
    for pdf_path in pdf_files:
        safe_name = pdf_path.stem
        output_folder = OUTPUT_DIR / safe_name
        try:
            process_pdf(token, pdf_path, output_folder)
        except Exception as e:
            print(f"\n  ✗ ERREUR pour {pdf_path.name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*70}")
    print(f"  Terminé ! Résultats dans : {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
