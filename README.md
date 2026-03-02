# ocr_gr

OCR de documents PDF via Azure Mistral Document AI et/ou Mistral Large 3.

## Prérequis

```bash
pip install -r requirements.txt
sudo apt install poppler-utils  # nécessaire pour le mode large et le fallback images
az login                        # authentification Entra ID
```

## Utilisation

```bash
# Document AI seul
python ocr.py --mode docai

# Mistral Large 3 seul (vision)
python ocr.py --mode large

# Document AI + correction par Mistral Large 3
python ocr.py --mode combined

# Les 3 modes pour comparaison
python ocr.py --mode all
```

Les résultats sont sauvegardés dans `output/` avec les suffixes `_docai.md`, `_large.md` et `_combined.md`.
