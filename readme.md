# AI Policy Compliance Assistant

A tiny Streamlit app that reads a local policy library and answers:
> “Is it okay if I do this?”

It retrieves relevant policy snippets and gives a quick verdict with citations.

## Demo
- Local: `python -m streamlit run app.py`
- Cloud: Deployed on Streamlit Cloud

## How it works
- Embeddings via `all-MiniLM-L6-v2` (through `transformers`)
- Zero-shot classification for quick context inference
- Simple rule pre-checks (e.g., encryption for Confidential/Restricted)

## Folder structure
- `policies/` — your markdown policies
- `app.py` — Streamlit app

## Requirements
See `requirements.txt`. Cloud runtime pinned with `runtime.txt` (Python 3.11).
