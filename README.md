# GLOSSVIS: Visual Glossary Annotations for Scientific Papers

**GLOSSVIS** is an annotation system that embeds a visual glossary directly within PDF margins to support seamless, uninterrupted reading. It addresses the cognitive burden of resolve-by-search (context switching) for abbreviations, citations, and symbols in dense scientific documents.

## Key Features

- **In-situ Margin Annotations**: Automatically injects structural clarifications (citations, abbreviations, symbols) directly adjacent to the trigger tokens in the PDF margins.
- **Hybrid Extraction Pipeline**:
    - **Phase 1: Deterministic Information Extraction (DIE)**: Prioritizes high-precision, document-grounded extraction for author-defined terms.
    - **Phase 2: RAG-based SLM Inference**: Falls back to Retrieval-Augmented Generation using a Small Language Model (SLM) for implicitly defined or ambiguous terms.
- **Calibrated Visual Encoding**:
    - <span style="color:#10b981">●</span> **HIGH Confidence (Green)**: Verified author-defined terms (DIE-extracted).
    - <span style="color:#f59e0b">≈</span> **MEDIUM Confidence (Orange)**: Model-inferred interpretations that passed structural validation (SLM-RAG with Initial-Letter Validation).
    - **Uncertain Entries**: Low-confidence outputs are automatically discarded before rendering to prevent hallucinations.
- **Interactive Viewer**: Supports confidence filtering, click-to-page navigation, and deep annotation search for paper exploration.

## Repository Structure

- `/src`: Core implementation (PDF parsing, resolution services, and metadata tracking).
- `/src/viewer`: Frontend application for the web-based interactive viewer.
- `/eval`: Evaluation pipeline, metrics calculation, and results analysis.
- `/eval/results`: Raw execution logs and benchmark results.
- `requirements.txt`: Environment dependencies.

## Installation

```bash
# Clone the repo
git clone <anonymous-repo-url>
cd glossvis

# Install dependencies
pip install -r requirements.txt
```

## Usage

All functionality is accessed through the single root-level `start.py` script.

### 1. Launch the Interactive Viewer (default)
Point the viewer at a directory of annotated PDFs and their sidecar JSON files:
```bash
# Uses ./annotated_papers/ by default
python start.py

# Custom directory and port
python start.py --dir path/to/annotated_papers --port 8080
```
Then open `http://localhost:5000` in your browser (or the custom port).

### 2. Annotate a PDF
```bash
# Interactive prompts (LLM backend + PDF path)
python start.py annot

# Non-interactive with a local Ollama LLM
python start.py annot --pdf paper.pdf --local

# Non-interactive with the GROQ cloud API
python start.py annot --pdf paper.pdf --api --api-key YOUR_KEY
```
The annotated PDF and its sidecar JSON are written next to the input file. Pass the output directory to the viewer to explore results.

### 3. Full help
```bash
python start.py --help
python start.py annot --help
```

## Technical Details

GLOSSVIS preserves domain fidelity and reliability through:
- **DIE-first Strategy**: Structural correctness by reading definitions exactly as written by authors.
