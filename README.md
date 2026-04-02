<h1 align="center"> GlossVis: Visual Glossary Annotations for Scientific Papers </h1>

<h5 align="center"><em>Sunil Bishnoi, Arman Kashyap, Swapnil Mane, and Suman Kundu</em></h5>

## Introduction

**GlossVis** addresses the cognitive burden of scientific reading by embedding visual glossaries directly within PDF margins. By leveraging a dual-phase extraction pipeline (Deterministic Extraction and RAG-based Inference), it automates the resolution of citations, abbreviations, and symbols.

## Setup

```bash
pip install -r requirements.txt
```

### Implementation

The standalone core engine implementation can be found in [`src/engine/`](./src/engine/). It requires one of the ollama model to be downloaded locally

### Annotation and Viewing

- **Annotating a Paper:**
  To annotate a specific research paper (PDF)

  ```bash
  # Windows
  .\scripts\annotate.bat path\to\paper.pdf

  # Linux/Mac
  bash ./scripts/annotate.sh path\to\paper.pdf
  ```

- **Interactive Viewer:**
  To launch the interactive dashboard

  ```bash
  # Windows
  .\scripts\view.bat

  # Linux/Mac
  bash ./scripts/view.sh
  ```

### Evaluation

To run evaluation

```bash
# Windows
.\scripts\evaluate.bat

# Linux/Mac
bash ./scripts/evaluate.sh
```

## Snippets

<p align="center">
  <img src="https://anonymous.4open.science/r/glossvis-07F3/assets/overview.png" alt="Interactive viewer overview" width="900" />
</p>
<p align="center"><em>Interactive viewer overview with glossary sidebar and in-built paper reader.</em></p>

<p align="center">
  <img src="https://anonymous.4open.science/r/glossvis-07F3/assets/term-focus.png" alt="Interactive term highlight and definition panel" width="900" />
</p>
<p align="center"><em>Search terms, filter by confidence, and quickly jump to each term in the paper.</em></p>

## Acknowledgements

We gratitude to the following repositories for their wonderful works:

- [PyMuPDF](https://github.com/pymupdf/PyMuPDF)
- [LangChain](https://github.com/langchain-ai/langchain)
- [Ollama](https://github.com/ollama/ollama)
