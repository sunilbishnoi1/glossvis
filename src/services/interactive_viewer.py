import json
import os
import shutil
import asyncio
import traceback
from pathlib import Path
from typing import List, Dict, Optional
from flask import Flask, render_template, send_from_directory, jsonify, request, abort, Response
from werkzeug.utils import secure_filename
import webbrowser
import threading
import time
import queue


class AnnotationData:
    """Structured annotation data for interactive exploration."""

    def __init__(self):
        self.citations: List[Dict] = []
        self.abbreviations: List[Dict] = []
        self.symbols: List[Dict] = []

    def to_dict(self) -> Dict:
        return {
            "citations": self.citations,
            "abbreviations": self.abbreviations,
            "symbols": self.symbols,
            "stats": {
                "total_citations": len(self.citations),
                "total_abbreviations": len(self.abbreviations),
                "total_symbols": len(self.symbols),
                "total_annotations": len(self.citations) + len(self.abbreviations) + len(self.symbols),
            },
        }


def _load_annotation_data(annotated_dir: Path, stem: str) -> AnnotationData:
    """Load the sidecar JSON for a given PDF stem (e.g. '01' for 01.pdf)."""
    data = AnnotationData()
    json_path = annotated_dir / f"{stem}.json"
    if not json_path.exists():
        return data
    try:
        with open(str(json_path), "r", encoding="utf-8") as f:
            raw = json.load(f)
        data.citations = raw.get("citations", [])
        data.abbreviations = raw.get("abbreviations", [])
        data.symbols = raw.get("symbols", [])
    except Exception:
        pass
    return data


class InteractiveViewer:
    """
    Flask-based interactive viewer for annotated PDFs.

    Supports multi-paper browsing: scans `annotated_dir` for all *.pdf files
    and exposes an API for dynamic paper switching without a page reload.
    """

    ALLOWED_EXTENSIONS = {".pdf"}
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB

    def __init__(self, annotated_dir: str):
        self.annotated_dir = Path(annotated_dir).resolve()
        self._upload_dir = self.annotated_dir / "_uploads"
        self._upload_dir.mkdir(parents=True, exist_ok=True)
        self._processing_progress: Dict[str, queue.Queue] = {}
        self.app = Flask(
            __name__,
            template_folder=str(Path(__file__).parent.parent / "viewer"),
            static_folder=str(Path(__file__).parent.parent / "static"),
        )
        self.app.config["MAX_CONTENT_LENGTH"] = self.MAX_CONTENT_LENGTH
        self._setup_routes()


    def _list_papers(self) -> List[Dict]:
        """Return sorted list of available annotated PDFs."""
        pdfs = sorted(self.annotated_dir.glob("*.pdf"))
        return [{"filename": p.name, "stem": p.stem} for p in pdfs]

    def _safe_stem(self, stem: str) -> str:
        """Validate stem to prevent path traversal."""
        # Allow only alphanumeric, underscore, hyphen, dot
        import re
        if not re.fullmatch(r"[\w\-\.]+", stem):
            abort(400, "Invalid paper identifier.")
        return stem


    def _setup_routes(self):

        @self.app.route("/")
        def index():
            papers = self._list_papers()
            first = papers[0]["filename"] if papers else ""
            
            # Try to load existing API key from config for convenience
            existing_key = ""
            config_path = Path.home() / ".glosser_config"
            if config_path.exists():
                try:
                    with open(str(config_path), "r") as f:
                        existing_key = json.load(f).get("GROQ_API_KEY", "")
                except Exception:
                    pass
            
            return render_template(
                "viewer.html", 
                initial_pdf=first, 
                paper_count=len(papers),
                saved_api_key=existing_key
            )

        @self.app.route("/pdf/<path:filename>")
        def serve_pdf(filename):
            """Serve any annotated PDF from the annotated_papers directory."""
            safe_name = Path(filename).name  # strip any directory component
            target = self.annotated_dir / safe_name
            if not target.exists() or target.suffix.lower() != ".pdf":
                abort(404)
            return send_from_directory(str(self.annotated_dir), safe_name)

        @self.app.route("/api/papers")
        def list_papers():
            """List all annotated PDFs available for viewing."""
            return jsonify(self._list_papers())

        @self.app.route("/api/annotations")
        def get_annotations():
            """
            Return annotations for a specific paper.
            Query param: ?paper=01  (stem without extension)
            Falls back to the first available paper if omitted.
            """
            stem = request.args.get("paper", "")
            if not stem:
                papers = self._list_papers()
                stem = papers[0]["stem"] if papers else ""
            if not stem:
                return jsonify({"citations": [], "abbreviations": [], "symbols": [], "stats": {}})
            self._safe_stem(stem)
            data = _load_annotation_data(self.annotated_dir, stem)
            return jsonify(data.to_dict())

        @self.app.route("/api/filter")
        def filter_annotations():
            """Filter annotations by type, confidence, and search query."""
            stem = request.args.get("paper", "")
            if not stem:
                papers = self._list_papers()
                stem = papers[0]["stem"] if papers else ""

            annotation_type = request.args.get("type", "all")
            confidence_filter = request.args.get("confidence") or request.args.get("min_confidence", "ALL").upper()
            search_query = request.args.get("search", "").lower()

            if stem:
                self._safe_stem(stem)
                ann_data = _load_annotation_data(self.annotated_dir, stem)
            else:
                ann_data = AnnotationData()

            def _keep(ann: Dict, meaning_key: str = "definition") -> bool:
                conf = ann.get("confidence", "MEDIUM").upper()
                if confidence_filter == "HIGH" and conf != "HIGH":
                    return False
                if confidence_filter == "MEDIUM" and conf != "MEDIUM":
                    return False
                if search_query:
                    text = (ann.get("text") or "").lower()
                    defn = (ann.get(meaning_key) or ann.get("meaning") or "").lower()
                    if search_query not in text and search_query not in defn:
                        return False
                return True

            filtered = {
                "citations": [a for a in ann_data.citations if _keep(a)] if annotation_type in ("all", "citations") else [],
                "abbreviations": [a for a in ann_data.abbreviations if _keep(a)] if annotation_type in ("all", "abbreviations") else [],
                "symbols": [a for a in ann_data.symbols if _keep(a, "meaning")] if annotation_type in ("all", "symbols") else [],
            }
            return jsonify(filtered)

        @self.app.route("/api/citation_network")
        def get_citation_network():
            """Citation network for D3.js visualisation."""
            stem = request.args.get("paper", "")
            if not stem:
                papers = self._list_papers()
                stem = papers[0]["stem"] if papers else ""

            citations = []
            if stem:
                self._safe_stem(stem)
                citations = _load_annotation_data(self.annotated_dir, stem).citations

            nodes = [{"id": "current_paper", "label": f"Paper {stem}", "type": "root", "radius": 10}]
            links = []
            for i, citation in enumerate(citations):
                node_id = f"cite_{i}"
                nodes.append({
                    "id": node_id,
                    "label": citation.get("definition", "Unknown"),
                    "type": "citation",
                    "confidence": citation.get("confidence", "MEDIUM"),
                    "radius": 5,
                })
                links.append({"source": "current_paper", "target": node_id, "strength": 1})

            return jsonify({"nodes": nodes, "links": links})

        @self.app.route("/api/ollama_models")
        def list_ollama_models():
            """Query the local Ollama server for available models."""
            import urllib.request
            try:
                req = urllib.request.Request("http://localhost:11434/api/tags")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode())
                models = []
                for m in data.get("models", []):
                    name = m.get("name", "")
                    size_bytes = m.get("size", 0)
                    size_gb = round(size_bytes / (1024 ** 3), 1) if size_bytes else None
                    models.append({
                        "name": name,
                        "size": f"{size_gb} GB" if size_gb else "—",
                        "family": m.get("details", {}).get("family", ""),
                        "parameter_size": m.get("details", {}).get("parameter_size", ""),
                    })
                return jsonify({"models": models, "online": True})
            except Exception:
                return jsonify({"models": [], "online": False})

        @self.app.route("/api/log_interaction", methods=["POST"])
        def log_interaction():
            interaction = request.json
            print(f"[INTERACTION LOG] {interaction}")
            return jsonify({"status": "logged"})

        @self.app.route("/api/upload", methods=["POST"])
        def upload_pdf():
            """Accept a PDF upload and prepare it for processing."""
            if "file" not in request.files:
                return jsonify({"error": "No file provided."}), 400
            file = request.files["file"]
            if not file.filename:
                return jsonify({"error": "Empty filename."}), 400
            ext = Path(file.filename).suffix.lower()
            if ext not in self.ALLOWED_EXTENSIONS:
                return jsonify({"error": f"Only PDF files are accepted (got {ext})."}), 400

            safe_name = secure_filename(file.filename)
            upload_path = self._upload_dir / safe_name
            file.save(str(upload_path))

            job_id = Path(safe_name).stem
            return jsonify({"job_id": job_id, "filename": safe_name})

        @self.app.route("/api/process")
        def process_pdf():
            """
            Run the annotation pipeline on an uploaded PDF.
            Streams progress via Server-Sent Events (SSE).

            Query params:
                job_id   – stem returned from /api/upload
                filename – original filename
                local    – '1' to use local Ollama, '0' for GROQ  (default: '1')
                api_key  – GROQ API key (if local=0)
                model    – Ollama model name (default: 'gemma3:4b')
            """
            job_id = request.args.get("job_id", "")
            filename = request.args.get("filename", "")
            use_local = request.args.get("local", "1") == "1"
            api_key = request.args.get("api_key", "") or None
            model_name = request.args.get("model", "gemma3:4b")

            upload_path = self._upload_dir / filename
            if not upload_path.exists():
                return jsonify({"error": "Uploaded file not found. Upload first."}), 404

            # Update saved API key if provided
            if api_key and not use_local:
                try:
                    config_path = Path.home() / ".glosser_config"
                    with open(str(config_path), "w") as f:
                        json.dump({"GROQ_API_KEY": api_key}, f)
                except Exception:
                    pass

            progress_q: queue.Queue = queue.Queue()
            self._processing_progress[job_id] = progress_q

            def _run_pipeline():
                """Run annotation in a background thread with its own event loop."""
                try:
                    from src.main import annotate

                    out_path = self.annotated_dir / f"{job_id}.pdf"

                    def on_progress(step: str, done: int, total: int):
                        pct = int((done / total) * 100) if total else 100
                        progress_q.put({"type": "progress", "step": step, "pct": pct})

                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    result = loop.run_until_complete(
                        annotate(
                            path=str(upload_path),
                            out_path=str(out_path),
                            GROQ_API_KEY=api_key,
                            use_local_llm=use_local,
                            progress_callback=on_progress,
                            model=model_name,
                        )
                    )
                    loop.close()

                    result_path, annotations_added, _log = result

                    # Copy the sidecar JSON next to the output PDF (same stem)
                    json_src = Path(str(result_path)).with_suffix(".json")
                    if json_src.exists():
                        json_dst = self.annotated_dir / f"{job_id}.json"
                        if json_src != json_dst:
                            shutil.copy2(str(json_src), str(json_dst))

                    progress_q.put({
                        "type": "done",
                        "annotations": annotations_added,
                        "stem": job_id,
                        "filename": f"{job_id}.pdf",
                    })
                except Exception as exc:
                    progress_q.put({"type": "error", "message": str(exc)})
                    traceback.print_exc()
                finally:
                    progress_q.put(None)  # sentinel

            threading.Thread(target=_run_pipeline, daemon=True).start()

            def event_stream():
                while True:
                    msg = progress_q.get()
                    if msg is None:
                        break
                    yield f"data: {json.dumps(msg)}\n\n"
                # Clean up
                self._processing_progress.pop(job_id, None)

            return Response(
                event_stream(),
                mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )


    def run(self, port: int = 5000, open_browser: bool = True):
        papers = self._list_papers()
        url = f"http://localhost:{port}"

        if open_browser:
            def _open():
                time.sleep(1.5)
                webbrowser.open(url)
            threading.Thread(target=_open, daemon=True).start()

        print(f"\n{'='*60}")
        print(f"  GlossVis Interactive Viewer")
        print(f"{'='*60}")
        print(f"  URL      : {url}")
        print(f"  Papers   : {len(papers)} annotated PDFs in {self.annotated_dir}")
        print(f"{'='*60}\n")
        print("Press Ctrl+C to stop the server\n")

        self.app.run(host="0.0.0.0", port=port, debug=False)



def launch_viewer(annotated_dir: str, port: int = 5000, open_browser: bool = True):
    """
    Launch the multi-paper interactive viewer.

    Args:
        annotated_dir: Directory containing annotated PDFs and their sidecar JSON files.
        port: Flask server port.
        open_browser: Whether to open the browser automatically.
    """
    viewer = InteractiveViewer(annotated_dir)
    viewer.run(port=port, open_browser=open_browser)



def extract_annotations_from_pdf(pdf_path: str) -> AnnotationData:
    """Load annotation metadata from the sidecar JSON for a single PDF."""
    p = Path(pdf_path).resolve()
    return _load_annotation_data(p.parent, p.stem)