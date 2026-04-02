import re
import time
import json
import pymupdf
from pathlib import Path, PurePath
from typing import Callable, Optional, Union
from . import parser, renderer as pdf_transform, resolver as definitions
from ..utils import bib_utils as title_year_extractor
from .visuals import ConfidenceVisualizer


def _source_to_confidence(source: str) -> str:
    """Map resolution source directly to confidence level.
    Per paper §5.2:
        HIGH   = DIE (deterministic regex extraction)
        MEDIUM = RAG (SLM inference that passed all post-filters)
        LOW    = Discarded (not rendered)
    """
    if source == "DIE":
        return "HIGH"
    return "MEDIUM"


async def annotate(
    path,
    out_path: Optional[Union[Path, str]] = None,
    GROQ_API_KEY: str = None,
    use_local_llm: bool = True,
    scaling: float = 1.2,
    find_references: bool = True,
    find_abbreviation: bool = True,
    find_symbols: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    model: str = "gemma3:4b",
):
    """
    Annotate a PDF with citation titles and abbreviation/symbol full-forms.

    Returns [out_path, processed_count, log] where log contains detailed
    timing metrics and annotation counts per category.
    """

    def _progress(step: str, done: int, total: int):
        if progress_callback:
            progress_callback(step, done, total)

    dest = PurePath(path)
    processed = 0
    _ann_data: dict = {"citations": [], "abbreviations": [], "symbols": []}
    _resolved_data: dict = {"citations": [], "abbreviations": [], "symbols": []}

    t_total_start = time.perf_counter()
    step_times: dict = {
        "scaling_seconds": 0.0,
        "references_seconds": 0.0,
        "abbreviations_seconds": 0.0,
        "symbols_seconds": 0.0,
        "save_seconds": 0.0,
    }

    _phase1_elapsed: float = 0.0
    _phase2_elapsed: float = 0.0

    _ilv_rejections: int = 0

    refs_log = {"found_total": 0, "annotated_count": 0}
    abbs_log = {"found_total": 0, "annotated_count": 0, "annotated_green": 0,
                "annotated_orange": 0, "annotated_red": 0}
    syms_log = {"found_total": 0, "annotated_count": 0, "annotated_green": 0,
                "annotated_orange": 0, "annotated_red": 0,
                "regex_resolved": 0, "slm_resolved": 0, "unique_found": 0}

    try:
        original_doc = pymupdf.open(str(dest))

        t0 = time.perf_counter()
        scaled_doc, original_bboxes = pdf_transform.scale_content_horizontally(
            original_doc,
            scaling,
            progress_callback=lambda d, t: _progress("Scaling PDF pages", d, t),
        )
        _progress("Scaling PDF pages", 1, 1)
        step_times["scaling_seconds"] = round(time.perf_counter() - t0, 3)

        if find_symbols:
            t0 = time.perf_counter()

            parser.prepare_ocr_model(
                progress_callback=lambda d, t: _progress("Preparing OCR model", d, t),
            )

            symbols = parser.find_symbols(
                original_doc,
                progress_callback=lambda d, t: _progress("Scanning for symbols", d, t),
            )
            _progress("Scanning for symbols", 1, 1)
            syms_log["found_total"] = len(symbols)

            initial_sym_counts: dict = {}
            for sym in symbols:
                sym_text = sym["text"]
                initial_sym_counts[sym_text] = initial_sym_counts.get(sym_text, 0) + 1

            sym_context_map: dict = {}
            for sym in symbols:
                sym_text = sym["text"]
                if sym_text not in sym_context_map:
                    sym_context_map[sym_text] = sym.get("context", "")

            unique_syms = list(initial_sym_counts.keys())
            syms_log["unique_found"] = len(unique_syms)
            sym_meaning_map: dict = {}

            import pymupdf as _pymupdf_phase1
            _t_sym_s1 = time.perf_counter()
            _phase1_doc = _pymupdf_phase1.open(str(dest))
            _full_text = " ".join(page.get_text() for page in _phase1_doc)
            _phase1_doc.close()

            regex_resolved = definitions.extract_symbol_definitions_regex(
                _full_text, unique_syms
            )

            for sym_text, res in regex_resolved.items():
                if res and res.get("meaning") not in ["NOT_FOUND", None, ""]:
                    res["confidence"] = "MEDIUM"
                    sym_meaning_map[sym_text] = res
            _phase1_elapsed += time.perf_counter() - _t_sym_s1

            unresolved_syms = [s for s in unique_syms if s not in sym_meaning_map]
            syms_log["regex_resolved"] = len(sym_meaning_map)

            _progress("Extracting symbol meanings", 0, len(unique_syms))
            regex_done = len(unique_syms) - len(unresolved_syms)

            for i, sym_text in enumerate(unresolved_syms):
                context = sym_context_map.get(sym_text, "")

                _t_sym_s2 = time.perf_counter()
                res = definitions.find_symbol_meaning(
                    sym_text,
                    context,
                    pdf_path=str(dest),
                    groq_api_key=GROQ_API_KEY,
                    use_local_llm=use_local_llm,
                    _regex_cache=regex_resolved,
                    model=model,
                )
                _phase2_elapsed += time.perf_counter() - _t_sym_s2
                if res and res.get("meaning") not in ["NOT_FOUND", None, ""]:
                    source = res.get("source", "RAG")
                    confidence = _source_to_confidence(source)
                    res["confidence"] = confidence
                    sym_meaning_map[sym_text] = res

                _progress("Extracting symbol meanings", regex_done + i + 1, len(unique_syms))

            syms_log["slm_resolved"] = len(sym_meaning_map) - syms_log["regex_resolved"]

            for _sym_text, _res in sym_meaning_map.items():
                _meaning = _res.get("meaning")
                _conf = _res.get("confidence", "MEDIUM")
                if _meaning and _meaning != "NOT_FOUND":
                    _resolved_data["symbols"].append({
                        "text": _sym_text,
                        "meaning": _meaning,
                        "definition": _meaning,
                        "confidence": _conf,
                        "source": _res.get("source", "DIE")
                    })

            sym_occurrence_count: dict = {}
            sym_added_pages: dict = {}
            total_symbols = len(symbols)

            for i, sym in enumerate(symbols):
                sym_text = sym["text"]
                page = sym.get("page")
                sym_occurrence_count[sym_text] = sym_occurrence_count.get(sym_text, 0) + 1

                if sym_text not in sym_added_pages:
                    sym_added_pages[sym_text] = set()

                if sym_text not in sym_meaning_map:
                    _progress("Annotating symbols", i + 1, total_symbols or 1)
                    continue

                meaning = sym_meaning_map[sym_text].get("meaning")

                confidence = sym_meaning_map[sym_text].get("confidence", "MEDIUM")

                if not meaning or meaning == "NOT_FOUND":
                    _progress("Annotating symbols", i + 1, total_symbols or 1)
                    continue

                if page in sym_added_pages[sym_text]:
                    _progress("Annotating symbols", i + 1, total_symbols or 1)
                    continue

                location_data = {
                    "page": page,
                    "column": sym.get("column"),
                    "bbox": sym.get("bbox"),
                }
                placed = pdf_transform.add_symbol_definition_to_margin(
                    doc=scaled_doc,
                    scaling_factor=scaling,
                    symbol=sym_text,
                    meaning=meaning,
                    description=None,
                    original_location=location_data,
                    original_content_bboxes=original_bboxes,
                    confidence=confidence,
                )
                if placed:
                    processed += 1
                    sym_added_pages[sym_text].add(page)
                    syms_log["annotated_count"] += 1
                    if confidence == "HIGH":
                        syms_log["annotated_green"] += 1
                    else:
                        syms_log["annotated_orange"] += 1
                    _ann_data["symbols"].append({
                        "text": sym_text,
                        "meaning": meaning,
                        "definition": meaning,
                        "page": page,
                        "confidence": confidence,
                    })

                _progress("Annotating symbols", i + 1, total_symbols or 1)

            step_times["symbols_seconds"] = round(time.perf_counter() - t0, 3)

        if find_abbreviation:
            t0 = time.perf_counter()

            abbs = parser.find_abbreviations(
                original_doc,
                progress_callback=lambda d, t: _progress("Scanning for abbreviations", d, t),
            )
            _progress("Scanning for abbreviations", 1, 1)
            abbs_log["found_total"] = len(abbs)

            initial_abbr_counts: dict = {}
            for abbr in abbs:
                abbr_text = abbr["text"]
                initial_abbr_counts[abbr_text] = initial_abbr_counts.get(abbr_text, 0) + 1


            abbr_context_map: dict = {}
            for abbr_info in abbs:
                a_text = abbr_info["text"]
                if a_text not in abbr_context_map:
                    abbr_context_map[a_text] = abbr_info.get("sentence_context", "")

            unique_list = [t for t, c in initial_abbr_counts.items() if c >= 2]
            to_process_abbs = [
                {"id": abbr, "abbr": abbr, "context": abbr_context_map.get(abbr)} 
                for abbr in unique_list
            ]

            full_form_map: dict = {}
            _progress("Looking up full forms", 0, len(to_process_abbs))

            for i, item in enumerate(to_process_abbs):
                _t_abb = time.perf_counter()
                res = definitions.find_full_form(
                    item["abbr"],
                    pdf_path=str(dest),
                    local_context=item.get("context"),
                    groq_api_key=GROQ_API_KEY,
                    use_local_llm=use_local_llm,
                    model=model,
                )
                _abb_elapsed = time.perf_counter() - _t_abb


                if res and res.get("using_llm"):
                    _phase2_elapsed += _abb_elapsed

                    if res.get("ilv_rejected"):
                        _ilv_rejections += 1
                else:
                    _phase1_elapsed += _abb_elapsed

                if res and res.get("ans") not in ["NOT_FOUND", None, ""]:
                    source = "DIE" if not res.get("using_llm") else "RAG"
                    confidence = "HIGH" if source == "DIE" else "MEDIUM"
                    res["confidence"] = confidence
                    full_form_map[item["id"]] = res

                _progress("Looking up full forms", i + 1, len(to_process_abbs))

            for _abbr_id, _res in full_form_map.items():
                _def = _res.get("ans")
                _conf = _res.get("confidence", "MEDIUM")
                if _def and _def != "NOT_FOUND":
                    _resolved_data["abbreviations"].append({
                        "text": _abbr_id,
                        "definition": _def,
                        "confidence": _conf,
                        "source": _res.get("source", "DIE")
                    })

            abbr_occurrence_count: dict = {}
            abbr_last_annotated_page: dict = {}
            total_abbs = len(abbs)

            for i, abbr in enumerate(abbs):
                abbr_text = abbr["text"]
                page = abbr.get("page")
                abbr_occurrence_count[abbr_text] = abbr_occurrence_count.get(abbr_text, 0) + 1

                if abbr_text not in full_form_map:
                    _progress("Annotating abbreviations", i + 1, total_abbs or 1)
                    continue

                last_page = abbr_last_annotated_page.get(abbr_text)
                if last_page is not None and (page - last_page) <= 5:
                    _progress("Annotating abbreviations", i + 1, total_abbs or 1)
                    continue

                definition = full_form_map[abbr_text].get("ans")

                confidence = full_form_map[abbr_text].get("confidence", "MEDIUM")

                if not definition or definition == "NOT_FOUND":
                    _progress("Annotating abbreviations", i + 1, total_abbs or 1)
                    continue

                if last_page is None:
                    context = abbr.get("sentence_context", "")
                    if re.search(rf'\({re.escape(abbr_text)}\)', context):
                        abbr_last_annotated_page[abbr_text] = page
                        _progress("Annotating abbreviations", i + 1, total_abbs or 1)
                        continue

                location_data = {
                    "page": page,
                    "column": abbr.get("column"),
                    "bbox": abbr.get("bbox"),
                }
                placed = pdf_transform.add_definition_to_margin(
                    doc=scaled_doc,
                    scaling_factor=scaling,
                    main_word=abbr_text,
                    definition=definition,
                    original_location=location_data,
                    original_content_bboxes=original_bboxes,
                    confidence=confidence,
                )
                if placed:
                    processed += 1
                    abbr_last_annotated_page[abbr_text] = page
                    abbs_log["annotated_count"] += 1
                    if confidence == "HIGH":
                        abbs_log["annotated_green"] += 1
                    else:
                        abbs_log["annotated_orange"] += 1
                    _ann_data["abbreviations"].append({
                        "text": abbr_text,
                        "definition": definition,
                        "page": page,
                        "confidence": confidence,
                    })

                _progress("Annotating abbreviations", i + 1, total_abbs or 1)

            step_times["abbreviations_seconds"] = round(time.perf_counter() - t0, 3)

        if find_references:
            t0 = time.perf_counter()

            refs_db = parser.build_references_db(
                original_doc,
                GROQ_API_KEY,
                use_local_llm=use_local_llm,
                progress_callback=lambda d, t: _progress("Building references database", d, t),
                model=model,
            )
            refs_log["bib_total"] = refs_db.get("bib_stats", {}).get("total", 0)
            refs_log["bib_resolved"] = refs_db.get("bib_stats", {}).get("resolved", 0)
            refs_log["regex_resolved"] = refs_db.get("bib_stats", {}).get("regex_resolved", 0)
            refs_log["slm_resolved"] = refs_db.get("bib_stats", {}).get("slm_resolved", 0)
            numeric_refs_db = refs_db.get("numeric", {})
            author_year_refs_db = refs_db.get("author_year", {})

            refs = parser.find_references(original_doc)
            total_refs = len(refs)
            refs_log["found_total"] = total_refs
            cited_refs = set()
            _resolved_ref_keys = set()

            for i, ref in enumerate(refs):
                ref_format = ref.get("format_type", "NUMERIC_BRACKET")
                if ref_format == "NUMERIC_BRACKET":
                    ref_key = ref.get("number")
                    ref_info = numeric_refs_db.get(ref_key)
                elif ref_format == "ALPHA_KEY":
                    ref_key = ref.get("alpha_key")
                    ref_info = author_year_refs_db.get(ref_key) if ref_key else None
                else:
                    author_key = ref.get("author_key")
                    year = ref.get("year")
                    ref_key = f"{author_key}_{year}" if author_key and year else None
                    ref_info = author_year_refs_db.get(ref_key) if ref_key else None
                    if not ref_info and year:
                        ref_info = {"title": None, "year": year}


                definition = None


                cit_confidence = "HIGH"
                if ref_info:
                    title = ref_info.get("title")
                    year = ref_info.get("year")
                    definition = (
                        f"{title} ({year})".strip()
                        if title and title != "NOT_FOUND" and year and year != "NOT_FOUND"
                        else None
                    )

                    ref_source = ref_info.get("source")
                    if ref_source == "slm":
                        cit_confidence = "MEDIUM"

                if ref_key and definition and ref_key not in _resolved_ref_keys:
                    _resolved_ref_keys.add(ref_key)
                    _resolved_data["citations"].append({
                        "text": ref["text"],
                        "definition": definition,
                        "confidence": cit_confidence,
                        "source": ref_source or "DIE"
                    })

                if ref_key in cited_refs:
                    _progress("Annotating references", i + 1, total_refs or 1)
                    continue

                if definition:
                    location_data = {"page": ref["page"], "column": ref["column"], "bbox": ref["bbox"]}
                    placed = pdf_transform.add_definition_to_margin(
                        doc=scaled_doc,
                        scaling_factor=scaling,
                        main_word=f"{ref['text']}",
                        definition=definition,
                        original_location=location_data,
                        original_content_bboxes=original_bboxes,
                    )
                    if placed:
                        cited_refs.add(ref_key)
                        processed += 1
                        refs_log["annotated_count"] += 1
                        _ann_data["citations"].append({
                            "text": ref["text"],
                            "definition": definition,
                            "page": ref["page"],
                            "confidence": cit_confidence,
                        })

                _progress("Annotating references", i + 1, total_refs or 1)

            step_times["references_seconds"] = round(time.perf_counter() - t0, 3)

            _ref_total = refs_log.get("bib_total", 0)
            _ref_regex = refs_log.get("regex_resolved", 0)
            _ref_slm   = refs_log.get("slm_resolved", 0)
            _ref_t     = step_times["references_seconds"]
            if _ref_total > 0:
                _phase1_elapsed += _ref_t * (_ref_regex / _ref_total)
                _phase2_elapsed += _ref_t * (_ref_slm   / _ref_total)
            else:
                _phase1_elapsed += _ref_t

        t0 = time.perf_counter()
        _progress("Saving annotated PDF", 0, 1)

        if not out_path:
            timestamp = int(time.time())
            out_path = Path(dest.parent) / f"{dest.stem}_glossed_{timestamp}.pdf"
        else:
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)

        pdf_transform.add_confidence_legend(scaled_doc)
        scaled_doc.save(str(out_path))

        json_path = out_path.with_suffix(".json")
        with open(str(json_path), "w", encoding="utf-8") as f:
            json.dump(_ann_data, f, ensure_ascii=False, indent=2)

        resolved_json_path = json_path.parent / (json_path.stem + "_resolved.json")
        with open(str(resolved_json_path), "w", encoding="utf-8") as f:
            json.dump(_resolved_data, f, ensure_ascii=False, indent=2)

        _progress("Saving annotated PDF", 1, 1)
        step_times["save_seconds"] = round(time.perf_counter() - t0, 3)

        total_elapsed = round(time.perf_counter() - t_total_start, 3)
        step_times["total_seconds"] = total_elapsed

        step_times["parsing_seconds"]   = step_times["scaling_seconds"]
        step_times["phase1_seconds"]    = round(_phase1_elapsed, 3)
        step_times["phase2_seconds"]    = round(_phase2_elapsed, 3)
        step_times["rendering_seconds"] = step_times["save_seconds"]

        log = {
            "references":    refs_log,
            "abbreviations": abbs_log,
            "symbols":       syms_log,
            "timing":        step_times,
            "ilv_rejections": _ilv_rejections,
            "resolved_json_path": str(resolved_json_path),
            "resolved_counts": {
                "citations": len(_resolved_data["citations"]),
                "abbreviations": len(_resolved_data["abbreviations"]),
                "symbols": len(_resolved_data["symbols"]),
            },
        }

        return [out_path, processed, log]

    except Exception as e:
        raise RuntimeError(f"Annotation failed: {e}") from e