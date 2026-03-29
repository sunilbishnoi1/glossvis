import pymupdf
import re
from typing import List, Optional, Dict, Tuple
from . import definitions
from . import title_year_extractor

from PIL import Image
import io

try:
    from pix2tex.cli import LatexOCR
    latex_ocr_model = LatexOCR()
except Exception:
    latex_ocr_model = None


_NUMERIC_CITATION_PATTERN = re.compile(r'\[\s*(\d{1,3})\s*\]')
_NUMERIC_CITATION_CLUSTER_PATTERN = re.compile(r'\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})+)\s*\]')
_AUTHOR_YEAR_ET_AL_PATTERN = re.compile(r'\b([A-Z][A-Za-z\'\-]+)\s+et al\.\s*\(\s*((?:19|20)\d{2}[a-z]?)\s*\)')
_AUTHOR_YEAR_ET_AL_BRACKET_PATTERN = re.compile(r'\b([A-Z][A-Za-z\'\-]+)\s+et al\.\s*\[\s*((?:19|20)\d{2}[a-z]?)\s*\]')
_AUTHOR_YEAR_BRACKET_GROUP_PATTERN = re.compile(r'\[([^\[\]]*(?:19|20)\d{2}[a-z]?[^\[\]]*)\]')
_AUTHOR_YEAR_PARENTHESES_GROUP_PATTERN = re.compile(r'\(([^)]*(?:19|20)\d{2}[a-z]?[^)]*)\)')
_AUTHOR_YEAR_PART_PATTERN = re.compile(
    r'([A-Z][A-Za-z\'\-]+(?:\s+et al\.)?(?:\s+(?:and|&)\s+[A-Z][A-Za-z\'\-]+)*)\s*[,\.]?\s*((?:19|20)\d{2}[a-z]?)'
)
_ALPHA_CITATION_PATTERN = re.compile(r'\[([A-Z][A-Za-z+\d]{2,10})\]')
_ALPHA_KEY_CITATION_PATTERN = re.compile(r'\[([A-Z][A-Za-z]{1,2}\+?\d{2}[a-z]?)\]')
_YEAR_ONLY_PATTERN = re.compile(r'\b((?:19|20)\d{2})\b')
_YEAR_PATTERN = re.compile(r'\b((?:19|20)\d{2})[a-z]?\b')
_REFERENCE_ENTRY_START_PATTERN = re.compile(r"[A-Z][A-Za-z'\-]+,\s+[A-Z]")
_AUTHOR_PARTICLES = {"de", "del", "der", "van", "von", "da", "di", "la", "le"}

_RESERVED_OPERATORS = frozenset({
    '√', '∑', '∏', '∇', '∂', '∈', '∉', '⊆', '⊂', '⊤', '⊥', '⋆', '·', '±', '∗', '†', 
    '≈', '∼', '∝', '∞', '∫', '∬', '∭', '∮', '⊕', '⊗', '⊙', '∆', '∇', '≡',
    '=', '+', '-', '*', '/', '(', ')', '[', ']', '{', '}', '<', '>', '|', '!', '?',
    '→', '⇒'
})

def _get_sentence_context(text: str, match_text: str, n_sentences: int = 1) -> str:
    """Extract n_sentences before and after the sentence containing match_text."""
    if not text:
        return ""
        
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    match_idx = -1
    for i, s in enumerate(sentences):
        if match_text in s:
            match_idx = i
            break
            
    if match_idx == -1:
        return text[:500]
        
    start = max(0, match_idx - n_sentences)
    end = min(len(sentences), match_idx + n_sentences + 1)
    return " ".join(sentences[start:end])

def _canonical_year(year_text: str) -> Optional[str]:
    match = _YEAR_PATTERN.search(year_text.lower())
    return match.group(1) if match else None

def _extract_author_key_from_segment(segment: str) -> Optional[str]:
    text = segment.strip()
    if not text: return None
    text = re.sub(r'^\W+', '', text)
    text = re.sub(r'^(?:see|e\.g\.|cf\.|for example|for instance)\s+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\bet\s+al\.?$', '', text, flags=re.IGNORECASE).strip()
    text = re.split(r'\s+(?:and|&)\s+', text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    tokens = re.findall(r"[A-Za-z][A-Za-z'\-]+", text)
    if not tokens: return None
    for token in reversed(tokens):
        lowered = token.lower()
        if lowered not in _AUTHOR_PARTICLES and len(lowered) > 1:
            return re.sub(r"[^a-z]", "", lowered)
    return re.sub(r"[^a-z]", "", tokens[-1].lower())

def _extract_author_year_pairs_from_parenthetical(inner_text: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for part in re.split(r';', inner_text):
        part = part.strip()
        if not part: continue
        for match in _AUTHOR_YEAR_PART_PATTERN.finditer(part):
            author_key = _extract_author_key_from_segment(match.group(1))
            year = _canonical_year(match.group(2))
            if author_key and year:
                pairs.append((author_key, year))
    return pairs

def _find_references_start_page(doc: pymupdf.Document) -> Optional[int]:
    for page_idx in range(len(doc) - 1, -1, -1):
        page_text = doc[page_idx].get_text()
        match = re.search(r'\b(references|bibliography)\b', page_text, re.IGNORECASE)
        if match:
            return page_idx
    return None

def _extract_author_year_from_entry(entry_text: str) -> Optional[Tuple[str, str]]:
    text = re.sub(r"\s+", " ", entry_text).strip()
    if not text: return None
    text = re.sub(r'^\s*(?:\[[^\]]{1,15}\]|\d+[\.\)])\s*', '', text)
    year_match = _YEAR_PATTERN.search(text)
    if not year_match: return None
    year = _canonical_year(year_match.group(0))
    prefix = text[:year_match.start()].strip()
    author_match = re.match(r"([A-Z][A-Za-z'\-]+)\s*,", prefix)
    key = re.sub(r"[^a-z]", "", author_match.group(1).lower()) if author_match else _extract_author_key_from_segment(prefix)
    return (key, year) if key and year else None

def _is_plausible_reference(text: str) -> bool:
    if re.match(r'^\[\s*[^\]]{1,50}\s*\]', text):
        return True
    
    if not re.search(r'\b(?:19|20)\d{2}[a-z]?\b', text):
        return False
        
    if len(text) < 40 or text.isupper():
        return False
        
    if not (text[0].isupper() or text[0].isdigit() or text[0] == '['):
        return False

    return True

def _extract_author_year_entries(doc: pymupdf.Document, references_page: int) -> List[str]:
    entries = []
    stop_words = {"appendix", "appendices", "supplementary", "supplements", "declaration", "proof"}
    
    for page_num in range(references_page, doc.page_count):
        blocks = doc[page_num].get_text("blocks")
        for b in blocks:
            if b[6] != 0: continue 
            text = b[4].strip()
            if not text: continue
            
            lowered = text.lower()
            if lowered in ["references", "bibliography"]: 
                continue
            
            # Check for section headers that indicate end of references
            if len(text) < 80:
                 has_stop = False
                 for w in stop_words:
                     if re.search(rf"\b{w}\b", lowered):
                         has_stop = True
                         break
                 
                 if has_stop:
                     if (text.isupper() or (text and text[0].isupper())) and len(text.split()) < 10:
                         return entries

            if re.search(r"(?:^|\n)\[\d+\]", text):
                parts = re.split(r"(?:^|\n)(?=\[\d+\])", text)
                for p in parts:
                    p = p.strip().replace('\n', ' ')
                    if p: entries.append(p)
            elif re.search(r"(?:^|\n)\[[^\]]{1,50}\]", text):
                parts = re.split(r"(?:^|\n)(?=\[[^\]]{1,50}\])", text)
                for p in parts:
                    p = p.strip().replace('\n', ' ')
                    if p: entries.append(p)
            elif re.search(r'(?:^|\n)\d{1,3}\.\s+[A-Z][a-z]', text):
                newline_parts = re.split(r'(?:^|\n)(?=\d{1,3}\.\s+[A-Z][a-z])', text)
                newline_parts = [p.strip().replace('\n', ' ') for p in newline_parts if p.strip()]
                if len(newline_parts) > 1:
                    for p in newline_parts:
                        if p and re.search(r'\b(?:19|20)\d{2}\b', p):
                            entries.append(p)
                        elif p and _is_plausible_reference(p):
                            entries.append(p)
                else:
                    clean_text = text.replace('\n', ' ')
                    inline_parts = re.split(
                        r'(?<=[\.\]\)])\s+(?=\d{1,3}\.\s+[A-Z][a-z]{2,}[,:\s])',
                        clean_text
                    )
                    if len(inline_parts) > 1:
                        for p in inline_parts:
                            p = p.strip()
                            if p and re.search(r'\b(?:19|20)\d{2}\b', p):
                                entries.append(p)
                            elif p and _is_plausible_reference(p):
                                entries.append(p)
                    else:
                        # Single block — treat as one entry
                        if _is_plausible_reference(clean_text):
                            entries.append(clean_text)
            else:
                # For non-bracketed blocks, validate they look like references
                clean_text = text.replace('\n', ' ')
                if _is_plausible_reference(clean_text):
                    entries.append(clean_text)
                
    return entries

def build_references_db(doc: pymupdf.Document, groq_api_key: Optional[str] = None, use_local_llm: bool = False, progress_callback: Optional[callable] = None, model: str = "gemma3:4b") -> Dict[str, Dict]:
    db = {"numeric": {}, "author_year": {}, "bib_stats": {"total": 0, "resolved": 0}}
    ref_start_page = _find_references_start_page(doc)
    if ref_start_page is None: return db

    full_ref_text = ""
    ref_blocks = []
    for p in range(ref_start_page, doc.page_count):
        full_ref_text += doc[p].get_text() + "\n"
        for b in doc[p].get_text("blocks"):
            if b[6] == 0:
                text = b[4].strip()
                if text and text.lower() not in ["references", "bibliography"]:
                    ref_blocks.append(text.replace("\n", " "))

    all_entries = _extract_author_year_entries(doc, ref_start_page)
    to_process_refs = []

    for i, entry in enumerate(all_entries):
        # 1. Try to find a numeric index: [n] or n. or n)
        num_match = re.search(r"^\s*\[?(\d+)[\.\]\)]", entry[:20])
        if num_match:
            idx = int(num_match.group(1))
            to_process_refs.append({"id": f"num_{idx}", "text": entry})
            continue

        # 2. Try alpha-key [Bel+15] — before author-year so the tag is preserved
        alpha_match = _ALPHA_CITATION_PATTERN.match(entry)
        if alpha_match:
            to_process_refs.append({"id": f"alpha_{alpha_match.group(1)}", "text": entry})
            continue

        # 3. Try author-year
        ay = _extract_author_year_from_entry(entry)
        if ay:
            to_process_refs.append({"id": f"ay_{ay[0]}_{ay[1]}", "text": entry, "target_author": ay[0], "target_year": ay[1]})
            continue
            
        to_process_refs.append({"id": f"unresolved_{i}", "text": entry})

    citation_refs = find_references(doc)
    existing_numeric_ids = {int(r["id"][4:]) for r in to_process_refs if r["id"].startswith("num_")}
    existing_ay_ids = {r["id"] for r in to_process_refs if r["id"].startswith("ay_")}
    existing_alpha_ids = {r["id"] for r in to_process_refs if r["id"].startswith("alpha_")}

    for ref in citation_refs:
        ref_id = None
        search_regex = None
        
        if ref.get("format_type") == "NUMERIC_BRACKET":
            num = ref.get("number")
            if num and num not in existing_numeric_ids:
                ref_id = f"num_{num}"
                search_regex = rf"(?:^|\n)\[\s*{num}\s*\]|^\s*{num}\."
        elif ref.get("format_type") == "ALPHA_KEY":
            alpha_key = ref.get("alpha_key")
            if alpha_key:
                candidate_id = f"alpha_{alpha_key}"
                if candidate_id not in existing_alpha_ids:
                    ref_id = candidate_id
                    search_regex = rf"(?:^|\n)\[{re.escape(alpha_key)}\]"
        else:
            auth = ref.get("author_key")
            yr = ref.get("year")
            if auth and yr:
                key = f"ay_{auth}_{yr}"
                if key not in existing_ay_ids:
                    ref_id = key
                    search_regex = rf"{auth}.*?{yr}"

        if ref_id and search_regex:
            snippet = None
            for block_text in ref_blocks:
                if re.search(search_regex, block_text, re.IGNORECASE | re.DOTALL):
                    snippet = block_text
                    break
            if not snippet:
                match = re.search(search_regex, full_ref_text, re.IGNORECASE | re.DOTALL)
                if match:
                    start_idx = max(0, match.start() - 300)
                    end_idx = min(len(full_ref_text), match.end() + 300)
                    snippet = full_ref_text[start_idx:end_idx].replace('\n', ' ')
            
            if snippet:
                to_process_refs.append({"id": ref_id, "text": snippet})
                if ref_id.startswith("num_"): existing_numeric_ids.add(int(ref_id[4:]))
                elif ref_id.startswith("ay_"): existing_ay_ids.add(ref_id)
                elif ref_id.startswith("alpha_"): existing_alpha_ids.add(ref_id)
            elif ref.get("format_type") == "NUMERIC_BRACKET":
                db["numeric"][ref.get("number")] = {"title": None, "year": None, "raw_reference_text": None}
            elif auth and yr:
                db["author_year"][f"{auth}_{yr}"] = {"title": None, "year": yr, "raw_reference_text": None}

    if to_process_refs:
        results = {}
        slm_resolved_count = 0
        regex_resolved_count = 0

        for i, ref in enumerate(to_process_refs):
            res = title_year_extractor.extract_title_year_from_reference(
                ref["text"], 
                groq_api_key=None, 
                use_local_llm=False,
                target_author=ref.get("target_author"),
                target_year=ref.get("target_year")
            )
            if res and res.get("title"):
                regex_resolved_count += 1
                res["source"] = "regex"
            else:
                res = definitions.extract_title_year_from_reference(
                    ref["text"], groq_api_key,
                    target_author=ref.get("target_author"),
                    target_year=ref.get("target_year"),
                    use_local_llm=use_local_llm,
                    model=model
                )
                if res and res.get("title"):
                    slm_resolved_count += 1
                    res["source"] = "slm"

            # Always attach the raw bibliography text to the stored result so
            # callers can access the original, untouched reference string.
            stored = None
            if res:
                try:
                    stored = dict(res)
                except Exception:
                    stored = {"title": None, "year": None, "source": None}
            else:
                stored = {"title": None, "year": None, "source": None}

            stored["raw_reference_text"] = ref.get("text")
            results[ref["id"]] = stored

            if progress_callback:
                progress_callback(i + 1, len(to_process_refs))

        for ref in to_process_refs:
            ref_id = ref["id"]
            if ref_id in results:
                if ref_id.startswith("num_"):
                    idx = int(ref_id[4:])
                    db["numeric"][idx] = results[ref_id]
                elif ref_id.startswith("ay_"):
                    key = ref_id[3:]
                    db["author_year"][key] = results[ref_id]
                elif ref_id.startswith("alpha_"):
                    key = ref_id[6:]
                    db["author_year"][key] = results[ref_id]

        db["bib_stats"]["total"] = len(to_process_refs)
        db["bib_stats"]["resolved"] = len(results)
        db["bib_stats"]["regex_resolved"] = regex_resolved_count
        db["bib_stats"]["slm_resolved"] = slm_resolved_count

    return db


def find_references(doc: pymupdf.Document, progress_callback: Optional[callable] = None) -> List[dict]:
    """
        Find in-text citations in a two-column research paper.
        Supports:
            1) Numeric bracket style: [n]
            2) Author-year parenthetical: (Author, 2020)
            3) Author-year narrative: Author et al. (2020)
    """
    refs = []
    num_pages = len(doc)

    for page_idx, page in enumerate(doc):
        if progress_callback:
            progress_callback(page_idx, num_pages)
        blocks = page.get_text("dict")["blocks"]
        page_width = page.rect.width

        for block_idx, block in enumerate(blocks):
            if "lines" not in block:
                continue

            block_center = (block["bbox"][0] + block["bbox"][2]) / 2
            column = 1 if block_center < page_width / 2 else 2

            for line_idx, line in enumerate(block["lines"]):
                spans = line.get("spans", [])
                if not spans:
                    continue
                span_texts = [s.get("text", "") for s in spans]
                full_line_text = "".join(span_texts)

                cum = []
                pos = 0
                for s in spans:
                    t = s.get("text", "")
                    start = pos
                    end = pos + len(t)
                    cum.append((start, end, s))
                    pos = end

                for match in _ALPHA_KEY_CITATION_PATTERN.finditer(full_line_text):
                    mstart = match.start()
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]
                    refs.append({
                        "text": match.group(0),
                        "alpha_key": match.group(1),
                        "format_type": "ALPHA_KEY",
                        "page": page_idx,
                        "column": column,
                        "block": block_idx,
                        "line": line_idx,
                        "bbox": use_span.get("bbox"),
                    })

                for cluster_match in _NUMERIC_CITATION_CLUSTER_PATTERN.finditer(full_line_text):
                    mstart = cluster_match.start()
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]
                    for num_str in re.split(r'\s*,\s*', cluster_match.group(1)):
                        refs.append({
                            "text": f"[{num_str.strip()}]",
                            "number": int(num_str.strip()),
                            "format_type": "NUMERIC_BRACKET",
                            "page": page_idx,
                            "column": column,
                            "block": block_idx,
                            "line": line_idx,
                            "bbox": use_span.get("bbox"),
                        })

                for match in _NUMERIC_CITATION_PATTERN.finditer(full_line_text):
                    mstart = match.start()
                    # find the span that contains the start of the match (fallback to first span)
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]

                    refs.append({
                        "text": match.group(0),
                        "number": int(match.group(1)),
                        "format_type": "NUMERIC_BRACKET",
                        "page": page_idx,
                        "column": column,
                        "block": block_idx,
                        "line": line_idx,
                        "bbox": use_span.get("bbox"),
                    })

                for match in _AUTHOR_YEAR_PARENTHESES_GROUP_PATTERN.finditer(full_line_text):
                    mstart = match.start()
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]

                    pairs = _extract_author_year_pairs_from_parenthetical(match.group(1))
                    for author_key, year in pairs:
                        refs.append({
                            "text": match.group(0),
                            "author_key": author_key,
                            "year": year,
                            "format_type": "AUTHOR_YEAR_PARENTHESES",
                            "page": page_idx,
                            "column": column,
                            "block": block_idx,
                            "line": line_idx,
                            "bbox": use_span.get("bbox"),
                        })

                for match in _AUTHOR_YEAR_ET_AL_PATTERN.finditer(full_line_text):
                    mstart = match.start()
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]

                    author_key = _extract_author_key_from_segment(match.group(1))
                    year = _canonical_year(match.group(2))
                    if author_key and year:
                        refs.append({
                            "text": match.group(0),
                            "author_key": author_key,
                            "year": year,
                            "format_type": "AUTHOR_YEAR_ET_AL",
                            "page": page_idx,
                            "column": column,
                            "block": block_idx,
                            "line": line_idx,
                            "bbox": use_span.get("bbox"),
                        })

                for match in _AUTHOR_YEAR_BRACKET_GROUP_PATTERN.finditer(full_line_text):
                    mstart = match.start()
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]

                    pairs = _extract_author_year_pairs_from_parenthetical(match.group(1))
                    for author_key, year in pairs:
                        refs.append({
                            "text": match.group(0),
                            "author_key": author_key,
                            "year": year,
                            "format_type": "AUTHOR_YEAR_BRACKET",
                            "page": page_idx,
                            "column": column,
                            "block": block_idx,
                            "line": line_idx,
                            "bbox": use_span.get("bbox"),
                        })

                for match in _AUTHOR_YEAR_ET_AL_BRACKET_PATTERN.finditer(full_line_text):
                    mstart = match.start()
                    use_span = None
                    for (s_start, s_end, s_obj) in cum:
                        if s_start <= mstart < s_end:
                            use_span = s_obj
                            break
                    if use_span is None and cum:
                        use_span = cum[0][2]

                    author_key = _extract_author_key_from_segment(match.group(1))
                    year = _canonical_year(match.group(2))
                    if author_key and year:
                        refs.append({
                            "text": match.group(0),
                            "author_key": author_key,
                            "year": year,
                            "format_type": "AUTHOR_YEAR_ET_AL_BRACKET",
                            "page": page_idx,
                            "column": column,
                            "block": block_idx,
                            "line": line_idx,
                            "bbox": use_span.get("bbox"),
                        })

    sorted_refs = sorted(refs, key=lambda x: (x["page"], x["column"], x["block"], x["line"]))

    if not sorted_refs:
        return []

    references_page = _find_references_start_page(doc)

    if references_page is not None:
        sorted_refs = [ref for ref in sorted_refs if ref["page"] < references_page]

    return sorted_refs


def find_abbreviations(doc: pymupdf.Document, progress_callback: Optional[callable] = None) -> List[dict]:
    """
    Finds abbreviations and ensures at least 500 characters of context by 
    reaching across block/page boundaries.
    """
    abbs = []
    num_pages = len(doc)
    ref_start_page = _find_references_start_page(doc) 

    full_doc_text = ""
    block_offsets = {}
    
    for p_idx, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        for b_idx, block in enumerate(blocks):
            if "lines" not in block: continue
            
            b_text = "".join(span["text"] for line in block["lines"] for span in line["spans"])
            block_offsets[(p_idx, b_idx)] = len(full_doc_text)
            full_doc_text += b_text + " "
            
    def _get_expanded_context(global_idx: int, match_len: int, target_len: int = 500) -> str:
        """Expands context equally from left and right until target_len is met."""
        total_text_len = len(full_doc_text)
        
        # If the whole doc is shorter than target, just return the whole doc
        if total_text_len <= target_len:
            return full_doc_text.strip()

        # Calculate how much padding we need total
        padding_needed = target_len - match_len
        side_padding = padding_needed // 2
        
        start = global_idx - side_padding
        end = global_idx + match_len + side_padding
        
        # Adjust for start-of-doc overflow
        if start < 0:
            end += abs(start)
            start = 0
            
        # Adjust for end-of-doc overflow
        if end > total_text_len:
            start -= (end - total_text_len)
            end = total_text_len
            start = max(0, start)
            
        return full_doc_text[start:end].strip()

    pattern = r'\b[A-Z]{3,5}\b'

    for page_idx, page in enumerate(doc):
        if progress_callback:
            progress_callback(page_idx, num_pages)

        if ref_start_page is not None and page_idx >= ref_start_page:
            continue

        blocks = page.get_text("dict")["blocks"]
        page_width = page.rect.width
        page_height = page.rect.height

        for block_idx, block in enumerate(blocks):
            if "lines" not in block: continue

            # Skip headers/footers based on Y coordinates
            if block["bbox"][1] < 30 or block["bbox"][3] > page_height - 30:
                continue

            global_block_start = block_offsets.get((page_idx, block_idx), 0)
            
            # We track the offset within the block manually to sync with global map
            current_block_offset = 0
            for line_idx, line in enumerate(block["lines"]):
                for span in line["spans"]:
                    text = span["text"]
                    matches = list(re.finditer(pattern, text))

                    for match in matches:
                        abbr_text = match.group(0)
                        global_match_idx = global_block_start + current_block_offset + match.start()
                        
                        abbs.append({
                            "text": abbr_text,
                            "page": page_idx,
                            "column": 1 if (block["bbox"][0] + block["bbox"][2])/2 < page_width/2 else 2,
                            "block": block_idx,
                            "line": line_idx,
                            "bbox": span["bbox"],
                            "sentence_context": _get_expanded_context(global_match_idx, len(abbr_text))
                        })
                    current_block_offset += len(text)

    return abbs

def find_symbols(doc: pymupdf.Document, progress_callback: Optional[callable] = None) -> List[dict]:
    symbols = []
    num_pages = len(doc)
    
    full_doc_text = ""
    block_offsets = {}
    
    for p_idx, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        for b_idx, block in enumerate(blocks):
            if "lines" not in block: continue
            
            b_text = "".join(span["text"] for line in block["lines"] for span in line["spans"])
            block_offsets[(p_idx, b_idx)] = len(full_doc_text)
            full_doc_text += b_text + " " # Adding space to separate blocks
            
    # --- 2. UPDATED CONTEXT FUNCTION ---
    def _get_symbol_context(global_index: int, target_len: int = 700) -> str:
        """Extracts context from the full document text around a global index."""
        if global_index < 0:
            return full_doc_text[:target_len]

        total_len = len(full_doc_text)
        half_len = target_len // 2
        
        # Calculate initial bounds
        start = global_index - half_len
        end = global_index + half_len
        
        # Adjust if we hit the start of the document
        if start < 0:
            end = min(total_len, end + abs(start))
            start = 0
            
        # Adjust if we hit the end of the document
        if end > total_len:
            start = max(0, start - (end - total_len))
            end = total_len
            
        return full_doc_text[start:end].strip()

    # Patterns and Constants (unchanged)
    unicode_pattern = re.compile(r'[\u0370-\u03FF\u2200-\u22FF\u2A00-\u2AFF\u2070-\u209F]+')
    latex_symbol_pattern = re.compile(r'\\[a-zA-Z]+|[a-zA-Z](?:_[a-zA-Z0-9]+|\^[a-zA-Z0-9]+)')
    _LATEX_NON_SYMBOLS = {'\\text', '\\begin', '\\end', '\\frac', '\\left', '\\right', '\\mathbf'} # ... etc
    _COMMON_SYMBOLS = {'=', '+', '-', '*', '/', '(', ')'} # ... etc

    for page_idx, page in enumerate(doc):
        if progress_callback:
            progress_callback(page_idx, num_pages)
        
        blocks = page.get_text("dict")["blocks"]
        page_width = page.rect.width
        
        for block_idx, block in enumerate(blocks):
            if "lines" not in block: continue
            
            global_block_start = block_offsets.get((page_idx, block_idx), 0)
            block_text = "".join(span["text"] for line in block["lines"] for span in line["spans"])

            if 'is_equation' in locals() and latex_ocr_model:
                try:
                    # Build a rect from the block bbox and render a cropped pixmap
                    try:
                        rect = pymupdf.Rect(block["bbox"])
                    except Exception:
                        # Fallback: unpack coords to Rect
                        rect = pymupdf.Rect(block["bbox"][0], block["bbox"][1], block["bbox"][2], block["bbox"][3])

                    # Try using a small zoom for better OCR quality; fall back if Matrix missing
                    try:
                        matrix = pymupdf.Matrix(2, 2)
                        pix = page.get_pixmap(matrix=matrix, clip=rect)
                    except Exception:
                        pix = page.get_pixmap(clip=rect)

                    # Convert pixmap to a PNG bytes buffer and open as PIL Image
                    img_bytes = pix.tobytes("png")
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

                    latex_text = latex_ocr_model(img)
                    found_latex_symbols = latex_symbol_pattern.findall(latex_text)

                    for sys_match in set(found_latex_symbols):
                        # Basic filtering: skip common LaTeX commands/non-symbols
                        if sys_match in _LATEX_NON_SYMBOLS:
                            continue
                        if sys_match in _COMMON_SYMBOLS:
                            continue
                        if sys_match in _RESERVED_OPERATORS:
                            continue

                        idx_in_block = block_text.find(latex_text)
                        if idx_in_block != -1:
                            g_idx = global_block_start + idx_in_block
                        else:
                            g_idx = global_block_start # Fallback to block start
                            
                        symbols.append({
                            "text": sys_match,
                            "page": page_idx,
                            "column": 1 if (block["bbox"][0] + block["bbox"][2])/2 < page_width/2 else 2,
                            "block": block_idx,
                            "bbox": block["bbox"],
                            "context": _get_symbol_context(g_idx),
                            "source": "ocr"
                        })
                except Exception:
                    pass

            # --- UNICODE SYMBOL EXTRACTION ---
            current_local_offset = 0
            for line_idx, line in enumerate(block["lines"]):
                for span in line["spans"]:
                    text = span["text"]
                    for match in unicode_pattern.finditer(text):
                        sym_text = match.group(0).strip()
                        if sym_text in _RESERVED_OPERATORS:
                            continue
                        elif sym_text and sym_text not in _COMMON_SYMBOLS:
                            # Calculate global index: Block start + line/span offset + match start
                            global_sym_index = global_block_start + current_local_offset + match.start()
                            
                            symbols.append({
                                "text": sym_text,
                                "page": page_idx,
                                "column": 1 if (block["bbox"][0] + block["bbox"][2])/2 < page_width/2 else 2,
                                "block": block_idx,
                                "bbox": span["bbox"],
                                "context": _get_symbol_context(global_sym_index),
                                "source": "unicode"
                            })
                    current_local_offset += len(text)

    return symbols