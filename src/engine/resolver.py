import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["VERBOSITY"] = "ERROR"

import threading
import json
import logging
import traceback
import warnings
import re
from typing import Optional, List, Dict

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

for logger_name in ["langchain_huggingface", "transformers", "huggingface_hub", "sentence_transformers", "urllib3"]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

import transformers
transformers.utils.logging.set_verbosity_error()
try:
    import transformers.models.bert.modeling_bert
    logging.getLogger("transformers.models.bert.modeling_bert").setLevel(logging.ERROR)
except ImportError:
    pass

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, Runnable
from langchain_groq import ChatGroq
import ollama
from dotenv import load_dotenv
load_dotenv()

_OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
_ollama_client: Optional[object] = None

_OLLAMA_CALL_TIMEOUT_S: int = int(os.environ.get("OLLAMA_CALL_TIMEOUT_S", "130"))


def configure_ollama_host(host: str, timeout_s: int = 130) -> None:
    """
    Set the Ollama server URL for this process.
    Must be called before any OllamaLLM is instantiated in a worker process.
    Also updates the module-level env var so child code picks it up.

    Args:
        host:      Ollama base URL, e.g. "http://localhost:11434"
        timeout_s: Per-request HTTP timeout in seconds passed to the ollama
                   client (httpx).  Defaults to 130 s.  The eval pipeline
                   passes LLM_CALL_TIMEOUT_S + 10 so that the HTTP layer
                   cancels the request before the outer future timeout fires.
    """
    global _OLLAMA_HOST, _ollama_client, _OLLAMA_CALL_TIMEOUT_S
    _OLLAMA_HOST = host
    _OLLAMA_CALL_TIMEOUT_S = timeout_s
    os.environ["OLLAMA_HOST"] = host
    _ollama_client = None


def _get_ollama_client():
    """Return a (cached) ollama.Client for the current worker's host.

    FIX: The client is created with an explicit HTTP timeout so that a hung
    model (phi3.5, etc.) raises an exception rather than blocking the pool
    thread forever.
    """
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = ollama.Client(
            host=_OLLAMA_HOST,
            timeout=_OLLAMA_CALL_TIMEOUT_S,
        )
    return _ollama_client


class OllamaLLM(Runnable):
    def __init__(self, model: str = "gemma3:4b"):
        self.model = model

    def _chat(self, msg: str) -> str:
        client = _get_ollama_client()
        return client.chat(
            model=self.model,
            messages=[{"role": "user", "content": msg}],
            keep_alive="5m"
        ).message.content

    def invoke(self, input_data, config=None):
        if hasattr(input_data, "to_messages"):
            msg = input_data.to_messages()[0].content
        elif hasattr(input_data, "content"):
            msg = input_data.content
        else:
            msg = str(input_data)
        return self._chat(msg)

    def chat(self, prompt_text: str) -> str:
        return self._chat(prompt_text)


_cached_embeddings = None
_cached_vectorstores = {}


def _clean_reference_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^\s*(?:\[\d+\]|\d+[\.]|\d+[\)])\s*", "", text)
    return text


def _extract_title_year_from_reference_regex(reference_text: str) -> dict:
    cleaned = _clean_reference_text(reference_text)
    year_match = re.search(r"\b((?:19|20)\d{2})(?:[a-z])?\b", cleaned, flags=re.IGNORECASE)
    year = year_match.group(1) if year_match else None

    title = None
    if year_match:
        tail = cleaned[year_match.end():]
        tail = re.sub(r"^[\s\)\]\.\,:;\-]+", "", tail)
        parts = [p.strip(" \t\n\r\"'") for p in re.split(r"\.\s+", tail) if p.strip()]
        if parts:
            title = parts[0]

    if (not title or len(title) < 4) and cleaned:
        parts = [p.strip(" \t\n\r\"'") for p in re.split(r"\.\s+", cleaned) if p.strip()]
        if len(parts) >= 2 and year and year in parts[0]:
            title = parts[1]
        elif len(parts) >= 3:
            title = parts[1]

    if title:
        title = re.sub(r"\s+", " ", title).strip(" .;:,-")
        if len(title) < 4:
            title = None

    return {"title": title, "year": year}

_embeddings_lock = threading.Lock()

def get_embeddings():
    global _cached_embeddings
    if _cached_embeddings is None:
        with _embeddings_lock:
            if _cached_embeddings is None:
                _cached_embeddings = HuggingFaceEmbeddings(
                    model_name="all-MiniLM-L6-v2",
                    model_kwargs={'device': 'cpu'}
                )
    return _cached_embeddings

def get_llm(use_local_llm: bool, groq_api_key: Optional[str] = None, model: str = "gemma3:4b"):
    if use_local_llm:
        return OllamaLLM(model=model)
    if not groq_api_key:
        return None
    return ChatGroq(
        model="moonshotai/kimi-k2-instruct-0905",
        temperature=0,
        api_key=groq_api_key,
    )

_vectorstore_lock = threading.Lock()

def get_vectorstore(pdf_path, groq_api_key=None):
    """
    Load or create a FAISS vector store for the given PDF.
    Caches the vector store in memory for repeated lookups.
    """
    global _cached_vectorstores
    if pdf_path in _cached_vectorstores:
        return _cached_vectorstores[pdf_path]

    with _vectorstore_lock:
        if pdf_path in _cached_vectorstores:
            return _cached_vectorstores[pdf_path]
        
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        if not docs:
            return None

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        if not chunks:
            return None

        vectorstore_path = f"{pdf_path}.faiss"
        embeddings = get_embeddings()
        
        vectorstore = None
        try:
            if os.path.exists(vectorstore_path):
                vectorstore = FAISS.load_local(
                    vectorstore_path, 
                    embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                vectorstore = FAISS.from_documents(chunks, embeddings)
                vectorstore.save_local(vectorstore_path)
        except Exception:
            vectorstore = FAISS.from_documents(chunks, embeddings)
            vectorstore.save_local(vectorstore_path)

        if vectorstore:
            _cached_vectorstores[pdf_path] = vectorstore
        return vectorstore

def extract_title_year_from_reference(reference_text: str, groq_api_key: Optional[str] = None, target_author: Optional[str] = None, target_year: Optional[str] = None, use_local_llm: bool = False, model: str = "gemma3:4b") -> Optional[dict]:
    """
    Extract title and year from a reference citation text using LLM.
    """
    try:
        api_key = groq_api_key
        import sys
        from pathlib import Path
        _root = str(Path(__file__).parent.parent.parent)
        if _root not in sys.path: sys.path.append(_root)
        from src.utils import bib_utils
        
        fallback_res = bib_utils.extract_title_year_from_reference(reference_text) or {}
        fallback = {"title": fallback_res.get("title"), "year": fallback_res.get("year")}
        
        hint = ""
        if target_author and target_year:
            hint = f"Specifically for the reference authored by '{target_author}' in '{target_year}'."

        template = """You are a precise bibliographic data extractor. Extract the main paper title and publication year from the given reference text.
{hint}

Instructions:
1. Return ONLY a JSON object with "title" and "year" keys.
2. The "title" should be the full, exact title of the paper/article.
3. The "year" should be a 4-digit number (e.g., 2020).
4. If a field is not found, use "NOT_FOUND".
5. Do not include any citations, authors, or journal names in the title field.

Reference:
{reference_text}

Response Format:
{{ "title": "...", "year": "..." }}"""

        prompt = ChatPromptTemplate.from_template(template)

        llm = get_llm(use_local_llm, api_key, model=model)
        
        if not llm:
            return fallback if fallback.get("title") or fallback.get("year") else None

        response = (prompt | llm | StrOutputParser()).invoke({
            "reference_text": reference_text,
            "hint": hint if hint else ""
        })
        response = response.strip()

        if response.startswith("```json"): response = response[7:]
        elif response.startswith("```"): response = response[3:]
        if response.endswith("```"): response = response[:-3]

        import json
        try:
            res_json = json.loads(response.strip())
            title = res_json.get("title")
            year = str(res_json.get("year"))

            if title == "NOT_FOUND": title = None
            if year == "NOT_FOUND": year = None

            if not title: title = fallback.get("title")
            if not year: year = fallback.get("year")
            else:
                y_match = re.search(r"\b((?:19|20)\d{2})\b", year)
                year = y_match.group(1) if y_match else fallback.get("year")

            if title or year:
                return {"title": title, "year": year}
        except (json.JSONDecodeError, TypeError):
            pass

        return fallback if fallback.get("title") or fallback.get("year") else None

    except Exception as e:
        print(f"Error extracting title/year from reference: {e}")
        fallback = _extract_title_year_from_reference_regex(reference_text)
        return fallback if fallback.get("title") or fallback.get("year") else None



_SKIP_WORDS = frozenset({'a', 'an', 'the', 'of', 'for', 'in', 'on', 'at', 'to', 'by',
                         'and', 'or', 'nor', 'with', 'from', 'into', 'via', 'de', 'du'})


def _word_initials(words: list, skip_function_words: bool = True) -> str:
    """
    Get initials from a list of words, splitting on hyphens too.
    Skips common function words so 'Association for Computational Linguistics' → 'ACL'.
    """
    initials = []
    for w in words:
        if skip_function_words and w.lower() in _SKIP_WORDS:
            continue
        parts = re.split(r'[-]', w)
        for p in parts:
            if p and p[0].isalpha():
                initials.append(p[0].upper())
    return ''.join(initials)


def _match_initials_to_abbr(words: list, abbr: str) -> bool:
    """Check if the initial letters of words match the abbreviation (in order)."""
    return _word_initials(words).lower() == abbr.lower()


def _is_subsequence(shorter: str, longer: str) -> bool:
    """Check if every character of `shorter` appears in `longer` in order."""
    it = iter(longer)
    return all(c in it for c in shorter)


def _trim_to_abbr_words(candidate: str, abbr: str) -> Optional[str]:
    """
    Find the shortest contiguous suffix of candidate whose word-initials
    match the abbreviation. Falls back to subsequence matching for
    cases like 'Aggression Intensity' → AGI (AI is subsequence of AGI).
    """
    words = [w for w in re.split(r'\s+', candidate.strip()) if w]
    n = len(abbr)
    best_fuzzy = None

    for length in range(max(2, n - 2), min(n + 4, len(words) + 1)):
        for start in range(max(0, len(words) - length), len(words) - length + 1):
            subset = words[start:start + length]
            initials = _word_initials(subset)
            if initials == abbr.upper():
                return ' '.join(subset)
            if best_fuzzy is None and len(initials) >= len(abbr) - 1 and _is_subsequence(initials, abbr.upper()):
                best_fuzzy = ' '.join(subset)

    return best_fuzzy


_LIGATURE_MAP = str.maketrans({
    "\uFB00": "ff", "\uFB01": "fi", "\uFB02": "fl",
    "\uFB03": "ffi", "\uFB04": "ffl", "\uFB05": "st",
    "\u2013": "-", "\u2014": "-", "\u2019": "'",
    "\u201C": '"', "\u201D": '"',
})


def extract_abbr_definitions_from_pdf(pdf_path: str) -> Dict[str, str]:
    """
    Scan PDF text for explicit 'Full Form (ABBR)' patterns.
    Returns dict mapping abbreviation → cleaned full form.
    Highest-accuracy path — no LLM required.

    Handles:
    - Unicode ligatures (fi, fl, ffi, ffl → ASCII) common in typeset PDFs
    - Hyphenated line-breaks ("classi-\\nfication" → "classification")
    - Compound-word abbreviations (Socio-Temporal → S+T counts as 2 initials)
    - Function-word skipping (of, in, for, the, a, an, with)
    - Fuzzy initial matching (allows ±1 character for compound expansions)
    """
    import pymupdf
    definitions_map = {}
    try:
        doc = pymupdf.open(pdf_path)
        full_text = " ".join(page.get_text() for page in doc)
        doc.close()

        full_text = full_text.translate(_LIGATURE_MAP)

        full_text = re.sub(r'(\w+)-\s*\n\s*(\w)', lambda m: m.group(1) + m.group(2), full_text)
        collapsed = re.sub(r'\s+', ' ', full_text)

        pattern = re.compile(
            r'((?:[A-Za-z\-]+\s+){1,10})\(([A-Z]{2,8})\)'
        )
        for m in pattern.finditer(collapsed):
            candidate, abbr = m.group(1).strip(), m.group(2)
            if abbr in definitions_map:
                continue
            matched = _trim_to_abbr_words(candidate, abbr)
            if matched:
                parts = matched.split()
                normalized = [
                    w.lower() if w.lower() in _SKIP_WORDS and i > 0 else w.capitalize()
                    for i, w in enumerate(parts)
                ]
                definitions_map[abbr] = ' '.join(normalized)

    except Exception:
        pass
    return definitions_map



_FINITE_VERB_PATTERN = re.compile(
    r'\b(?:is|are|was|were|has|have|had|does|do|did|can|could|will|would|'
    r'shall|should|may|might|must|need|gives?|takes?|makes?|computes?|'
    r'shows?|defines?|represents?|denotes?|indicates?|means?|equals?|'
    r'becomes?|remains?|uses?|applies?|measures?|controls?|produces?)\b',
    re.IGNORECASE,
)

_COMMON_NP_WORDS = frozenset({
    'a', 'an', 'the', 'of', 'for', 'in', 'on', 'at', 'to', 'by',
    'and', 'or', 'with', 'from', 'between', 'over', 'per', 'each',
})

_RESERVED_OPERATORS = frozenset({
    '√', '∑', '∏', '∇', '∂', '∈', '∉', '⊆', '⊂', '⊤', '⊥', '⋆', '·', '±', '∗', '†', 
    '≈', '∼', '∝', '∞', '∫', '∬', '∭', '∮', '⊕', '⊗', '⊙', '∆', '≡', '→', '⇒', 'ϵ', '−'
})

_ADMIN_METADATA = frozenset({
    'table', 'figure', 'fig', 'section', 'appendix', 'page', 'copyright', 
    'rights', 'reserved', 'et', 'al', 'author', 'manuscript', 'preprint'
})

_STRIP_WORDS = frozenset({
    'in', 'to', 'by', 'that', 'as', 'of', 'and', 'with', 'a', 'an', 'the', 'when', 
    'from', 'using', 'through', 'via', 'where', 'which', 'for', 'at', 'on'
})

def _clean_surrounding_words(text: str) -> str:
    """Recursively removes forbidden words from both ends of a definition."""
    words = text.split()
    while words and words[0].lower().strip('.,;:()[]') in _STRIP_WORDS:
        words.pop(0)
    while words and words[-1].lower().strip('.,;:()[]') in _STRIP_WORDS:
        words.pop(-1)
    return " ".join(words)

def _is_valid_noun_phrase(text: str) -> bool:
    """Stricter validation to ensure accuracy."""
    words = text.strip().lower().split()
    if not words or len(words) < 1 or len(words) > 5:
        return False
    if any(w.strip('.,;:') in _ADMIN_METADATA for w in words):
        return False
    if _FINITE_VERB_PATTERN.search(text):
        return False
    return True


def _trim_noun_phrase(text: str) -> Optional[str]:
    """Normalize and trim a candidate noun-phrase.

    Returns a short, cleaned noun phrase (1-5 words) or `None` if the
    candidate doesn't pass simple validity checks.
    """
    if not text:
        return None

    s = re.sub(r"\s+", " ", text).strip()
    s = s.strip(' \t\n\r"\'()[]{}<>.,;:')

    s = re.sub(
        r'^(?:called|known as|also called|referred to as|hereafter referred to as|'
        r'commonly called|denoted as|denotes|is called)\b[\s:\-–—]*',
        '',
        s,
        flags=re.IGNORECASE,
    )

    s = re.split(r'\s+(?:which|that|where|when|who|whom|whose|in|for|of|by|with|using|as)\s+', s, flags=re.IGNORECASE)[0]

    s = re.split(r'[,;:/\u2013\u2014]', s)[0].strip()

    s = _clean_surrounding_words(s)
    s = s.strip(' \t\n\r"\'.,;:')
    if not s:
        return None

    words = [w for w in re.split(r'\s+', s) if w]
    if not words:
        return None
    s = ' '.join(words[:5])

    if not _is_valid_noun_phrase(s):
        return None

    return s

def _build_symbol_patterns(escaped_sym: str) -> list:
    """
    Prioritized patterns: start with high‑precision, then broader ones.
    """
    return [
        (
            "parenthetical",
            re.compile(rf'([A-Za-z][A-Za-z0-9\-\s]{{2,50}})\s*\(\s*{escaped_sym}\s*\)', re.UNICODE),
            1,
        ),
        (
            "appositive_strong",
            re.compile(rf'[Tt]he\s+([a-z]+(?:\s+[a-z]+){{0,3}})\s+{escaped_sym}', re.IGNORECASE),
            1,
        ),
        (
            "declarative_explicit",
            re.compile(rf'[Ll]et\s+{escaped_sym}\s+(?:be|denote|represent)\s+(?:the|a)?\s*([a-z]+(?:\s+[a-z]+){{0,4}})', re.IGNORECASE),
            1,
        ),
        (
            "structural_where",
            re.compile(rf'where\s+{escaped_sym}\s+(?:is|denotes|represents|is\s+the)\s+([a-z]+(?:\s+[a-z]+){{0,4}})', re.IGNORECASE),
            1,
        ),
        (
            "denotative",
            re.compile(rf'{escaped_sym}\s+(?:denotes?|represents?|indicates?)\s+(?:the|a)?\s*([A-Za-z]+(?:\s+[a-z]+){{0,4}})', re.IGNORECASE),
            1,
        ),
        (
            "appositive_def",
            re.compile(rf'{escaped_sym}\s+(?:is\s+defined\s+as|stands\s+for)\s+(?:the|a)?\s*([A-Za-z]+(?:\s+[a-z]+){{0,4}})', re.IGNORECASE),
            1,
        ),
        (
            "equative",
            re.compile(rf'{escaped_sym}\s+is\s+(?:the|a)\s+([A-Za-z][a-z]+(?:\s+[a-z]+){{0,6}})', re.IGNORECASE),
            1,
        ),
        (
            "define_forward",
            re.compile(rf'[Dd]efine\s+{escaped_sym}\s+(?:as|to\s+be)\s+([A-Za-z]+(?:\s+[a-z]+){{0,6}})', re.IGNORECASE),
            1,
        ),
        (
            "denote_forward",
            re.compile(rf'[Ww]e\s+denote\s+([A-Za-z]+(?:\s+[a-z]+){{0,6}})\s+by\s+{escaped_sym}', re.IGNORECASE),
            1,
        ),
    ]


def _respectively_sieve(text: str, symbols: list) -> Dict[str, str]:
    """
    Deterministic Respectively-Sieve for sentences like:
    "s1, s2, ..., sN are the n1, n2, ..., nN, respectively."

    Detects sentences with exactly N symbol tokens and N noun phrases
    followed by "respectively", and maps s_i -> n_i in order.
    """
    results: Dict[str, str] = {}
    sentences = re.split(r'(?<=[.!?])\s+', text)
    symbol_set = set(symbols)

    for sentence in sentences:
        if 'respectively' not in sentence.lower():
            continue

        found_syms = []
        for sym in symbols:
            escaped = re.escape(sym)
            if re.search(rf'(?<!\w){escaped}(?!\w)', sentence):
                if sym not in found_syms:
                    found_syms.append(sym)

        if len(found_syms) < 2:
            continue

        np_match = re.search(
            r'(?:are|denote|represent|indicate)\s+(?:the\s+)?(.+?),?\s*respectively',
            sentence,
            re.IGNORECASE,
        )
        if not np_match:
            continue

        np_text = np_match.group(1)
        np_parts = re.split(r'\s*(?:,\s*(?:and\s+)?|(?:,\s+)?and\s+)', np_text)
        np_parts = [p.strip().rstrip('.,;:') for p in np_parts if p.strip()]

        if len(np_parts) == len(found_syms):
            for sym, np_def in zip(found_syms, np_parts):
                trimmed = _trim_noun_phrase(np_def)
                if trimmed:
                    results[sym] = trimmed

    return results


def extract_symbol_definitions_regex(
    full_text: str,
    symbols: list,
) -> Dict[str, dict]:
    """
    Stage 1: High-precision regex extraction of symbol definitions.

    For each symbol, searches its local paragraph context using 6 anchor-phrase
    pattern classes. Also runs the Respectively-Sieve for multi-symbol sentences.

    Returns dict mapping symbol_text -> {"meaning": str, "description": str, "source": "DIE"}
    Only includes symbols that were confidently matched.
    """
    results: Dict[str, dict] = {}
    if not full_text or not symbols:
        return results

    text = full_text.translate(_LIGATURE_MAP)
    text = re.sub(r'(\w+)-\s*\n\s*(\w)', lambda m: m.group(1) + m.group(2), text)
    collapsed = re.sub(r'\s+', ' ', text)

    resp_results = _respectively_sieve(collapsed, symbols)
    for sym, definition in resp_results.items():
        results[sym] = {
            "meaning": definition,
            "description": None,
            "source": "DIE",
        }

    for sym in symbols:
        if sym in results:
            continue

        escaped = re.escape(sym)
        patterns = _build_symbol_patterns(escaped)

        best_match = None
        for pattern_name, regex, group_idx in patterns:
            for m in regex.finditer(collapsed):
                candidate = m.group(group_idx).strip()
                trimmed = _trim_noun_phrase(candidate)
                if trimmed:
                    best_match = (pattern_name, trimmed)
                    break
            if best_match:
                break

        if best_match:
            pattern_name, definition = best_match
            results[sym] = {
                "meaning": definition,
                "description": None,
                "source": "DIE",
            }

    return results


def find_full_form(
    abbr: str, 
    pdf_path: str, 
    local_context: Optional[str] = None,
    groq_api_key: Optional[str] = None, 
    use_local_llm: bool = False,
    model: str = "gemma3:4b",
    _regex_cache: Optional[Dict[str, str]] = None
) -> dict:
    try:
        if _regex_cache is not None:
            regex_map = _regex_cache
        else:
            regex_map = extract_abbr_definitions_from_pdf(pdf_path)

        if abbr in regex_map:
            return {
                "ans": regex_map[abbr],
                "using_llm": False,
                "context": "",
                "source": "DIE"
            }

        vectorstore = get_vectorstore(pdf_path, groq_api_key)
        if not vectorstore:
            return {"ans": "Error: Could not initialize vector store.", "using_llm": False, "source": "RAG"}

        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
        retrieval_query = local_context if local_context else f"What is the full form or definition of {abbr}?"
        docs = retriever.invoke(retrieval_query)
        context = "\n\n".join(d.page_content for d in docs)

        llm = get_llm(use_local_llm, groq_api_key, model=model)
        if not llm:
            return {"ans": "Error: LLM not available.", "using_llm": False, "source": "RAG"}

        template = """
        You are an information extraction system.

        Task: Find the FULL FORM of a given abbreviation.

        Return ONLY a valid JSON object. No extra text.

        Output format:
        {{
            "full_form": "<only the full form or empty string>"
        }}

        STRICT RULES:
        - Output EXACTLY one JSON object. Nothing before or after.
        - "full_form" must be a SHORT phrase, not a sentence.
        - Do NOT include explanations, examples, or extra words.
        - Do NOT repeat the abbreviation.
        - If multiple candidates exist, choose the most relevant one
        - "full_form" must contain ONLY the expansion words, never a sentence fragment or verb phrase leading into the term.

        GOOD OUTPUT EXAMPLE:
        {{
            "full_form": "Scanning Electron Microscope"
        }}

        Context:
        {context}

        Abbreviation: {abbreviation}
        """

        prompt = ChatPromptTemplate.from_template(template)
        response = (prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "abbreviation": abbr
        })

        try:
            clean = response.strip()
            if clean.startswith("```json"):
                clean = clean[7:]
            elif clean.startswith("```"):
                clean = clean[3:]
            if clean.endswith("```"):
                clean = clean[:-3]
            parsed = json.loads(clean.strip())
            ans = parsed.get("full_form", "NOT_FOUND")
        except Exception:
            ans = response.strip()

        if ans and ans != "NOT_FOUND":
            words = [w for w in re.split(r'\s+', ans.strip()) if w]
            if not _match_initials_to_abbr(words, abbr):
                return {"ans": "NOT_FOUND", "using_llm": True, "context": context,
                        "source": "RAG", "ilv_rejected": True}

        return {
            "ans": ans,
            "using_llm": True,
            "context": context,
            "source": "RAG"
        }

    except Exception as e:
        traceback.print_exc()
        return {"ans": f"An error occurred: {e}", "using_llm": False, "context": "", "source": "RAG"}


def find_symbol_meaning(symbol: str, context: str, pdf_path: str = "", groq_api_key: Optional[str] = None, use_local_llm: bool = False, _regex_cache: Optional[Dict[str, dict]] = None, model: str = "gemma3:4b") -> dict:
    try:
        if _regex_cache is not None and symbol in _regex_cache:
            result = _regex_cache[symbol]
            if isinstance(result, dict):
                result = dict(result)
                result.pop("description", None)
                result["source"] = "DIE"
            return result

        if pdf_path:
            try:
                import pymupdf
                doc = pymupdf.open(pdf_path)
                full_text = " ".join(page.get_text() for page in doc)
                doc.close()
                regex_results = extract_symbol_definitions_regex(full_text, [symbol])
                if symbol in regex_results:
                    result = regex_results[symbol]
                    if isinstance(result, dict):
                        result = dict(result)
                        result.pop("description", None)
                        result["source"] = "DIE"
                    return result
            except Exception:
                pass
        
        combined_context = ""
        if context:
            combined_context += "Local context where the symbol appears:\n" + context

        if not combined_context.strip():
            return {"meaning": "NOT_FOUND", "source": "RAG"}

        template = """You are extracting mathematical symbol meanings from a research paper.

Return ONLY a valid JSON object. No extra text.

Output format:
{{
  "meaning": "<1-7 word meaning of the symbol>"
}}

STRICT RULES:
- Read ALL the provided context carefully to understand what the symbol represents.
- Do NOT just pick the word that appears immediately before or after the symbol. That adjacent word is often unrelated to the symbol's true meaning.
- Look for explicit definitions like "X denotes ...", "X represents ...", "X is the ...", "where X is ...".
- "meaning" must be a SHORT noun phrase (1-7 words), like "loss", "learning rate", "expected cumulative reward over time".
- If you cannot determine the meaning → set meaning to "NOT_FOUND"

Context:
{context}

Symbol: {symbol}
"""

        llm = get_llm(use_local_llm, groq_api_key, model=model)
        if not llm:
            return {"meaning": "NOT_FOUND", "source": "RAG"}

        prompt = ChatPromptTemplate.from_template(template)

        response = (prompt | llm | StrOutputParser()).invoke({
            "symbol": symbol,
            "context": combined_context
        }).strip()

        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        response = response.strip()

        try:
            res = json.loads(response)
            return {
                "meaning": res.get("meaning", "NOT_FOUND"),
                "source": "RAG"
            }
        except:
            return {"meaning": "NOT_FOUND", "source": "RAG"}

    except Exception:
        traceback.print_exc()
        return {"meaning": "NOT_FOUND", "source": "RAG"}


