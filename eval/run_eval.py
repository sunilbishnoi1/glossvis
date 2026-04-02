from __future__ import annotations

import os, re, sys, json, time, math, unicodedata, importlib.util, traceback, logging, threading
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logging.basicConfig(
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
log = logging.getLogger("eval")


PAPERS_DIR     = Path(__file__).parent / "papers"
BENCHMARK_PATH = Path(__file__).parent / "ground_truth" / "benchmark_v1.json"
OUTPUT_PATH    = Path(__file__).parent / "eval_results.json"
RESOLVER_PATH  = Path(__file__).parent.parent / "src" / "engine" / "resolver.py"

def _resolve_ollama_host() -> str:
    return os.environ.get("EVAL_OLLAMA_HOST", "http://localhost:11434").strip()

OLLAMA_HOST = _resolve_ollama_host()

CPU_THREADS_PER_WORKER = max(4, min(16, (os.cpu_count() or 8) // 2))
LLM_CONCURRENCY = 1
os.environ.setdefault("OLLAMA_NUM_PARALLEL", "1")
LLM_CALL_TIMEOUT_S = 120
PRIMARY_MODEL = "gemma3:4b"

LLM_MODELS = [
    "gemma3:4b",
    "qwen2.5:1.5b",
    "qwen2.5:3b",
    "qwen2.5:7b",
    "qwen2.5:14b",
    "llama3.2:3b",
    "llama3.1:8b",
    "mistral:7b",
    "phi3.5:3.8b",
]

ABLATION_MODELS = [m for m in LLM_MODELS if m != PRIMARY_MODEL]

PAPER_FILES: Dict[str, str] = {
    "unet":                         "unet",
    "ddpm":                         "ddpm",
    "faster_rcnn":                  "faster_rcnn",
    "vit":                          "vit",
    "attention_transformer":        "transformer",
    "swin":                         "swin",
    "gcn":                          "gcn",
    "ppo":                          "ppo",
    "bert":                         "bert",
    "efficientnet":                 "efficientnet",
    "resnet":                       "resnet",
    "TSGAN_Aggression_Forecasting": "TSGAN",
}

CONF_HIGH   = 0.95
CONF_MEDIUM = 0.65
CONF_LOW    = 0.0


_W_ID:       int = 0
_W_RESOLVER: Any = None
_W_CPU_POOL: Optional[ThreadPoolExecutor] = None
_W_LLM_POOL: Optional[ThreadPoolExecutor] = None


def _worker_initializer(worker_id: int, ollama_host: str, resolver_path: str) -> None:
    global _W_ID, _W_RESOLVER, _W_CPU_POOL, _W_LLM_POOL

    _W_ID = worker_id
    os.environ["OLLAMA_HOST"]            = ollama_host
    os.environ["OLLAMA_NUM_PARALLEL"]    = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TF_CPP_MIN_LOG_LEVEL"]   = "3"

    spec = importlib.util.spec_from_file_location("glossvis_resolver", resolver_path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules["glossvis_resolver"] = mod
    spec.loader.exec_module(mod)
    mod.configure_ollama_host(ollama_host, timeout_s=LLM_CALL_TIMEOUT_S + 10)
    _W_RESOLVER = mod

    _W_CPU_POOL = ThreadPoolExecutor(
        max_workers=CPU_THREADS_PER_WORKER,
        thread_name_prefix=f"w{worker_id}cpu",
    )
    _W_LLM_POOL = ThreadPoolExecutor(
        max_workers=LLM_CONCURRENCY,
        thread_name_prefix=f"w{worker_id}llm",
    )

    print(f"[worker-{worker_id}] Ready"
          f"  host={ollama_host}"
          f"  cpu_threads={CPU_THREADS_PER_WORKER}"
          f"  llm_concurrency={LLM_CONCURRENCY}"
            f"  call_timeout={LLM_CALL_TIMEOUT_S}s"
            f"  http_timeout={LLM_CALL_TIMEOUT_S + 10}s", flush=True)



def _norm(text: str) -> str:
    if not text: return ""
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^[^\w]+|[^\w]+$", "", text)
    return text

def _tf1(pred: str, gold: str) -> float:
    p = set(_norm(pred).split()); g = set(_norm(gold).split())
    if not g and not p: return 1.0
    if not g or not p: return 0.0
    inter = len(p & g); denom = len(p) + len(g)
    return (2 * inter / denom) if denom else 0.0

def _em(pred: str, gold: str) -> bool:
    return _norm(pred) == _norm(gold)

def _conf_num(s: str) -> float:
    return {"HIGH": CONF_HIGH, "MEDIUM": CONF_MEDIUM, "LOW": CONF_LOW}.get(s, CONF_LOW)

def _det(predicted: List[str], gt: List[str]) -> Dict:
    ps = set(predicted); gs = set(gt)
    tp = len(ps & gs); fp = len(ps - gs); fn = len(gs - ps)
    p = tp/(tp+fp) if tp+fp else 0.0
    r = tp/(tp+fn) if tp+fn else 0.0
    f = 2*p*r/(p+r) if p+r else 0.0
    return {"precision":round(p,4),"recall":round(r,4),"f1":round(f,4),
            "tp":tp,"fp":fp,"fn":fn}

def _res(preds: Dict, gt: Dict) -> Dict:
    if not gt: return {"ema":0.0,"token_f1":0.0,"n":0}
    emas = [1.0 if _em(preds.get(t,""),g) else 0.0 for t,g in gt.items()]
    tf1s = [_tf1(preds.get(t,""),g) for t,g in gt.items()]
    return {"ema":round(sum(emas)/len(emas),4),
            "token_f1":round(sum(tf1s)/len(tf1s),4),"n":len(gt)}

def _calib(eval_items: List[Tuple], num_bins: int = 5) -> Dict:
    if not eval_items: return {"ece":None,"brier":None}
    brier = sum((c-(1.0 if ok else 0.0))**2 for _,c,ok in eval_items)/len(eval_items)
    bins: Dict[int,list] = defaultdict(list)
    bsz = 1.0/num_bins
    for _,c,ok in eval_items:
        bins[min(int(c/bsz), num_bins-1)].append((c,ok))
    ece = 0.0; N = len(eval_items)
    for b in bins.values():
        n = len(b)
        ac = sum(1 for _,ok in b if ok)/n
        cc = sum(c for c,_ in b)/n
        ece += (n/N)*abs(ac-cc)
    return {"ece":round(ece,4),"brier":round(brier,4)}

def _build_eval(gt_terms, pred_map, gt_map, conf_map, use_tf1=False) -> List[Tuple]:
    items = []
    for t in gt_terms:
        pred = pred_map.get(t,""); gold = gt_map.get(t,"")
        conf = _conf_num(conf_map.get(t,"LOW"))
        if use_tf1:
            correct = bool(pred) and _tf1(pred,gold) >= 0.5
        else:
            correct = bool(pred) and _em(pred, gold)
        items.append((t, conf, correct))
    return items

def _empty() -> Dict:
    return {"predicted":{},"ground_truth":{},"confidence":{},"source":{},
            "detection":{"precision":0.0,"recall":0.0,"f1":0.0,"tp":0,"fp":0,"fn":0},
            "resolution":{"ema":0.0,"token_f1":0.0,"n":0},
            "calibration":{"ece":None,"brier":None},
            "latency_ms":{"total":0.0,"per_term":0.0},
            "source_breakdown":{}}


def _full_text(pdf_path: str) -> str:
    try:
        import pymupdf
        doc  = pymupdf.open(pdf_path)
        text = " ".join(p.get_text() for p in doc); doc.close()
        return text
    except Exception: return ""

def _sym_ctx(full_text: str, sym: str, max_c: int = 700) -> str:
    try:
        m = re.search(re.escape(sym), full_text)
    except re.error:
        m = None
    if not m:
        return ""
    idx = m.start()
    half = max_c // 2
    start = idx - half
    end   = idx + half
    if start < 0:
        end   = min(len(full_text), end + abs(start))
        start = 0
    if end > len(full_text):
        start = max(0, start - (end - len(full_text)))
        end   = len(full_text)
    return full_text[start:end].strip()


def _abbr_ctx(full_text: str, abbr: str, max_c: int = 500) -> str:
    try:
        m = re.search(r'\b' + re.escape(abbr) + r'\b', full_text)
    except re.error:
        m = None
    if not m:
        return ""
    idx = m.start()
    half = max_c // 2
    start = idx - half
    end   = idx + half
    if start < 0:
        end   = min(len(full_text), end + abs(start))
        start = 0
    if end > len(full_text):
        start = max(0, start - (end - len(full_text)))
        end   = len(full_text)
    return full_text[start:end].strip()


def _count_in_text(term: str, text: str) -> int:
    try:
        return len(re.findall(r'\b' + re.escape(term) + r'\b', text))
    except re.error:
        return text.count(term)

def _raw_refs(pdf_path: str, gt_items: List[Dict]) -> Dict[str, str]:
    raw: Dict[str,str] = {}
    try:
        import pymupdf
        doc = pymupdf.open(pdf_path)
        ref_text = "".join(doc[i].get_text()+"\n"
                           for i in range(max(0,len(doc)-4),len(doc)))
        doc.close()
        for e in gt_items:
            marker = e.get("marker_in_body","")
            fmt    = e.get("format_type","")
            if "NUMERIC" in fmt:
                nm = re.search(r"\[(\d+)\]", marker)
                if nm:
                    pat = re.compile(r"\["+re.escape(nm.group(1))+r"\]\s*(.+?)(?=\[\d+\]|\Z)",
                                     re.DOTALL)
                    m2  = pat.search(ref_text)
                    if m2:
                        raw[marker] = re.sub(r"\s+"," ",m2.group(1)).strip()[:500]
            elif "AUTHOR" in fmt:
                t = e.get("title","")
                if t: raw[marker] = t
    except Exception: pass
    return raw

def _raw_refs_timed(args):
    pdf_path, gt_cit = args
    t0 = time.perf_counter()
    res = _raw_refs(pdf_path, gt_cit)
    dt = (time.perf_counter() - t0) * 1000
    return res, dt

def _find_cit_body_ctx(full_text: str, marker: str, max_c: int = 500) -> str:
    try:
        m = re.search(re.escape(marker), full_text)
    except re.error:
        m = None
    if not m:
        return ""
    idx = m.start()
    half = max_c // 2
    start = max(0, idx - half)
    end   = min(len(full_text), idx + half)
    return full_text[start:end].strip()

def _call_with_timeout(fn, args, timeout_s=LLM_CALL_TIMEOUT_S):
    result_box = [None]
    exc_box    = [None]

    def _target():
        try:
            result_box[0] = fn(args)
        except Exception as e:
            exc_box[0] = e

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise TimeoutError(f"{fn.__name__} timed out after {timeout_s}s")
    if exc_box[0] is not None:
        raise exc_box[0]
    return result_box[0]


def _strip_fenced_json(text: str) -> str:
    clean = text.strip()
    if clean.startswith("```json"):
        clean = clean[7:]
    elif clean.startswith("```"):
        clean = clean[3:]
    if clean.endswith("```"):
        clean = clean[:-3]
    return clean.strip()


def _eval_find_full_form_rag_only(abbr: str, pdf_path: str, model: str,
                                  local_context: Optional[str] = None) -> dict:
    try:
        vectorstore = _W_RESOLVER.get_vectorstore(pdf_path)
        if not vectorstore:
            return {"ans": "NOT_FOUND", "source": "RAG", "using_llm": True}

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        query = local_context if local_context else f"What is the full form or definition of {abbr}?"
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)

        llm = _W_RESOLVER.get_llm(use_local_llm=True, groq_api_key=None, model=model)
        if not llm:
            return {"ans": "NOT_FOUND", "source": "RAG", "using_llm": False}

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
- If multiple candidates exist, choose the most relevant one.
- "full_form" must contain ONLY the expansion words.

Context:
{context}

Abbreviation: {abbreviation}
"""
        prompt = ChatPromptTemplate.from_template(template)
        response = (prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "abbreviation": abbr,
        })
        parsed_text = _strip_fenced_json(response)
        try:
            parsed = json.loads(parsed_text)
            ans = parsed.get("full_form", "NOT_FOUND")
        except Exception:
            ans = response.strip()

        return {
            "ans": ans if ans else "NOT_FOUND",
            "source": "RAG",
            "using_llm": True,
            "context": context,
        }
    except Exception:
        traceback.print_exc()
        return {"ans": "NOT_FOUND", "source": "RAG", "using_llm": True}


def _eval_expand_abbr_zeroshot(abbr: str, model: str) -> dict:
    try:
        llm = _W_RESOLVER.get_llm(use_local_llm=True, groq_api_key=None, model=model)
        if not llm:
            return {"ans": "NOT_FOUND", "source": "ZEROSHOT", "using_llm": False}

        template = """You are a knowledgeable assistant.

Return ONLY a valid JSON object. No extra text.

Output format:
{{
    "full_form": "<only the most common full form of this abbreviation>"
}}

STRICT RULES:
- Return ONLY the JSON object.
- "full_form" must be a short noun phrase (3-7 words), never a sentence.
- Do NOT include explanations or caveats.
- If genuinely unknown, set full_form to "NOT_FOUND".

Abbreviation: {abbreviation}
"""
        prompt = ChatPromptTemplate.from_template(template)
        response = (prompt | llm | StrOutputParser()).invoke({"abbreviation": abbr})
        parsed_text = _strip_fenced_json(response)
        try:
            parsed = json.loads(parsed_text)
            ans = parsed.get("full_form", "NOT_FOUND")
        except Exception:
            ans = response.strip()

        return {"ans": ans if ans else "NOT_FOUND", "source": "ZEROSHOT", "using_llm": True}
    except Exception:
        traceback.print_exc()
        return {"ans": "NOT_FOUND", "source": "ZEROSHOT", "using_llm": True}


def _eval_find_symbol_meaning_rag_only(symbol: str, context: str, pdf_path: str,
                                       model: str) -> dict:
    try:
        combined_context = ""
        if context:
            combined_context += "Local context:\n" + context + "\n\n"

        vectorstore = _W_RESOLVER.get_vectorstore(pdf_path)
        if vectorstore:
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            docs = retriever.invoke(f"What does the symbol {symbol} mean or represent?")
            retrieved = "\n\n".join(d.page_content for d in docs)
            if retrieved.strip():
                combined_context += "Retrieved context:\n" + retrieved

        if not combined_context.strip():
            return {"meaning": "NOT_FOUND", "source": "RAG"}

        llm = _W_RESOLVER.get_llm(use_local_llm=True, groq_api_key=None, model=model)
        if not llm:
            return {"meaning": "NOT_FOUND", "source": "RAG"}

        template = """You are extracting mathematical symbol meanings from a research paper.

Return ONLY a valid JSON object. No extra text.

Output format:
{{
  "meaning": "<1-7 word meaning of the symbol>"
}}

STRICT RULES:
- Read ALL provided context carefully.
- Look for explicit definitions like "X denotes ...", "X represents ...", "where X is ...".
- "meaning" must be a SHORT noun phrase (1-7 words).
- If unknown → set meaning to "NOT_FOUND".

Context:
{context}

Symbol: {symbol}
"""
        prompt = ChatPromptTemplate.from_template(template)
        response = (prompt | llm | StrOutputParser()).invoke({
            "symbol": symbol,
            "context": combined_context,
        }).strip()

        parsed_text = _strip_fenced_json(response)
        try:
            res = json.loads(parsed_text)
            return {"meaning": res.get("meaning", "NOT_FOUND"), "source": "RAG"}
        except Exception:
            return {"meaning": "NOT_FOUND", "source": "RAG"}
    except Exception:
        traceback.print_exc()
        return {"meaning": "NOT_FOUND", "source": "RAG"}


def _eval_explain_symbol_zeroshot(symbol: str, model: str) -> dict:
    try:
        llm = _W_RESOLVER.get_llm(use_local_llm=True, groq_api_key=None, model=model)
        if not llm:
            return {"meaning": "NOT_FOUND", "source": "ZEROSHOT"}

        template = """You are a mathematics and science expert.

Return ONLY a valid JSON object. No extra text.

Output format:
{{
  "meaning": "<most common mathematical or scientific meaning (1-7 words)>"
}}

STRICT RULES:
- Return ONLY the JSON object.
- "meaning" must be a short noun phrase, not a sentence.
- Give the most common / conventional interpretation.
- If totally unknown, set meaning to "NOT_FOUND".

Symbol: {symbol}
"""
        prompt = ChatPromptTemplate.from_template(template)
        response = (prompt | llm | StrOutputParser()).invoke({"symbol": symbol}).strip()
        parsed_text = _strip_fenced_json(response)
        try:
            res = json.loads(parsed_text)
            meaning = res.get("meaning", "NOT_FOUND")
            return {"meaning": meaning if meaning else "NOT_FOUND", "source": "ZEROSHOT"}
        except Exception:
            return {"meaning": "NOT_FOUND", "source": "ZEROSHOT"}
    except Exception:
        traceback.print_exc()
        return {"meaning": "NOT_FOUND", "source": "ZEROSHOT"}


def _eval_resolve_citation_die_only(reference_text: str) -> dict:
    try:
        result = _W_RESOLVER.extract_title_year_from_reference(
            reference_text,
            groq_api_key=None,
            use_local_llm=False,
        )
        if not result:
            return {"title": None, "year": None, "source": "DIE"}
        return {
            "title": result.get("title"),
            "year": result.get("year"),
            "source": "DIE",
        }
    except Exception:
        return {"title": None, "year": None, "source": "DIE"}


def _eval_resolve_citation_llm_only(reference_text: str, model: str) -> dict:
    try:
        result = _W_RESOLVER.extract_title_year_from_reference(
            reference_text,
            groq_api_key=None,
            use_local_llm=True,
            model=model,
        )
        if not result:
            return {"title": None, "year": None, "source": "RAG"}
        return {
            "title": result.get("title"),
            "year": str(result.get("year")) if result.get("year") else None,
            "source": "RAG",
        }
    except Exception:
        traceback.print_exc()
        return {"title": None, "year": None, "source": "RAG"}


def _eval_resolve_citation_rag_vectorstore(marker: str, body_context: str,
                                           pdf_path: str, model: str) -> dict:
    try:
        vectorstore = _W_RESOLVER.get_vectorstore(pdf_path)
        if not vectorstore:
            return {"title": None, "year": None, "source": "RAG"}

        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        query = f"reference bibliography citation {marker}"
        if body_context:
            query += f"\n\nLocal context:\n{body_context}"
        docs = retriever.invoke(query)
        context = "\n\n".join(d.page_content for d in docs)
        if not context.strip():
            return {"title": None, "year": None, "source": "RAG"}

        llm = _W_RESOLVER.get_llm(use_local_llm=True, groq_api_key=None, model=model)
        if not llm:
            return {"title": None, "year": None, "source": "RAG"}

        template = """You are a bibliographic information extractor.

Given context retrieved from a research paper, find the full title of the paper
cited as "{marker}".

Return ONLY a valid JSON object. No extra text.

Output format:
{{
    "title": "<exact paper title, or NOT_FOUND>"
}}

STRICT RULES:
- Return ONLY the JSON object.
- "title" must be the actual paper title, not a sentence or explanation.
- If you cannot identify a clear title for this citation, use NOT_FOUND.

Context:
{context}

Citation marker: {marker}
"""
        prompt = ChatPromptTemplate.from_template(template)
        response = (prompt | llm | StrOutputParser()).invoke({
            "marker": marker,
            "context": context,
        }).strip()

        parsed_text = _strip_fenced_json(response)
        try:
            res = json.loads(parsed_text)
            title = res.get("title")
            if title == "NOT_FOUND":
                title = None
            return {"title": title, "year": None, "source": "RAG"}
        except Exception:
            return {"title": None, "year": None, "source": "RAG"}
    except Exception:
        traceback.print_exc()
        return {"title": None, "year": None, "source": "RAG"}


def _t_abbr_full(args):
    abbr, pdf_path, model, die_r = args
    t0  = time.perf_counter()
    res = _W_RESOLVER.find_full_form(abbr, pdf_path, use_local_llm=True, model=model, _regex_cache=die_r)
    dt  = (time.perf_counter()-t0)*1000
    ans = res.get("ans","NOT_FOUND")
    return abbr, (""if ans=="NOT_FOUND"else ans), res.get("source","RAG"), dt

def _t_abbr_rag(args):
    abbr, pdf_path, model, worker_id = args
    t0  = time.perf_counter()
    try:
        res = _eval_find_full_form_rag_only(abbr, pdf_path, model=model)
        dt  = (time.perf_counter()-t0)*1000
        ans = res.get("ans","NOT_FOUND")
        v = "" if ans == "NOT_FOUND" else ans
        print(f"    [w{worker_id}] abbr_rag  {abbr:<20} -> {v[:35]!r}  ({dt/1000:.1f}s)", flush=True)
        return abbr, v, dt
    except Exception as e:
        dt = (time.perf_counter()-t0)*1000
        print(f"    [w{worker_id}] abbr_rag  {abbr:<20} ERROR: {e}", flush=True)
        return abbr, "", dt

def _t_abbr_zs(args):
    abbr, model, worker_id = args
    t0  = time.perf_counter()
    try:
        res = _eval_expand_abbr_zeroshot(abbr, model=model)
        dt  = (time.perf_counter()-t0)*1000
        ans = res.get("ans","NOT_FOUND")
        v = "" if ans == "NOT_FOUND" else ans
        print(f"    [w{worker_id}] abbr_zs   {abbr:<20} -> {v[:35]!r}  ({dt/1000:.1f}s)", flush=True)
        return abbr, v, dt
    except Exception as e:
        dt = (time.perf_counter()-t0)*1000
        print(f"    [w{worker_id}] abbr_zs   {abbr:<20} ERROR: {e}", flush=True)
        return abbr, "", dt

def _t_sym_full(args):
    sym, ctx, pdf_path, die_r, model = args
    t0  = time.perf_counter()
    res = _W_RESOLVER.find_symbol_meaning(sym, ctx, pdf_path=pdf_path,
                                          use_local_llm=True, _regex_cache=die_r, model=model)
    dt  = (time.perf_counter()-t0)*1000
    m   = res.get("meaning","NOT_FOUND")
    return sym, (""if m=="NOT_FOUND"else m), res.get("source","RAG"), dt

def _t_sym_rag(args):
    sym, ctx, pdf_path, model, worker_id = args
    t0  = time.perf_counter()
    try:
        res = _eval_find_symbol_meaning_rag_only(sym, ctx, pdf_path=pdf_path, model=model)
        dt  = (time.perf_counter()-t0)*1000
        m   = res.get("meaning","NOT_FOUND")
        v   = "" if m == "NOT_FOUND" else m
        print(f"    [w{worker_id}] sym_rag   {sym:<6} -> {v[:35]!r}  ({dt/1000:.1f}s)", flush=True)
        return sym, v, dt
    except Exception as e:
        dt = (time.perf_counter()-t0)*1000
        print(f"    [w{worker_id}] sym_rag   {sym:<6} ERROR: {e}", flush=True)
        return sym, "", dt

def _t_sym_zs(args):
    sym, model, worker_id = args
    t0  = time.perf_counter()
    try:
        res = _eval_explain_symbol_zeroshot(sym, model=model)
        dt  = (time.perf_counter()-t0)*1000
        m   = res.get("meaning","NOT_FOUND")
        v   = "" if m == "NOT_FOUND" else m
        print(f"    [w{worker_id}] sym_zs    {sym:<6} -> {v[:35]!r}  ({dt/1000:.1f}s)", flush=True)
        return sym, v, dt
    except Exception as e:
        dt = (time.perf_counter()-t0)*1000
        print(f"    [w{worker_id}] sym_zs    {sym:<6} ERROR: {e}", flush=True)
        return sym, "", dt

def _t_cit_die(args):
    marker, ref = args
    if not ref: return marker, "", 0.0
    t0  = time.perf_counter()
    res = _eval_resolve_citation_die_only(ref)
    return marker, (res.get("title") or ""), (time.perf_counter()-t0)*1000

def _t_cit_rag(args):
    marker, ref, model = args
    if not ref: return marker, "", 0.0
    t0  = time.perf_counter()
    res = _eval_resolve_citation_llm_only(ref, model=model)
    return marker, (res.get("title") or ""), (time.perf_counter()-t0)*1000

def _t_cit_full(args):
    marker, ref, model = args
    if not ref: return marker, "", "NONE", 0.0
    t0  = time.perf_counter()
    die = _eval_resolve_citation_die_only(ref)
    t_d = (time.perf_counter()-t0)*1000
    title = die.get("title") or ""
    if title and len(title) > 5:
        return marker, title, "DIE", t_d
    t0  = time.perf_counter()
    rag = _eval_resolve_citation_llm_only(ref, model=model)
    return marker, (rag.get("title") or ""), "RAG", t_d+(time.perf_counter()-t0)*1000

def _t_cit_rag_vs(args):
    marker, body_ctx, pdf_path, model, worker_id = args
    t0 = time.perf_counter()
    try:
        res = _eval_resolve_citation_rag_vectorstore(marker, body_ctx, pdf_path, model)
        dt = (time.perf_counter() - t0) * 1000
        title = res.get("title") or ""
        return marker, title, dt
    except Exception as e:
        dt = (time.perf_counter() - t0) * 1000
        print(f"    [w{worker_id}] cit_rag_vs {marker} ERR: {e}")
        return marker, "", dt


def _run_abbr(cond: str, pdf_path: str, gt_items: List[Dict], model: str, 
             die_r: Optional[Dict] = None, full_text: str = "",
             extra_latency_ms: float = 0.0) -> Dict:
    gt_map   = {e["abbreviation"]: e["expansion"] for e in gt_items}
    gt_terms = list(gt_map.keys())
    if not gt_terms: return _empty()
    
    if cond in ["full_glossvis", "full_glossvis_ablation", "die_only"]:
        if full_text:
            counts = {t: _count_in_text(t, full_text) for t in gt_terms}
            gt_terms = [t for t in gt_terms if counts.get(t, 0) >= 2]
        else:
            pass

    if not gt_terms: return _empty()
    
    pred_map:Dict[str,str]={}; conf_map:Dict[str,str]={}
    src_map: Dict[str,str]={}; lat = 0.0

    if cond == "die_only":
        t0 = time.perf_counter()
        if die_r is None:
            try: die_r = _W_RESOLVER.extract_abbr_definitions_from_pdf(pdf_path)
            except Exception: die_r = {}
        lat = (time.perf_counter()-t0)*1000
        for t in gt_terms:
            v = die_r.get(t,"")
            pred_map[t]=v; conf_map[t]="HIGH"if v else"LOW"; src_map[t]="DIE"

    elif cond in ["full_glossvis", "full_glossvis_ablation"]:
        futs = {_W_LLM_POOL.submit(_t_abbr_full,(t,pdf_path,model,die_r)):t for t in gt_terms}
        for fut in as_completed(futs):
            try:
                abbr,ans,src,dt = fut.result()
                pred_map[abbr]=ans; conf_map[abbr]="HIGH"if src=="DIE"else("MEDIUM"if ans else"LOW")
                src_map[abbr]=src; lat+=dt
            except Exception:
                t2=futs[fut]; pred_map[t2]=""; conf_map[t2]="LOW"; src_map[t2]="ERR"

    elif cond == "rag_only":
        print(f"    [w{_W_ID}]     RAG-only ({len(gt_terms)} abbr, model={model})...", flush=True)
        futs = {_W_LLM_POOL.submit(_t_abbr_rag,(t,pdf_path,model,_W_ID)):t for t in gt_terms}
        for fut in as_completed(futs):
            try:
                abbr,ans,dt = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                pred_map[abbr]=ans
                conf_map[abbr]="HIGH" if ans else "LOW"
                src_map[abbr]="RAG"; lat+=dt
            except Exception as e:
                t2=futs[fut]; pred_map[t2]=""; conf_map[t2]="LOW"; src_map[t2]="ERR"
                print(f"    [w{_W_ID}]     abbr_rag {t2} OUTER-ERR: {e}", flush=True)

    elif cond == "zeroshot":
        print(f"    [w{_W_ID}]     ZeroShot ({len(gt_terms)} abbr, model={model})...", flush=True)
        futs = {_W_LLM_POOL.submit(_t_abbr_zs,(t,model,_W_ID)):t for t in gt_terms}
        for fut in as_completed(futs):
            try:
                abbr,ans,dt = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                pred_map[abbr]=ans
                conf_map[abbr]="HIGH" if ans else "LOW"
                src_map[abbr]="ZEROSHOT"; lat+=dt
            except Exception as e:
                t2=futs[fut]; pred_map[t2]=""; conf_map[t2]="LOW"; src_map[t2]="ERR"
                print(f"    [w{_W_ID}]     abbr_zs {t2} OUTER-ERR: {e}", flush=True)

    for t in gt_terms:
        pred_map.setdefault(t,""); conf_map.setdefault(t,"LOW"); src_map.setdefault(t,"UNK")

    lat += extra_latency_ms

    n  = max(len(gt_terms),1)
    ei = _build_eval(gt_terms, pred_map, gt_map, conf_map)
    return {"predicted":pred_map,"ground_truth":gt_map,
            "confidence":conf_map,"source":src_map,
            "detection":_det([t for t,v in pred_map.items() if v],gt_terms),
            "resolution":_res(pred_map,gt_map),"calibration":_calib(ei),
            "latency_ms":{"total":round(lat,2),"per_term":round(lat/n,2)},
            "source_breakdown":{"die":sum(1 for s in src_map.values()if s=="DIE"),
                                "rag":sum(1 for s in src_map.values()if s in("RAG","ZEROSHOT"))},
            "_eval_items":ei}


def _run_sym(cond: str, pdf_path: str, full_text: str,
             gt_items: List[Dict], model: str, 
             die_r: Optional[Dict] = None,
             extra_latency_ms: float = 0.0) -> Dict:
    gt_map   = {e["symbol"]: e["meaning"] for e in gt_items}
    gt_terms = list(gt_map.keys())
    if not gt_terms: return _empty()

    print(f"    [w{_W_ID}]     _run_sym cond={cond} n={len(gt_terms)} model={model}", flush=True)

    pred_map:Dict[str,str]={}; conf_map:Dict[str,str]={}
    src_map: Dict[str,str]={}; lat = 0.0

    if cond == "die_only":
        t0 = time.perf_counter()
        if die_r is None:
            try: die_r = _W_RESOLVER.extract_symbol_definitions_regex(full_text, gt_terms)
            except Exception as e:
                print(f"    [w{_W_ID}]     sym DIE error: {e}", flush=True); die_r={}
        lat = (time.perf_counter()-t0)*1000
        for t in gt_terms:
            r = die_r.get(t); m=(r.get("meaning","")if isinstance(r,dict)else"")if r else""
            v = ""if m=="NOT_FOUND"else m
            pred_map[t]=v; conf_map[t]="HIGH"if v else"LOW"; src_map[t]="DIE"

    elif cond in ["full_glossvis", "full_glossvis_ablation"]:
        t0 = time.perf_counter()
        if die_r is None:
            try: die_r = _W_RESOLVER.extract_symbol_definitions_regex(full_text, gt_terms)
            except Exception as e:
                print(f"    [w{_W_ID}]     sym DIE error: {e}", flush=True); die_r={}
        lat += (time.perf_counter()-t0)*1000
        for sym,r in die_r.items():
            m=(r.get("meaning","")if isinstance(r,dict)else"")if r else""
            if m and m!="NOT_FOUND" and sym not in pred_map:
                pred_map[sym]=m; conf_map[sym]="HIGH"; src_map[sym]="DIE"
        unres = [s for s in gt_terms if s not in pred_map]
        if unres:
            print(f"    [w{_W_ID}]     sym full_glossvis: DIE resolved {len(pred_map)}, "
                  f"LLM fallback {len(unres)}", flush=True)
            futs = {_W_LLM_POOL.submit(_t_sym_full,(s,_sym_ctx(full_text,s),pdf_path,die_r,model)):s
                    for s in unres}
            for fut in as_completed(futs):
                try:
                    sym,m,src,dt = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                    pred_map[sym]=m; conf_map[sym]="HIGH"if src=="DIE"else("MEDIUM"if m else"LOW")
                    src_map[sym]=src; lat+=dt
                except Exception as e:
                    s2=futs[fut]; pred_map[s2]=""; conf_map[s2]="LOW"; src_map[s2]="ERR"
                    print(f"    [w{_W_ID}]     sym full {s2} ERR: {e}", flush=True)

    elif cond == "rag_only":
        print(f"    [w{_W_ID}]     sym RAG-only ({len(gt_terms)} items, model={model})...", flush=True)
        futs = {_W_LLM_POOL.submit(_t_sym_rag,(s,_sym_ctx(full_text,s),pdf_path,model,_W_ID)):s
                for s in gt_terms}
        for fut in as_completed(futs):
            try:
                sym,m,dt = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                pred_map[sym]=m
                conf_map[sym]="HIGH" if m else "LOW"
                src_map[sym]="RAG"; lat+=dt
            except Exception as e:
                s2=futs[fut]; pred_map[s2]=""; conf_map[s2]="LOW"; src_map[s2]="ERR"
                print(f"    [w{_W_ID}]     sym_rag {s2} OUTER-ERR: {e}", flush=True)

    elif cond == "zeroshot":
        print(f"    [w{_W_ID}]     sym ZeroShot ({len(gt_terms)} items, model={model})...", flush=True)
        futs = {_W_LLM_POOL.submit(_t_sym_zs,(s,model,_W_ID)):s for s in gt_terms}
        for fut in as_completed(futs):
            try:
                sym,m,dt = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                pred_map[sym]=m
                conf_map[sym]="HIGH" if m else "LOW"
                src_map[sym]="ZEROSHOT"; lat+=dt
            except Exception as e:
                s2=futs[fut]; pred_map[s2]=""; conf_map[s2]="LOW"; src_map[s2]="ERR"
                print(f"    [w{_W_ID}]     sym_zs {s2} OUTER-ERR: {e}", flush=True)

    for t in gt_terms:
        pred_map.setdefault(t,""); conf_map.setdefault(t,"LOW"); src_map.setdefault(t,"UNK")

    lat += extra_latency_ms

    n  = max(len(gt_terms),1)
    ei = _build_eval(gt_terms, pred_map, gt_map, conf_map)
    return {"predicted":pred_map,"ground_truth":gt_map,
            "confidence":conf_map,"source":src_map,
            "detection":_det([t for t,v in pred_map.items()if v],gt_terms),
            "resolution":_res(pred_map,gt_map),"calibration":_calib(ei),
            "latency_ms":{"total":round(lat,2),"per_term":round(lat/n,2)},
            "source_breakdown":{"die":sum(1 for s in src_map.values()if s=="DIE"),
                                "rag":sum(1 for s in src_map.values()if s in("RAG","ZEROSHOT"))},
            "_eval_items":ei}


def _run_cit(cond: str, pdf_path: str, gt_items: List[Dict],
             raw_refs: Dict, model: str,
             full_text: str = "",
             extra_latency_ms: float = 0.0) -> Dict:
    gt_map   = {e["marker_in_body"]:(e.get("title")or"")
                for e in gt_items if e.get("title")}
    gt_terms = list(gt_map.keys())
    if not gt_terms: return _empty()

    pred_map:Dict[str,str]={}; conf_map:Dict[str,str]={}
    src_map: Dict[str,str]={}; lat = 0.0

    print(f"    [w{_W_ID}]     _run_cit cond={cond} n={len(gt_terms)} "
          f"model={model if cond!='die_only' else 'DIE'}", flush=True)

    if cond == "rag_only":
        futs: Dict[Any, str] = {}
        for marker in gt_terms:
            body_ctx = _find_cit_body_ctx(full_text, marker) if full_text else ""
            fut = _W_LLM_POOL.submit(_t_cit_rag_vs, (marker, body_ctx, pdf_path, model, _W_ID))
            futs[fut] = marker

        for fut in as_completed(futs):
            marker = futs[fut]
            try:
                _mk, title, dt = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                pred_map[marker] = title
                conf_map[marker] = "HIGH"
                src_map[marker]  = "RAG"
                lat += dt
            except Exception as e:
                pred_map[marker]=""; conf_map[marker]="HIGH"; src_map[marker]="ERR"
                print(f"    [w{_W_ID}]     cit_rag_vs {marker} ERR: {e}", flush=True)

    else:
        pool  = _W_CPU_POOL if cond=="die_only" else _W_LLM_POOL
        fn_map = {
            "die_only": _t_cit_die,
            "full_glossvis": _t_cit_full,
            "full_glossvis_ablation": _t_cit_full
        }
        fn = fn_map.get(cond, _t_cit_full)

        tasks = [(marker, raw_refs.get(marker,"")) if cond=="die_only"
                 else (marker, raw_refs.get(marker,""), model)
                 for marker in gt_terms]

        futs: Dict[Any, str] = {}
        for task in tasks:
            fut = pool.submit(fn, task)
            futs[fut] = task[0]

        for fut in as_completed(futs):
            marker = futs[fut]
            try:
                out = fut.result(timeout=LLM_CALL_TIMEOUT_S+5)
                if len(out)==3:
                    _mk, title, dt = out
                    src = "DIE" if cond=="die_only" else "RAG"
                else:
                    _mk, title, src, dt = out

                pred_map[marker] = title

                if src == "DIE":
                    conf_map[marker] = "HIGH" if title else "LOW"
                else:
                    conf_map[marker] = "MEDIUM" if title else "LOW"

                src_map[marker] = src
                lat += dt

            except Exception as e:
                pred_map[marker]=""; conf_map[marker]="LOW"; src_map[marker]="ERR"
                print(f"    [w{_W_ID}]     cit {marker} ERR: {e}", flush=True)

    for t in gt_terms:
        pred_map.setdefault(t,""); conf_map.setdefault(t,"LOW"); src_map.setdefault(t,"UNK")

    lat += extra_latency_ms

    n  = max(len(gt_terms),1)
    ei = _build_eval(gt_terms, pred_map, gt_map, conf_map, use_tf1=True)
    return {"predicted":pred_map,"ground_truth":gt_map,
            "confidence":conf_map,"source":src_map,
            "detection":_det([t for t,v in pred_map.items()if v],gt_terms),
            "resolution":_res(pred_map,gt_map),"calibration":_calib(ei),
            "latency_ms":{"total":round(lat,2),"per_term":round(lat/n,2)},
            "source_breakdown":{"die":sum(1 for s in src_map.values()if s=="DIE"),
                                "rag":sum(1 for s in src_map.values()if s=="RAG")},
            "_eval_items":ei}


def process_paper_task(args: Tuple) -> Tuple[str, Dict]:
    paper_id, pdf_path, gt_abbr, gt_sym, gt_cit, models, checkpoint_dir = args
    n_abbr, n_sym, n_cit = len(gt_abbr), len(gt_sym), len(gt_cit)
    print(f"  [w{_W_ID}] ▶ {paper_id}  A={n_abbr} S={n_sym} C={n_cit}", flush=True)
    t0_paper = time.perf_counter()

    _hb_stop = threading.Event()
    _hb_current = ["startup"]

    def _heartbeat():
        while not _hb_stop.is_set():
            elapsed = round(time.perf_counter() - t0_paper, 0)
            print(f"  [w{_W_ID}] ⏱  {paper_id}  {elapsed:.0f}s  step={_hb_current[0]}", flush=True)
            _hb_stop.wait(60)

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()

    try:
        _hb_current[0] = "pdf_extract"
        ft_fut = _W_CPU_POOL.submit(_full_text, pdf_path)
        refs_timed_fut = _W_CPU_POOL.submit(_raw_refs_timed, (pdf_path, gt_cit))

        _hb_current[0] = "vectorstore_warmup"
        t_vs0 = time.perf_counter()
        _W_RESOLVER.get_vectorstore(str(pdf_path))
        t_vs_elapsed = round((time.perf_counter() - t_vs0) * 1000, 2)

        full_txt = ft_fut.result()
        raw_refs, t_raw_refs_elapsed = refs_timed_fut.result()

        _hb_current[0] = "pre_DIE"
        t_abbr0 = time.perf_counter()
        try:
            abbr_die_r = _W_RESOLVER.extract_abbr_definitions_from_pdf(pdf_path)
        except Exception as e:
            print(f"  [w{_W_ID}]   {paper_id} abbr_die error: {e}", flush=True)
            abbr_die_r = {}
        t_abbr_die_elapsed = round((time.perf_counter() - t_abbr0) * 1000, 2)

        gt_sym_strings = [e["symbol"] for e in gt_sym]
        t_sym0 = time.perf_counter()
        try:
            sym_die_r = _W_RESOLVER.extract_symbol_definitions_regex(full_txt, gt_sym_strings)
        except Exception as e:
            print(f"  [w{_W_ID}]   {paper_id} sym_die error: {e}", flush=True)
            sym_die_r = {}
        t_sym_die_elapsed = round((time.perf_counter() - t_sym0) * 1000, 2)

        print(
            f"  [w{_W_ID}]   {paper_id} pre-DIE done  "
            f"abbr_found={len(abbr_die_r)} sym_found={len(sym_die_r)}  "
            f"abbr_die={t_abbr_die_elapsed:.0f}ms sym_die={t_sym_die_elapsed:.0f}ms  "
            f"raw_refs={t_raw_refs_elapsed:.0f}ms vs_build={t_vs_elapsed:.0f}ms",
            flush=True,
        )

        die_pre_ms = t_abbr_die_elapsed + t_sym_die_elapsed + t_raw_refs_elapsed
        fg_pre_ms = die_pre_ms + t_vs_elapsed
        rag_pre_ms = t_vs_elapsed

        def strip(d):
            if d is None:
                return None
            d.pop("_eval_items", None)
            return d

        conds: Dict = {}

        _hb_current[0] = "die_only"
        conds["die_only"] = {
            "abbreviations": strip(_run_abbr(
                "die_only", pdf_path, gt_abbr, "", die_r=abbr_die_r,
                full_text=full_txt, extra_latency_ms=die_pre_ms,
            )),
            "symbols": strip(_run_sym(
                "die_only", pdf_path, full_txt, gt_sym, "", die_r=sym_die_r,
                extra_latency_ms=die_pre_ms,
            )),
            "citations": strip(_run_cit(
                "die_only", pdf_path, gt_cit, raw_refs, "", full_text=full_txt,
                extra_latency_ms=die_pre_ms,
            )),
        }
        print(f"  [w{_W_ID}]   {paper_id} die_only ✓  ({round(time.perf_counter()-t0_paper,1)}s)", flush=True)

        _hb_current[0] = "full_glossvis"
        conds["full_glossvis"] = {
            "model": PRIMARY_MODEL,
            "abbreviations": strip(_run_abbr(
                "full_glossvis", pdf_path, gt_abbr, PRIMARY_MODEL, die_r=abbr_die_r,
                full_text=full_txt, extra_latency_ms=fg_pre_ms,
            )),
            "symbols": strip(_run_sym(
                "full_glossvis", pdf_path, full_txt, gt_sym, PRIMARY_MODEL, die_r=sym_die_r,
                extra_latency_ms=fg_pre_ms,
            )),
            "citations": strip(_run_cit(
                "full_glossvis", pdf_path, gt_cit, raw_refs, PRIMARY_MODEL,
                full_text=full_txt, extra_latency_ms=fg_pre_ms,
            )),
        }
        print(f"  [w{_W_ID}]   {paper_id} full_glossvis ✓  ({round(time.perf_counter()-t0_paper,1)}s)", flush=True)

        conds["full_glossvis_ablation"] = {}
        for abl_model in models:
            if abl_model == PRIMARY_MODEL:
                continue
            _hb_current[0] = f"fgv_ablation/{abl_model}"
            t_m = time.perf_counter()
            conds["full_glossvis_ablation"][abl_model] = {
                "model": abl_model,
                "abbreviations": strip(_run_abbr(
                    "full_glossvis_ablation", pdf_path, gt_abbr, abl_model,
                    die_r=abbr_die_r, full_text=full_txt, extra_latency_ms=fg_pre_ms,
                )),
                "symbols": strip(_run_sym(
                    "full_glossvis_ablation", pdf_path, full_txt, gt_sym, abl_model,
                    die_r=sym_die_r, extra_latency_ms=fg_pre_ms,
                )),
                "citations": strip(_run_cit(
                    "full_glossvis_ablation", pdf_path, gt_cit, raw_refs, abl_model,
                    full_text=full_txt, extra_latency_ms=fg_pre_ms,
                )),
            }
            print(
                f"  [w{_W_ID}]   {paper_id} full_glossvis_ablation/{abl_model} ✓  "
                f"({round(time.perf_counter()-t_m,1)}s / total {round(time.perf_counter()-t0_paper,1)}s)",
                flush=True,
            )

        conds["rag_only"] = {}
        for model in models:
            _hb_current[0] = f"rag_only/{model}"
            t_m = time.perf_counter()
            conds["rag_only"][model] = {
                "abbreviations": strip(_run_abbr(
                    "rag_only", pdf_path, gt_abbr, model,
                    full_text=full_txt, extra_latency_ms=rag_pre_ms,
                )),
                "symbols": strip(_run_sym(
                    "rag_only", pdf_path, full_txt, gt_sym, model,
                    extra_latency_ms=rag_pre_ms,
                )),
                "citations": strip(_run_cit(
                    "rag_only", pdf_path, gt_cit, raw_refs, model,
                    full_text=full_txt, extra_latency_ms=rag_pre_ms,
                )),
            }
            print(
                f"  [w{_W_ID}]   {paper_id} rag_only/{model} ✓  "
                f"({round(time.perf_counter()-t_m,1)}s / total {round(time.perf_counter()-t0_paper,1)}s)",
                flush=True,
            )

        conds["zeroshot"] = {}
        for model in models:
            _hb_current[0] = f"zeroshot/{model}"
            t_m = time.perf_counter()
            conds["zeroshot"][model] = {
                "abbreviations": strip(_run_abbr(
                    "zeroshot", pdf_path, gt_abbr, model, full_text=full_txt,
                )),
                "symbols": strip(_run_sym(
                    "zeroshot", pdf_path, full_txt, gt_sym, model,
                )),
            }
            print(
                f"  [w{_W_ID}]   {paper_id} zeroshot/{model} ✓  "
                f"({round(time.perf_counter()-t_m,1)}s / total {round(time.perf_counter()-t0_paper,1)}s)",
                flush=True,
            )

        elapsed = round(time.perf_counter() - t0_paper, 1)
        paper_out = {
            "gt_counts": {"abbreviations": n_abbr, "symbols": n_sym, "citations": n_cit},
            "conditions": conds,
            "total_elapsed_s": elapsed,
        }
        print(f"  [w{_W_ID}] ✓ {paper_id} DONE ({elapsed}s)", flush=True)

        if checkpoint_dir:
            try:
                cp = Path(checkpoint_dir) / f"{paper_id}.json"
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump({paper_id: paper_out}, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"  [w{_W_ID}] checkpoint save failed: {e}", flush=True)

        return paper_id, paper_out
    finally:
        _hb_stop.set()


def _agg(per_paper_list: List[Dict]) -> Dict:
    buckets: Dict[str,List[float]] = defaultdict(list)
    for r in per_paper_list:
        for path,val in _flatten_scalars(r):
            buckets[path].append(float(val))
    return {k:{"mean":round(sum(v)/len(v),4),"min":round(min(v),4),
               "max":round(max(v),4),"n":len(v)}
            for k,v in buckets.items() if v}

def _flatten_scalars(d: dict, prefix="") -> List[Tuple[str,Any]]:
    out=[]
    for k,v in d.items():
        key=f"{prefix}.{k}"if prefix else k
        if isinstance(v,dict): out.extend(_flatten_scalars(v,key))
        elif isinstance(v,(int,float)) and v is not None: out.append((key,v))
    return out

def _collect(results,cond,typ,model=None)->List[Dict]:
    out=[]
    for pid,pr in results["per_paper"].items():
        c = pr.get("conditions",{})
        r = c.get(cond,{}).get(model,{}).get(typ,{}) if model else c.get(cond,{}).get(typ,{})
        if r and r.get("resolution"): out.append(r)
    return out

def _extract_for_mcnemar(results,cond,typ,model=None)->Dict[str,Dict]:
    out={}
    for pid,pr in results["per_paper"].items():
        c = pr.get("conditions",{})
        r = c.get(cond,{}).get(model,{}).get(typ,{}) if model else c.get(cond,{}).get(typ,{})
        if r: out[pid]=r
    return out

def _pool_mcnemar(ra: Dict[str,Dict], rb: Dict[str,Dict]) -> Dict:
    ca=[]; cb=[]
    for pid in sorted(set(ra)&set(rb)):
        gt_a=ra[pid].get("ground_truth",{}); gt_b=rb[pid].get("ground_truth",{})
        pa  =ra[pid].get("predicted",{});    pb  =rb[pid].get("predicted",{})
        for t in sorted(set(gt_a)&set(gt_b)):
            gold=gt_a[t]
            ca.append(_em(pa.get(t,""),gold))
            cb.append(_em(pb.get(t,""),gold))
    if not ca: return {"error":"no common items","n_pairs":0}
    n01=sum(1 for a,b in zip(ca,cb) if not a and b)
    n10=sum(1 for a,b in zip(ca,cb) if a and not b)
    nd=n01+n10
    if nd==0:
        return {"chi2":0.0,"p_value":1.0,"n01":0,"n10":0,"n_pairs":len(ca),
                "significant":False,"note":"no discordant pairs"}
    chi2    = (abs(n01-n10)-1.0)**2/nd
    p_value = _chi2sf(chi2)
    return {"chi2":round(chi2,4),"p_value":round(p_value,6),"n01":n01,"n10":n10,
            "n_pairs":len(ca),"significant":p_value<0.05}

def _chi2sf(x,df=1):
    if x<=0: return 1.0
    return _gincc(df/2.0, x/2.0)

def _gincc(a,x):
    if x<0: return 1.0
    if x==0: return 1.0
    if x<a+1.0: return 1.0-_gps(a,x)
    return _gcf(a,x)

def _gps(a,x):
    if x==0: return 0.0
    ap=a; s=delta=1.0/a
    for _ in range(300):
        ap+=1.0; delta*=x/ap; s+=delta
        if abs(delta)<abs(s)*1e-12: break
    return s*math.exp(-x+a*math.log(x)-math.lgamma(a))

def _gcf(a,x):
    fpmin=1e-300; b=x+1.0-a; c=1.0/fpmin; d=1.0/b; h=d
    for i in range(1,301):
        an=-i*(i-a); b+=2.0; d=an*d+b
        if abs(d)<fpmin: d=fpmin
        c=b+an/c
        if abs(c)<fpmin: c=fpmin
        d=1.0/d; delta=d*c; h*=delta
        if abs(delta-1.0)<1e-12: break
    return math.exp(-x+a*math.log(x)-math.lgamma(a))*h


def _save(results, path):
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        with open(tmp,"w",encoding="utf-8") as f:
            json.dump(results,f,ensure_ascii=False,indent=2)
        tmp.replace(path)
    except Exception as e:
        print(f"[warn] save failed: {e}",flush=True)


def run_evaluation():
    mp.set_start_method("spawn", force=True)
    if not OLLAMA_HOST:
        raise RuntimeError("No Ollama host configured. Set EVAL_OLLAMA_HOST.")

    print("="*70)
    print("GlossVis Evaluation Pipeline")
    print(f"  Ollama host: {OLLAMA_HOST}")
    print("  Workers: 1")
    print(f"  CPU threads/worker: {CPU_THREADS_PER_WORKER}")
    print(f"  LLM concurrency: {LLM_CONCURRENCY}/worker")
    print(f"  Papers: {len(PAPER_FILES)}  |  Models: {len(LLM_MODELS)}")
    print(f"  Ablation models: {len(ABLATION_MODELS)}  ({', '.join(ABLATION_MODELS)})")
    print("="*70, flush=True)

    with open(BENCHMARK_PATH,encoding="utf-8") as f:
        bm = json.load(f)
    paper_meta = bm.get("papers",{})

    print("Pre-warming embedding models...", end="", flush=True)
    from langchain_huggingface import HuggingFaceEmbeddings
    _ = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", model_kwargs={'device': 'cpu'})
    print(" Done.")

    all_tasks = []
    checkpoint_dir = OUTPUT_PATH.parent/"checkpoints"
    checkpoint_dir.mkdir(parents=True,exist_ok=True)

    results = {
        "metadata": {
            "benchmark":str(BENCHMARK_PATH),"papers_dir":str(PAPERS_DIR),
            "primary_model":PRIMARY_MODEL,"models_evaluated":LLM_MODELS,
            "ablation_models":ABLATION_MODELS,
            "conditions":["full_glossvis","full_glossvis_ablation","rag_only","die_only","zeroshot"],
            "annotation_types":["abbreviations","symbols","citations"],
            "ollama_host":OLLAMA_HOST,
            "cpu_threads_per_worker":CPU_THREADS_PER_WORKER,
            "llm_concurrency":LLM_CONCURRENCY,
        },
        "per_paper":{}, "aggregate":{}, "mcnemar_tests":{},
    }

    for paper_id,stem in PAPER_FILES.items():
        pdf = PAPERS_DIR/f"{stem}.pdf"
        if not pdf.exists():
            print(f"[SKIP] {paper_id} — PDF not found: {pdf}",flush=True); continue
        
        cp_file = checkpoint_dir / f"{paper_id}.json"
        if cp_file.exists():
            try:
                with open(cp_file, "r", encoding="utf-8") as f:
                    paper_data = json.load(f)
                paper_conds = paper_data.get(paper_id, {}).get("conditions", {})
                if "full_glossvis_ablation" in paper_conds:
                    print(f"[RESUME] {paper_id} — checkpoint complete (has ablation). Skipping.", flush=True)
                    results["per_paper"].update(paper_data)
                    continue
                else:
                    print(f"[RESUME] {paper_id} — checkpoint missing ablation, will re-run.", flush=True)
            except Exception:
                print(f"[RESUME] {paper_id} — checkpoint unreadable, will re-run.", flush=True)

        all_tasks.append((
            paper_id, str(pdf),
            bm.get("abbreviations",{}).get(paper_id,[]),
            bm.get("symbols",{}).get(paper_id,[]),
            bm.get("citations",{}).get(paper_id,[]),
            LLM_MODELS, str(checkpoint_dir),
        ))

    if not all_tasks:
        print("[INFO] All papers already in checkpoints — skipping processing.",flush=True)
    else:
        t_wall = time.perf_counter()

        with ProcessPoolExecutor(
            max_workers=1,
            initializer=_worker_initializer,
            initargs=(0, OLLAMA_HOST, str(RESOLVER_PATH)),
        ) as pool:
            futs = {pool.submit(process_paper_task, task): task[0] for task in all_tasks}

            for fut in as_completed(futs):
                pid = futs[fut]
                try:
                    pid2, paper_res = fut.result()
                    results["per_paper"][pid2] = {
                        "domain":    paper_meta.get(pid2,{}).get("domain",""),
                        "page_count":paper_meta.get(pid2,{}).get("page_count"),
                        **paper_res,
                    }
                    print(f"[main] ✓  {pid2}",flush=True)
                    _save(results, OUTPUT_PATH)
                except Exception as exc:
                    print(f"[main] ✗  {pid}  {exc}",flush=True)
                    traceback.print_exc()

        elapsed = round(time.perf_counter()-t_wall,1)
        print(f"\n[main] All papers done in {elapsed}s",flush=True)
        results["metadata"]["total_elapsed_s"] = elapsed

    print("[main] Computing aggregates …",flush=True)
    agg = results["aggregate"]

    for cond in ["full_glossvis","die_only"]:
        agg[cond] = {t:_agg(_collect(results,cond,t))
                     for t in ["abbreviations","symbols","citations"]}

    agg["full_glossvis"]["_model"] = PRIMARY_MODEL

    for cond in ["rag_only","zeroshot"]:
        agg[cond]={}
        types = ["abbreviations","symbols","citations"] if cond=="rag_only" \
                else ["abbreviations","symbols"]
        for m in LLM_MODELS:
            agg[cond][m]={t:_agg(_collect(results,cond,t,m)) for t in types}

    agg["full_glossvis_ablation"] = {}
    for m in ABLATION_MODELS:
        agg["full_glossvis_ablation"][m] = {
            t: _agg(_collect(results, "full_glossvis_ablation", t, m))
            for t in ["abbreviations", "symbols", "citations"]
        }

    print("[main] McNemar tests …",flush=True)
    mn = results["mcnemar_tests"]

    fa=_extract_for_mcnemar(results,"full_glossvis","abbreviations")
    fs=_extract_for_mcnemar(results,"full_glossvis","symbols")
    fc=_extract_for_mcnemar(results,"full_glossvis","citations")
    da=_extract_for_mcnemar(results,"die_only","abbreviations")
    ds=_extract_for_mcnemar(results,"die_only","symbols")
    dc=_extract_for_mcnemar(results,"die_only","citations")

    mn["full_glossvis_vs_die_only"]={
        "abbreviations":_pool_mcnemar(fa,da),
        "symbols":      _pool_mcnemar(fs,ds),
        "citations":    _pool_mcnemar(fc,dc),
    }

    mn["full_glossvis_vs_zeroshot"]={}
    mn["die_only_vs_zeroshot"]={}
    mn["full_glossvis_vs_rag_only"]={}

    for m in LLM_MODELS:
        zsa=_extract_for_mcnemar(results,"zeroshot","abbreviations",m)
        zss=_extract_for_mcnemar(results,"zeroshot","symbols",m)
        mn["full_glossvis_vs_zeroshot"][m]={
            "abbreviations":_pool_mcnemar(fa,zsa),
            "symbols":      _pool_mcnemar(fs,zss),
        }
        mn["die_only_vs_zeroshot"][m]={
            "abbreviations":_pool_mcnemar(da,zsa),
            "symbols":      _pool_mcnemar(ds,zss),
        }
        ra=_extract_for_mcnemar(results,"rag_only","abbreviations",m)
        rs=_extract_for_mcnemar(results,"rag_only","symbols",m)
        rc=_extract_for_mcnemar(results,"rag_only","citations",m)
        mn["full_glossvis_vs_rag_only"][m]={
            "abbreviations":_pool_mcnemar(fa,ra),
            "symbols":      _pool_mcnemar(fs,rs),
            "citations":    _pool_mcnemar(fc,rc),
        }

    mn["full_glossvis_vs_ablation"] = {}
    for m in ABLATION_MODELS:
        abl_a = _extract_for_mcnemar(results,"full_glossvis_ablation","abbreviations",m)
        abl_s = _extract_for_mcnemar(results,"full_glossvis_ablation","symbols",m)
        abl_c = _extract_for_mcnemar(results,"full_glossvis_ablation","citations",m)
        mn["full_glossvis_vs_ablation"][m] = {
            "abbreviations": _pool_mcnemar(fa, abl_a),
            "symbols":       _pool_mcnemar(fs, abl_s),
            "citations":     _pool_mcnemar(fc, abl_c),
        }

    _save(results, OUTPUT_PATH)
    print(f"\n[done]  {OUTPUT_PATH}",flush=True)
    _print_summary(results)


def _print_summary(results):
    print("\n"+"═"*72)
    print("SUMMARY — macro-averaged across all papers")
    print("═"*72)
    agg = results.get("aggregate",{})

    def row(label, typ, d):
        ema = d.get("resolution.ema",{}).get("mean",0)
        tf1 = d.get("resolution.token_f1",{}).get("mean",0)
        df1 = d.get("detection.f1",{}).get("mean",0)
        rec = d.get("detection.recall",{}).get("mean",0)
        ece = d.get("calibration.ece",{})
        ece_s = f"{ece.get('mean',0):.3f}"if ece else" N/A"
        return (f"  {label:<42} {typ:<14}  EMA={ema:.3f}  TF1={tf1:.3f}"
                f"  DetF1={df1:.3f}  Recall={rec:.3f}  ECE={ece_s}")

    fgv_model = agg.get("full_glossvis",{}).get("_model", PRIMARY_MODEL)
    for t in ["abbreviations","symbols","citations"]:
        label = f"full_glossvis [{fgv_model}]"
        print(row(label,t,agg.get("full_glossvis",{}).get(t,{})))
    print()

    for t in ["abbreviations","symbols","citations"]:
        print(row("die_only",t,agg.get("die_only",{}).get(t,{})))
    print()

    for m in LLM_MODELS:
        for t in ["abbreviations","symbols"]:
            print(row(f"zeroshot/{m}",t,agg.get("zeroshot",{}).get(m,{}).get(t,{})))
    print()

    for m in LLM_MODELS:
        for t in ["abbreviations","symbols","citations"]:
            print(row(f"rag_only/{m}",t,agg.get("rag_only",{}).get(m,{}).get(t,{})))
    print()

    print("── full_glossvis_ablation (DIE + fallback LLM swap) ──")
    for m in ABLATION_MODELS:
        for t in ["abbreviations","symbols","citations"]:
            print(row(f"fgv_ablation/{m}",t,
                      agg.get("full_glossvis_ablation",{}).get(m,{}).get(t,{})))
    print()

    print("McNemar: full_glossvis vs die_only")
    mn=results.get("mcnemar_tests",{}).get("full_glossvis_vs_die_only",{})
    for t in ["abbreviations","symbols","citations"]:
        r=mn.get(t,{}); sig="✓ p<0.05"if r.get("significant")else"✗ n.s."
        print(f"  {t:<14}  χ²={r.get('chi2','?'):>8}  p={r.get('p_value','?'):>10}  {sig}")

    print("\nMcNemar: full_glossvis vs full_glossvis_ablation")
    mn_abl = results.get("mcnemar_tests",{}).get("full_glossvis_vs_ablation",{})
    for m in ABLATION_MODELS:
        for t in ["abbreviations","symbols","citations"]:
            r=mn_abl.get(m,{}).get(t,{})
            sig="✓ p<0.05"if r.get("significant")else"✗ n.s."
            print(f"  {m:<20} {t:<14}  χ²={r.get('chi2','?'):>8}  p={r.get('p_value','?'):>10}  {sig}")


if __name__ == "__main__":
    run_evaluation()