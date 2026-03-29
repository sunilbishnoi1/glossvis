"""
title_year_extractor.py
=======================
Multi-step, regex-first title and year extractor for academic reference entries.

Resolution pipeline (each stage returns early on title match):
  Stage 1a – Quoted-title extraction
  Stage 1b – Comma minimization heuristic
  Stage 1c – Venue-keyword positional heuristic
  Stage 1d – After-year positional heuristic
  Stage 1e – AAAI / ACL hanging-indent style
  Stage 1f – Numeric-only IEEE/short style
  Stage 1g – Year-at-end comma style
  Stage 1h – Dot segmentation
  Stage 2  – SLM / Groq fallback

Covers every format collected from the spec document:
  • [n] IEEE/CVPR numeric with page tail        e.g. [23], [10]
  • [n] short IEEE with quoted title            e.g. [4],[5],[6]
  • [Abc+YY] alpha-key bracketed               e.g. [Bel+15], [Bro+16]
  • Author, Year. Title. Venue. (AAAI)         e.g. Makridakis…1997
  • Author Year Title Venue (ACL hanging)       e.g. Akbik…2018
  • Author Year Title Venue (NeurIPS/short)     e.g. Abnar…2020
  • Author et al. Title. arXiv…Year            e.g. [10] Chen et al.
  • Author, Initial. Title. Venue, Year.        e.g. [1] Bengio…1994
  • N. Surname, I.; Surname, I. Title. (MDPI)  e.g. 30. Liu, C.; Yang, L.;
  • N. Surname, I., Surname, I.: Title. (LNCS) e.g. 1. Akrami, H., Aydore, S.:
"""

from __future__ import annotations

import re
from typing import Optional, Tuple


# Year: 4-digit 19xx or 20xx, optionally followed by a letter suffix (2019a)
_P_YEAR = re.compile(r'\b((?:19|20)\d{2})[a-z]?\b')

# Quoted title: "…" or “…” with 10–200 chars inside (IEEE/ACM typeset titles)
_P_QUOTED_TITLE = re.compile(r'["“]([^"“”]{10,200})["”]')

# Venue-indicator keywords that terminate the title in positional heuristic
_VENUE_KEYWORDS = re.compile(
    r'\b(?:'
    r'Proceedings|Proc\.|Journal\s+of|IEEE\s|ACM\s|In\s+Proc|'
    r'Conference\s+on|Workshop\s+on|Transactions\s+on|'
    r'Advances\s+in|arXiv|CoRR|preprint|'
    r'CVPR|ICCV|ECCV|NeurIPS|NIPS|ICML|ICLR|AAAI|IJCAI|'
    r'NAACL|ACL|EMNLP|CHI|SIGCHI|SIGGRAPH|KDD|WWW|WSDM|'
    r'International\s+Journal|Applied\s+'
    r')\b',
    re.IGNORECASE,
)

# Alpha-key bracket: [Bel+15] or [Bro+16] — first author tag + 2-digit year
_P_ALPHA_KEY = re.compile(r'^\[([A-Z][A-Za-z+\d]{1,8})\]\s*')

# Numeric bracket: [23] or [4]
_P_NUM_BRACKET = re.compile(r'^\[\d+\]\s*')

# Numeric dot/paren prefix: "30. " or "30) " (IEEE/MDPI/APA numbered lists)
_P_NUM_DOT = re.compile(r'^\d{1,3}[\.\)]\s*')

# Trailing page/reference pointers: "3, 7" or "1, 2" at the very end
_P_PAGE_TAIL = re.compile(r'[\s,]+\d+(?:\s*[,–\-]\s*\d+)*\s*$')

# "et al." in various spellings
_P_ET_AL = re.compile(r'\bet\s+al\.?', re.IGNORECASE)

# DOI / URL suffix
_P_DOI = re.compile(r'\bdoi\s*:\s*\S+|\bhttps?://\S+', re.IGNORECASE)

# Sentence-ending period used as title terminator (not inside abbreviations)
_P_SENT_PERIOD = re.compile(r'(?<![A-Z])\.(?!\s*[a-z]|\d)')

# arXiv id
_P_ARXIV = re.compile(r'arXiv\s+preprint\s+arXiv:\S+|CoRR,\s+abs/\S+', re.IGNORECASE)

# Leading bracket garbage: "] " leftover when citation key is stripped from definition
_P_LEADING_BRACKET_GARBAGE = re.compile(r'^\]\s*')

# CrossRef / DOI badge sometimes prepended
_P_CROSSREF_PREFIX = re.compile(r'^\[CrossRef\]\s*|\[PubMed\]\s*', re.IGNORECASE)

# Secondary-entry contamination: ". [Author, year]" or ". [Author et al., year]"
# embedded mid-text means two bibliography entries were concatenated in the block.
_P_SECONDARY_ENTRY = re.compile(
    r'\.\s+\[([A-Z][^\]]{2,70}(?:19|20)\d{2}[a-z]?)\]'
)



def _clean(text: str) -> str:
    """
    Collapse whitespace, strip, and fix PDF hyphenation line-break artifacts.
    PDF extractors often emit 'con- nected' (hyphen + space) for 'connected'.
    We heal these before any regex work.
    """
    # Fix: "con- nected" → "connected"  (hyphen followed by space then word-char)
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text)
    return re.sub(r'\s+', ' ', text).strip()


def _preprocess_entry(text: str, target_author: Optional[str] = None) -> str:
    """
    Strip leading garbage and author prefix that appears in bibliography 
    definitions extracted from PDFs.
    """
    # 1. Aggressive leading non-alpha cleanup as requested
    text = re.sub(r'^[^a-zA-Z\[]+', '', text.lstrip())
    
    # 2. Strip standard garbage
    text = _P_LEADING_BRACKET_GARBAGE.sub('', text)
    text = _P_CROSSREF_PREFIX.sub('', text)
    
    # 3. "Loop clean up": remove everything till the full stop after the author name
    # We use the target_author hint if available, otherwise heuristics.
    if target_author:
        # Look for target author (case-insensitive)
        m = re.search(re.escape(target_author), text, re.IGNORECASE)
        if m:
            # Find the first period after this author match that resets the state
            period_m = re.search(r'\.\s+', text[m.end():])
            if period_m:
                 # Slice from after the period
                 text = text[m.end() + period_m.end():]

    # Fallback/Heuristic cleanup using the existing author-end detector
    author_end = _find_author_end(text)
    if author_end and author_end < len(text) * 0.6: # Only if it's in the first 60%
        text = text[author_end:]

    # Final leading non-alpha cleanup on the remaining text
    text = re.sub(r'^[^a-zA-Z]+', '', text.strip())
    return text.strip()


def _truncate_at_secondary_entry(text: str) -> str:
    """
    When a PDF text block contains two consecutive bibliography entries
    (the extractor doesn't always split cleanly), the definition field
    arrives as:

      "Richard M. Karp. Title1. Journal, 1975. [Author2, 2012] Name2. Title2 (2015)"

    The ". [Author, year]" pattern is an unambiguous signal that a new entry
    begins.  Truncate there so every downstream stage only sees the first entry.

    Only fires when the pattern appears AFTER position 5 (skip the rare case of
    a leading citation key that _preprocess_entry didn't fully strip).
    """
    m = _P_SECONDARY_ENTRY.search(text, 5)
    if m:
        # Truncate at the '.' that precedes the '['; keep the year from first entry.
        return text[:m.start()].strip().rstrip(' ')
    return text


def _find_year(text: str) -> Optional[str]:
    """
    Return the *publication* year: prefer the last bare year not embedded in
    an arXiv/CoRR id (e.g. arXiv:1906.07155 → skip 1906).
    """
    cleaned = re.sub(r'arXiv:\S+|CoRR,\s+abs/\S+|abs/\S+', '', text, flags=re.IGNORECASE)
    cleaned = _P_DOI.sub('', cleaned)
    candidates = _P_YEAR.findall(cleaned)
    return candidates[-1] if candidates else None


def _strip_prefix(text: str) -> Tuple[str, str]:
    """
    Remove leading bracket/key prefix ([23], [Bel+15], 30., 30)) from the entry.
    Returns (prefix_removed_text, prefix_raw).
    """
    m = _P_ALPHA_KEY.match(text) or _P_NUM_BRACKET.match(text) or _P_NUM_DOT.match(text)
    if m:
        return text[m.end():], text[:m.end()]
    return text, ""


def _strip_page_tail(text: str) -> str:
    """Remove trailing page-pointer digits like '3, 7' or '1, 2, 9'."""
    return _P_PAGE_TAIL.sub('', text).strip().rstrip('.,;')


def _strip_doi(text: str) -> str:
    return _P_DOI.sub('', text).strip()


def _is_plausible_title(s: str) -> bool:
    s = s.strip()
    words = s.split()
    if len(s) < 10 or len(s) > 250:
        return False
    if len(words) < 2:
        return False
    # Must contain at least one alphabetic word of length > 2
    if not any(w.isalpha() and len(w) > 2 for w in words):
        return False
    return True


def _looks_like_author_names_only(s: str) -> bool:
    """
    Return True if the string looks like a continuation of an author block
    (i.e. contains no real title content).

    Heuristics:
      • No lowercase content words of length ≥ 4 — titles always have these
        ("deep", "learning", "network", "using", …)
      • All words are either:
          – A proper-noun capitalised word (Oliehoek, Christopher)
          – A short conjunction/preposition (and, of, a, the, …)
          – A punctuation-like token (, ; ( ))
      This is a loose test — it does NOT fire on real titles that happen to
      start with multiple capitalised nouns.
    """
    # Remove punctuation noise
    clean = re.sub(r'[(),;:\.]', ' ', s)
    words = [w for w in clean.split() if w]
    if not words:
        return True
    # Count lowercase content words (length >= 4)
    low_content = sum(
        1 for w in words
        if w[0].islower() and len(w) >= 4
        and w.lower() not in {'with', 'from', 'into', 'onto', 'upon', 'over',
                               'under', 'about', 'between', 'toward', 'towards',
                               'through', 'during', 'before', 'after', 'against'}
    )
    if low_content > 0:
        return False  # has real lowercase content → it's a title
    # All "content" words are capitalised — treat as names-only
    return True


def _cut_at_sentence_boundary(candidate: str) -> str:
    """
    Truncate a title candidate at the first sentence-boundary period that
    signals the start of venue / metadata text.

    A period is a sentence boundary (= cuts here) when:
      • The word immediately before it is NOT a single uppercase letter
        (i.e. NOT an initial like "J." or "M.").
      • The character after ". " is an uppercase letter.

    This handles unlisted journal/conference names (e.g. "Annals of …",
    "Networks, …", "Cognitive Science, …") that aren't in _VENUE_KEYWORDS,
    as well as the well-known ". In Proceedings" pattern.

    The check is deliberately conservative: it only cuts when the text before
    the boundary is already a plausible standalone title (≥ 10 chars, ≥ 2 words).
    """
    m = re.search(r'\.\s+[Ii]n\s+[A-Z]', candidate)
    if m:
        return candidate[:m.start()].strip().rstrip('.,;:')

    for m in re.finditer(r'\.\s+(?=[A-Z])', candidate):
        start = m.start()
        before = candidate[:start]
        # Identify the last non-space token before the period.
        # Use \S+ (not ASCII-only) to handle accented surnames like M¨uhlenbernd.
        last_tok_m = re.search(r'(\S+)\s*$', before)
        if last_tok_m:
            tok = last_tok_m.group(1).strip('.,;:()')
            # Skip: single uppercase letter = initial (e.g. "J.", "M.", "R.")
            if len(tok) == 1 and tok.isupper():
                continue
            # Skip: common abbreviations that are NOT sentence boundaries
            if tok.lower() in {'al', 'dr', 'mr', 'mrs', 'ms', 'prof',
                                'sr', 'jr', 'vol', 'no', 'fig', 'eq',
                                'sec', 'ref', 'dept', 'univ', 'est'}:
                continue
        cut = before.strip().rstrip('.,;: ')
        if _is_plausible_title(cut):
            return cut

    m = _VENUE_KEYWORDS.search(candidate)
    if m and m.start() > 10:
        before = candidate[:m.start()].rstrip()
        if before.endswith('.') or before.endswith(','):
            return before.rstrip('.,;: ').strip()

    return candidate



def _stage_1a_quoted_title(entry: str) -> Optional[Tuple[str, str]]:
    """
    Matches entries with titles explicitly enclosed in double quotes.
    Covers:
      [4] Author, "Selective search…", IJCV, 2013.
      [Bel+15] Author. "The arcade learning environment…". IJCAI. 2015.

    Returns (title, year) or None.
    """
    q = _P_QUOTED_TITLE.search(entry)
    year = _find_year(entry)
    if q and year:
        title = q.group(1).strip().rstrip('.,;:')
        if _is_plausible_title(title):
            return _clean(title), year
    return None



def _stage_1c_venue_keyword(entry: str) -> Optional[Tuple[str, str]]:
    """
    Extracts the text segment between the author block and the first
    venue-indicator keyword.  Works for:
      [23] Fu… Dual attention network… In Proceedings of CVPR, 2019.
      [10] Chen… MMDetection:… arXiv preprint…, 2019.
      [7]  Chung… Empirical evaluation… CoRR, abs/…, 2014.
      [21] Kim… Towards Understanding… In Proceedings of CHI 2021.
    """
    body, _ = _strip_prefix(entry)
    body = _strip_page_tail(_strip_doi(body))
    year = _find_year(body)
    if not year:
        return None

    vm = _VENUE_KEYWORDS.search(body)
    if vm is None:
        return None

    candidate = body[:vm.start()].strip()

    author_end = _find_author_end(candidate)

    if author_end is None or author_end >= len(candidate) - 15:
        initials_block = re.match(
            r'^(?:[A-Z]\.\s+[A-Za-z\-\']+(?:,\s*(?:and\s+)?|;\s*(?:and\s+)?|,?\s+et\s+al\.?,?\s*)*)+',
            candidate.strip()
        )
        if initials_block:
            end = initials_block.end()
            while end < len(candidate) and candidate[end] in ' .,':
                end += 1
            if end < len(candidate) - 10:
                author_end = end

    if author_end is not None and author_end < len(candidate) - 15:
        title_candidate = candidate[author_end:].strip().lstrip('.,;: ')
    else:
        title_candidate = candidate

    title_candidate = title_candidate.strip().rstrip('.,;:')
    # Remove trailing " In" that leaks from "... title. In Proceedings..."
    title_candidate = re.sub(r'\s+[Ii]n$', '', title_candidate).strip().rstrip('.,;:')
    title_candidate = _cut_at_sentence_boundary(title_candidate)
    if _is_plausible_title(title_candidate):
        return _clean(title_candidate), year
    return None


def _find_author_end(text: str) -> Optional[int]:
    """
    Returns the index right after the author block within `text`.

    Detection order:
      0.  Semicolon-separated "Surname, I.;" MDPI/Elsevier list
      0b. Colon-terminated "Surname, I.," LNCS/Springer list
      1.  Inline year (AAAI/ACL year-second)
      2.  Initials-only author list: "X. Surname[, …and X. Surname]."
      3.  ". " after comma or "et al." (full-name lists with comma separator)
      4.  "and Surname. " (last author in full-name list ending with period)
      5.  First ". " after ≤10-word prefix that leads to an uppercase word
    """
    clean = re.sub(r'arXiv:\S+|CoRR,\s+abs/\S+', '', text, flags=re.IGNORECASE)

    # Matches at least two "Surname, Initial(s);" groups (MDPI / Elsevier style).
    m0 = re.match(
        r'^(?:[A-Z\u00C0-\u024F][A-Za-z\u00C0-\u024F\-\']+,\s*'
        r'[A-Z](?:\.[A-Z])*\.?\s*(?:;\s*)){2,}',
        text
    )
    if m0:
        # Try to consume the trailing "Surname, I. " (last author, no semicolon)
        tail = re.match(
            r'[A-Z\u00C0-\u024F][A-Za-z\u00C0-\u024F\-\']+,\s*'
            r'[A-Z](?:\.[A-Z])*\.\s+',
            text[m0.end():]
        )
        if tail:
            end_pos = m0.end() + tail.end()
            if end_pos < len(text) and (text[end_pos].isupper() or text[end_pos].isdigit()):
                return end_pos
        # Fallback: the semicolon block itself ends at a capital
        if m0.end() < len(text) and text[m0.end()].isupper():
            return m0.end()

    # Pattern: one or more "Surname, I.," groups terminated by ": "
    m0b = re.match(
        r'^(?:[A-Z\u00C0-\u024F][A-Za-z\u00C0-\u024F\-\']+,\s*'
        r'[A-Z](?:\.[A-Z]\.?)*\.?\s*,?\s*)+:\s+',
        text
    )
    if m0b:
        rest_pos = m0b.end()
        if rest_pos < len(text) and text[rest_pos].isupper():
            return rest_pos

    ym = _P_YEAR.search(clean)
    if ym and ym.start() < len(text) * 0.55:
        end = ym.end()
        while end < len(text) and text[end] in ' .':
            end += 1
        return end

    _INIT_BLOCK = re.compile(
        r'^(?:'
        r'(?:[A-Z]\.(?:\s+[A-Z]\.)*\s+[A-Za-z\-\']{2,})'
        r'(?:(?:,\s*(?:and\s+)?|;\s*and\s+|,?\s+et\s+al\.?,?\s*)'
        r'(?:[A-Z]\.(?:\s+[A-Z]\.)*\s+[A-Za-z\-\']{2,})?)*'
        r')\.\s+'
    )
    m2 = _INIT_BLOCK.match(text.strip())
    if m2:
        return m2.end()

    for m in re.finditer(r'\.\s+([A-Z])', text):
        before = text[:m.start()].strip()
        rest = text[m.start() + 2:]
        next_word_m = re.match(r'([A-Za-z\-\']+)', rest)
        next_word = next_word_m.group(1) if next_word_m else ''
        # Skip if next word is a single letter (another initial)
        if len(next_word) == 1:
            continue
        # Skip if the last token before the period is a single uppercase letter.
        # Use \S+ (not ASCII-only [A-Za-z]) so accented names like M¨uhlenbernd
        # are matched in full and not split at the diacritic.
        last_tok_m = re.search(r'(\S+)\s*$', before)
        word_before = last_tok_m.group(1).strip('.,;:()') if last_tok_m else ''
        if len(word_before) == 1 and word_before.isupper():
            continue
        if ',' in before or _P_ET_AL.search(before):
            return m.start() + 2

    m4 = re.search(r'\band\s+[A-Z][A-Za-z\-\']+\.\s+', text)
    if m4:
        return m4.end()

    # Use \S+ (not ASCII-only [A-Za-z]) so accented/unicode surnames like
    # M¨uhlenbernd are matched fully and not confused with single initials.
    for m in re.finditer(r'\.\s+', text):
        after = text[m.end():]
        before = text[:m.start()].strip()
        last_tok_m = re.search(r'(\S+)\s*$', before)
        word_before = last_tok_m.group(1).strip('.,;:()') if last_tok_m else ''
        if len(word_before) == 1 and word_before.isupper():
            continue
        if after and after[0].isupper() and not re.search(r'[:;\d]', before) and len(before.split()) <= 10:
            return m.end()

    return None







def _stage_1g_year_at_end(entry: str) -> Optional[Tuple[str, str]]:
    """
    Handles entries where the year appears at the very end after a comma or in
    parentheses, with NO venue keyword present:
      Mart´ın Abadi et al. TensorFlow: Large-scale machine learning on
      heterogeneous systems, 2015.

    Also handles the very common bibliography-extract format:
      Authors. Title. In International (year)
      Authors. Title. In Proceedings (year)
    where the venue keyword is missing from _VENUE_KEYWORDS but the ". In "
    pattern betrays the boundary.

    Strategy: strip prefix + preprocess, find last year, take the segment
    between the author block end and the year, apply sentence-boundary cut.

    NEW SAFETY: if _find_author_end returns None AND the candidate contains
    no period, the candidate is likely just author names → return None so
    SLM can handle it cleanly.
    """
    body, _ = _strip_prefix(entry)
    body = _strip_page_tail(_strip_doi(body))
    year = _find_year(body)
    if not year:
        return None

    cleaned_body = re.sub(r'arXiv:\S+|CoRR,\s+abs/\S+', '', body, flags=re.IGNORECASE)
    ym = None
    for ym in _P_YEAR.finditer(cleaned_body):
        pass  # walk to last
    if ym is None:
        return None

    candidate = cleaned_body[:ym.start()].strip().rstrip('.,;:, (')

    author_end = _find_author_end(candidate)

    if author_end is None or author_end >= len(candidate) - 10:
        initials_block = re.match(
            r'^(?:[A-Z]\.\s+[A-Za-z\-\']+(?:,\s*(?:and\s+)?|;\s*(?:and\s+)?|,?\s+et\s+al\.?,?\s*)*)+',
            candidate.strip()
        )
        if initials_block:
            end = initials_block.end()
            while end < len(candidate) and candidate[end] in ' .,':
                end += 1
            if end < len(candidate) - 10:
                author_end = end

    if author_end is not None and author_end < len(candidate) - 10:
        title_candidate = candidate[author_end:].strip().lstrip('.,;: ')
    else:
        #    period separator in the candidate, the text is likely a pure
        #    author list with no title.  Return None so Stage 2 / SLM fires.
        if '.' not in candidate:
            return None
        title_candidate = candidate

    title_candidate = title_candidate.strip().rstrip('.,;:,')
    title_candidate = _cut_at_sentence_boundary(title_candidate)
    #    capitalised, no real lowercase content words) it's not a title ───────
    if _looks_like_author_names_only(title_candidate):
        return None

    if _is_plausible_title(title_candidate):
        return _clean(title_candidate), year
    return None



def _stage_1d_after_year(entry: str) -> Optional[Tuple[str, str]]:
    """
    Extracts the segment immediately after the first "YYYY." or "YYYY. "
    up to the next full-stop boundary.  Designed for:

      AAAI style:
        Makridakis, S.; and Hibon, M. 1997. ARMA models and the Box–Jenkins
        methodology. Journal of forecasting, 16(3): 147–163.

      ACL hanging-indent (no bracket, year on second line):
        Alan Akbik… 2018. Contextual string embeddings… In Proceedings…

      IEEE/numeric with year before venue:
        [1] Bengio, P. 1994. Learning long-term… IEEE Trans…
    """
    body, _ = _strip_prefix(entry)
    body = _strip_page_tail(_strip_doi(body))
    year = _find_year(body)
    if not year:
        return None

    ym = _P_YEAR.search(body)
    if ym is None:
        return None

    after_year = body[ym.end():].lstrip('. ')
    if not after_year:
        return None

    vm = _VENUE_KEYWORDS.search(after_year)
    pm = _P_SENT_PERIOD.search(after_year)

    end = len(after_year)
    if vm:
        end = min(end, vm.start())
    if pm:
        end = min(end, pm.start())

    candidate = after_year[:end].strip().rstrip('.,;:')
    if _is_plausible_title(candidate):
        return _clean(candidate), year
    return None



def _stage_1e_aaai_acl(entry: str) -> Optional[Tuple[str, str]]:
    """
    Handles AAAI-style entries where authors are separated by '; and ':
      Mane, S.; Kundu, S.; and Sharma, R. 2023. A Survey on Online Aggression…

    Also handles ACL hanging-indent with no bracket:
      Rie Kubota Ando and Tong Zhang. 2005. A framework for learning…

    This is largely covered by 1d. This stage adds a focused check when
    the body starts with a surname pattern (Last, First.) rather than a bracket.
    """
    body = _clean(entry)
    if body.startswith('['):
        return None  # handled by bracketed stages

    return _stage_1d_after_year(body)  # delegate; same logic applies



def _stage_1f_numeric_short(entry: str) -> Optional[Tuple[str, str]]:
    """
    Last-resort regex stage for short bracketed entries like:
      [8] Chris Dyer… Recurrent neural network grammars. In Proc. of NAACL, 2016.
      [9] Jonas Gehring… (truncated — no year visible)

    Strategy: after stripping the bracket prefix and the author block, extract
    the first period-delimited sentence of length 10–200 chars.
    Falls back to MEDIUM confidence because author boundary is less reliable.
    """
    body, prefix = _strip_prefix(entry)
    if not prefix:
        return None  # only fires for numeric/alpha-key styles

    body = _strip_page_tail(_strip_doi(body))
    year = _find_year(body)  # may be None for truncated entries

    author_end = _find_author_end(body)
    remainder = body[author_end:].lstrip('.,; ') if author_end else body

    parts = re.split(r'\.\s+', remainder)
    for part in parts:
        part = part.strip().rstrip('.,;:')
        if _is_plausible_title(part):
            return _clean(part), year or "UNKNOWN"

    return None



def _split_on_sentence_periods(text: str) -> list:
    """
    Split `text` on '. [UPPERCASE]' boundaries that represent real sentence
    endings, NOT on periods that are part of single-letter initials.

    Rule: a period is a sentence boundary when the character directly before
    it is NOT a single uppercase letter (i.e. not an initial like "J." or "R.").
    Uses a 1-char negative lookbehind: (?<![A-Z])
    """
    return re.split(r'(?<![A-Z])\.\s+(?=[A-Z])', text)


def _stage_1b_comma_minimization(entry: str) -> Optional[Tuple[str, str]]:
    """
    User's requested high-priority logic:
    1. Title is between top two longest sentences (strings between two full stops).
    2. Candidate must have least number of commas (less than 2).
    3. Loop clean up done before (in preprocess).
    """
    # We split on any period followed by space
    segments = [s.strip() for s in re.split(r'\.\s+', entry) if s.strip()]
    
    # Filter for segments with < 2 commas
    candidates = [s for s in segments if s.count(',') < 2]
    if not candidates:
        return None
        
    # Find top two longest sentences from the filtered candidates
    candidates.sort(key=len, reverse=True)
    top_2 = candidates[:2]
    
    # Use the one with the least number of commas
    best = min(top_2, key=lambda s: s.count(','))
    
    # Final cleanup of leading non-alpha noise on the selected title
    best = re.sub(r'^[^a-zA-Z]+', '', best).strip()
    
    # Ensure no internal full stops (already true from split, but keep clean)
    best = best.replace('.', '')
    
    year = _find_year(entry)
    if _is_plausible_title(best) and year:
        return _clean(best), year
        
    return None


def _stage_1h_dot_segmentation(entry: str) -> Optional[Tuple[str, str]]:
    """
    Legacy last-resort version of comma-minimization.
    Now largely superseded by _stage_1b_comma_minimization.
    """
    result = _stage_1b_comma_minimization(entry)
    return result




def extract_title_year_from_reference(
    entry_text: str,
    groq_api_key: Optional[str] = None,
    *,
    target_author: Optional[str] = None,
    target_year: Optional[str] = None,
    use_local_llm: bool = False,
) -> Optional[dict]:
    """
    Drop-in replacement for definitions.extract_title_year_from_reference.

    Runs the multi-step regex pipeline before falling back to the SLM/Groq
    API.  Returns a dict {"title": str, "year": str} or None.

    The pipeline is:
      • _clean:            fix whitespace + PDF hyphenation artefacts
      • _preprocess_entry: strip leading "] " and "[CrossRef]" garbage
                           that appears when a citation-key bracket is
                           partially consumed during bibliography extraction
      • Stage 1a-1g:      regex-based extraction
      • Stage 2:           SLM/Groq fallback
    """
    text = _clean(entry_text)
    text = _preprocess_entry(text, target_author=target_author)
    if not text:
        return None

    result = _stage_1a_quoted_title(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1b_comma_minimization(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1c_venue_keyword(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1d_after_year(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1e_aaai_acl(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1f_numeric_short(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1g_year_at_end(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    result = _stage_1h_dot_segmentation(text)
    if result:
        title, year = result
        return {"title": title, "year": year}

    if groq_api_key or use_local_llm:
        slm_result = _stage_2_slm_fallback(
            text,
            groq_api_key=groq_api_key,
            use_local_llm=use_local_llm,
            target_author=target_author,
            target_year=target_year,
        )
        if slm_result:
            return slm_result

    year = _find_year(text)
    return {"title": None, "year": year} if year else None



def _stage_2_slm_fallback(
    entry_text: str,
    *,
    groq_api_key: Optional[str],
    use_local_llm: bool,
    target_author: Optional[str],
    target_year: Optional[str],
) -> Optional[dict]:
    """
    Thin wrapper around the existing definitions.find_title_via_llm (or
    equivalent Groq call).  Kept minimal so the calling code in
    definitions.py can slot this in.

    Returns {"title": str, "year": str} or None.
    """
    try:
        from . import definitions as _defs
        res = _defs.extract_title_year_from_reference(
            entry_text,
            groq_api_key=groq_api_key,
            use_local_llm=use_local_llm,
        )
        if res and res.get("title") and res["title"] not in ("NOT_FOUND", ""):
            return res
    except Exception:
        pass
    return None



if __name__ == "__main__":
    # (entry_text, expected_title_substring_or_None, expected_year)
    # expected_title=None → entry has no extractable title; SLM must handle it
    _CASES = [
        ("[23] Jun Fu, Jing Liu, Haijie Tian, Yong Li, Yongjun Bao, Zhiwei Fang, and Hanqing Lu. "
         "Dual attention network for scene segmentation. In Proceedings of the IEEE Conference "
         "on Computer Vision and Pattern Recognition, pages 3146–3154, 2019. 3, 7",
         "Dual attention network for scene segmentation", "2019"),

        ("[10] Kai Chen, Jiaqi Wang, Jiangmiao Pang, Yuhang Cao, Yu Xiong, Xiaoxiao Li, "
         "Shuyang Sun, Wansen Feng, Ziwei Liu, Jiarui Xu, et al. Mmdetection: Open mmlab "
         "detection toolbox and benchmark. arXiv preprint arXiv:1906.07155, 2019. 6, 9",
         "Mmdetection: Open mmlab detection toolbox and benchmark", "2019"),

        ("Makridakis, S.; and Hibon, M. 1997. ARMA models and the Box–Jenkins methodology. "
         "Journal of forecasting, 16(3): 147–163.",
         "ARMA models and the Box–Jenkins methodology", "1997"),

        ("Alan Akbik, Duncan Blythe, and Roland Vollgraf. 2018. Contextual string embeddings "
         "for sequence labeling. In Proceedings of the 27th International Conference on "
         "Computational Linguistics, pages 1638–1649.",
         "Contextual string embeddings for sequence labeling", "2018"),

        ("[1] Y. Bengio, P. Simard, and P. Frasconi. Learning long-term dependencies with gradient "
         "descent is difficult. IEEE Transactions on Neural Networks, 5(2):157–166, 1994.",
         "Learning long-term dependencies with gradient descent is difficult", "1994"),

        ('[Bro+16] G. Brockman, V. Cheung, L. Pettersson, J. Schneider, J. Schulman, J. Tang, '
         'and W. Zaremba. "OpenAI Gym". In: arXiv preprint arXiv:1606.01540 (2016).',
         "OpenAI Gym", "2016"),

        ("[2] C. M. Bishop. Neural networks for pattern recognition. Oxford university press, 1995.",
         "Neural networks for pattern recognition", "1995"),

        ("[7] Junyoung Chung, Çaglar Gülçehre, Kyunghyun Cho, and Yoshua Bengio. Empirical "
         "evaluation of gated recurrent neural networks on sequence modeling. CoRR, abs/1412.3555, 2014.",
         "Empirical evaluation of gated recurrent neural networks on sequence modeling", "2014"),

        ("Rami Al-Rfou, Dokook Choe, Noah Constant, Mandy Guo, and Llion Jones. 2018. "
         "Character-level language modeling with deeper self-attention. arXiv preprint arXiv:1808.04444.",
         "Character-level language modeling with deeper self-attention", "2018"),

        ("Philip Bachman, R Devon Hjelm, and William Buchwalter. Learning representations by "
         "maximizing mutual information across views. In NeurIPS, 2019.",
         "Learning representations by maximizing mutual information across views", "2019"),

        ("] Praveen Palanisamy. Multi-agent con- nected autonomous driving using deep "
         "reinforcement learning. In International Joint (2020)",
         "Multi-agent connected autonomous driving using deep reinforcement learning", "2020"),

        ("] Chongjie Zhang and Victor Lesser. Coordinating multi-agent reinforcement "
         "learning with limited communication. In International (2013)",
         "Coordinating multi-agent reinforcement learning with limited communication", "2013"),

        ("] Tabish Rashid, Mikayel Samvelyan, Christian Schroeder, Gregory Farquhar, "
         "Jakob Foerster, and Shimon Whiteson. Qmix: Monotonic value function factorisation "
         "for deep multi-agent reinforcement learning. In International (2019)",
         "Qmix: Monotonic value function factorisation for deep multi-agent reinforcement learning",
         "2019"),

        ("] Jianhao Wang, Zhizhou Ren, Terry Liu, Yang Yu, and Chongjie Zhang. Qplex: "
         "Duplex dueling multi-agent q-learning. In International (2018)",
         "Qplex: Duplex dueling multi-agent q-learning", "2018"),

        ("] Eugenio Bargiacchi, Timothy Verstraeten, Diederik Roijers, Ann Now\u00e9, "
         "and Hado Hasselt. Learning to coordinate with coordination graphs in repeated "
         "single-stage multi-agent decision problems (2022)",
         "Learning to coordinate with coordination graphs in repeated single-stage",
         "2022"),

        ("] Carlos Guestrin, Michail Lagoudakis, and Ronald Parr. "
         "Coordinated reinforcement learning (1989)",
         "Coordinated reinforcement learning", "1989"),

        ("] Wei Fu, Chao Yu, Zelai Xu, Jiaqi Yang, and Yi Wu. Revisiting some common "
         "practices in cooperative multi-agent reinforcement learning (2022)",
         "Revisiting some common practices", "2022"),

        ("] E. Lorini and R. M\u00fchlenbernd. The long-term benefits of following fairness "
         "norms: A game-theoretic analysis (2018)",
         "The long-term benefits of following fairness norms", "2018"),

        ("] J. Lang. Logical preference representation and combinatorial vote. Annals "
         "of Mathematics and Artificial Intelligence, 42(1-3):37-71 (2004)",
         "Logical preference representation and combinatorial vote", "2004"),

        ("] R. Abelson. Difference between belief and knowledge systems. Cognitive Science, "
         "3, 1979. [Ajmeri et al., 2020] N. Ajmeri, H. Guo, P. Murukannaiah, and M. Singh. "
         "Elessar: Ethics in norm-aware agents (2017)",
         "Difference between belief and knowledge systems", "1979"),

        ("] Richard M. Karp. On the computational complexity of combinatorial problems. "
         "Networks, 5(1):45-68, 1975. [Kawarabayashi et al., 2012] Ken-ichi Kawarabayashi, "
         "Yusuke Kobayashi, and Bruce Reed. The disjoint paths problem in quadratic time (2015)",
         "On the computational complexity of combinatorial problems", "1975"),

        ("] Guy Amir, Davide Corsi, Raz Yerushalmi, Luca Marzari, David Harel, "
         "Alessandro Farinelli, and Guy Katz (2021)", None, "2021"),

        ("] Alessio Lomuscio and Lalit Maganti. An approach to reachability analysis "
         "for feed-forward relu neural networks (2021)",
         "An approach to reachability analysis for feed-forward relu neural networks", "2021"),

        ("] Frans A. Oliehoek and Christopher Amato (2016)", None, "2016"),
        ("] Wei Fu, Chao Yu, Zelai Xu, Jiaqi Yang, and Yi Wu (2022)", None, "2022"),

        ("30. Liu, C.; Yang, L.; Qu, J. A structured data preprocessing method based on "
         "hybrid encoding (2020)",
         "A structured data preprocessing method based on hybrid encoding", "2020"),

        ("1. Akrami, H., Aydore, S., Leahy, R.M., Joshi, A.A.: Robust variational autoencoder "
         "for tabular data with beta divergence. arXiv preprint arXiv:2006.08204 (2020)",
         "Robust variational autoencoder for tabular data with beta divergence", "2020"),
    ]

    NONE_TITLE_SET = {c[0] for c in _CASES if c[1] is None}

    print(f"{'Entry[:67]':<69} {'ExpYr':<6} {'GotYr':<6} Result")
    print("-" * 130)
    passed = failed = 0
    for entry, exp_title, exp_year in _CASES:
        res = extract_title_year_from_reference(entry)
        got_title = (res or {}).get("title")
        got_year  = (res or {}).get("year")
        label = entry.strip()[:67].replace('\n', ' ')

        if entry in NONE_TITLE_SET:
            ok = got_title is None
            verdict = "OK ->SLM" if ok else f"FAIL WRONG={repr(got_title)}"
        else:
            ok = (
                got_title is not None
                and (exp_title or "").lower() in got_title.lower()
                and (exp_year is None or got_year == exp_year)
            )
            verdict = f"OK {got_title}" if ok else f"FAIL title={repr(got_title)} yr={got_year}"

        if ok: passed += 1
        else:   failed += 1
        print(f"{label:<69} {str(exp_year):<6} {str(got_year):<6} {verdict}")

    print(f"\nPassed: {passed}/{passed+failed}")