from typing import List, Dict, Tuple, Optional
import json
from pathlib import Path
from collections import defaultdict
import math
import re
import unicodedata
import warnings


def _chi2_sf(x: float, df: int = 1) -> float:
    """
    Survival function P(χ² > x) for chi-squared distribution.

    Implemented via the regularised upper incomplete gamma function using
    only Python's math module (no scipy dependency).

    For df=1 (McNemar test):   P(χ² > x) = erfc(sqrt(x/2))
    For df=2 (general):        1 - (1 - exp(-x/2))
    General case via series expansion of Γ(df/2, x/2) / Γ(df/2).

    Reference: Numerical Recipes §6.2
    """
    if x <= 0.0:
        return 1.0
    k = df / 2.0
    return _gammaincc(k, x / 2.0)


def _gammaincc(a: float, x: float) -> float:
    """Upper regularised incomplete gamma function Q(a, x) ≈ 1 − P(a, x)."""
    if x < 0:
        return 1.0
    if x == 0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gammaincl_series(a, x)
    else:
        return _gammaincc_cf(a, x)


def _gammaincl_series(a: float, x: float) -> float:
    """Lower incomplete gamma P(a, x) via series expansion."""
    if x == 0:
        return 0.0
    ap = a
    s = 1.0 / a
    delta = s
    for _ in range(300):
        ap += 1.0
        delta *= x / ap
        s += delta
        if abs(delta) < abs(s) * 1e-12:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammaincc_cf(a: float, x: float) -> float:
    """Upper incomplete gamma Q(a, x) via Lentz continued fraction."""
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 301):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def normalize(text: str) -> str:
    """
    Apply the standard normalization protocol (§4) to a string before comparison.
    Steps: NFKC → lowercase → strip → collapse whitespace → strip boundary punct.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'^[^\w]+|[^\w]+$', '', text)
    return text


class AnnotationMetrics:
    """
    Compute evaluation metrics for annotation quality.

    Metrics implemented:
    - Detection: Precision, Recall, F1 (did we find the right things?)
    - Extraction: Exact Match, Token F1 (did we extract the right definitions?)
    - Confidence: ECE (is our confidence calibrated?)
    """

    @staticmethod
    def precision_recall_f1(
        predictions: List[str],
        ground_truth: List[str]
    ) -> Tuple[float, float, float]:
        """
        Calculate precision, recall, and F1 score.

        Args:
            predictions: List of predicted items (e.g., detected abbreviations)
            ground_truth: List of ground truth items

        Returns:
            (precision, recall, f1) tuple
        """
        pred_set = set(predictions)
        gt_set = set(ground_truth)

        if not pred_set:
            return (0.0, 0.0, 0.0)

        true_positives = len(pred_set & gt_set)
        false_positives = len(pred_set - gt_set)
        false_negatives = len(gt_set - pred_set)

        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return (precision, recall, f1)

    @staticmethod
    def exact_match_accuracy(
        predictions: Dict[str, str],
        ground_truth: Dict[str, str]
    ) -> float:
        """
        Calculate exact match accuracy for definitions.

        Args:
            predictions: Dict mapping term -> predicted definition
            ground_truth: Dict mapping term -> correct definition

        Returns:
            Accuracy (0-1)
        """
        if not ground_truth:
            return 0.0

        matches = 0
        for term, gt_def in ground_truth.items():
            pred_def = predictions.get(term, "")
            if normalize(pred_def) == normalize(gt_def):
                matches += 1

        return matches / len(ground_truth)

    @staticmethod
    def token_f1_accuracy(
        predictions: Dict[str, str],
        ground_truth: Dict[str, str],
        threshold: float = 0.5
    ) -> float:
        """
        Macro-averaged Token F1 (Dice coefficient) over all GT items.

        Per Equation 4 in the paper:
            TF1(ê, e) = 2·|T̂ ∩ T*| / (|T̂| + |T*|)

        Returns the mean Token F1 across all ground-truth items. Items
        present in GT but absent from predictions contribute 0.0 to the
        average, correctly penalising missed resolutions.

        Args:
            predictions: Dict mapping term -> predicted definition
            ground_truth: Dict mapping term -> correct definition
            threshold: Unused (retained for API backward compat). The
                       returned value is a continuous average, not a
                       thresholded count.

        Returns:
            Mean Token F1 in [0, 1]
        """
        if not ground_truth:
            return 0.0

        total_f1 = 0.0
        for term, gt_def in ground_truth.items():
            pred_def = predictions.get(term, "")

            pred_tokens = set(normalize(pred_def).split())
            gt_tokens = set(normalize(gt_def).split())

            if not gt_tokens:
                continue

            intersection = len(pred_tokens & gt_tokens)
            denominator = len(pred_tokens) + len(gt_tokens)
            token_f1 = (2 * intersection / denominator) if denominator > 0 else 0.0

            total_f1 += token_f1

        return total_f1 / len(ground_truth)

    @staticmethod
    def partial_match_accuracy(
        predictions: Dict[str, str],
        ground_truth: Dict[str, str],
        threshold: float = 0.6
    ) -> float:
        """
        Deprecated alias for token_f1_accuracy. Use token_f1_accuracy instead.
        Retained for backward compatibility only.
        """
        warnings.warn(
            "partial_match_accuracy is deprecated; use token_f1_accuracy instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return AnnotationMetrics.token_f1_accuracy(predictions, ground_truth, threshold)

    @staticmethod
    def token_f1_score(pred_def: str, gt_def: str) -> float:
        """
        Compute Token F1 (Dice coefficient) for a single prediction/gold pair.

        Per Equation 4: TF1 = 2·|T̂ ∩ T*| / (|T̂| + |T*|)
        Normalizes both strings per §4 before comparison.
        Returns a float in [0, 1]. Used for per-item calibration correctness.
        """
        pred_tokens = set(normalize(pred_def).split())
        gt_tokens = set(normalize(gt_def).split())
        if not gt_tokens and not pred_tokens:
            return 1.0
        if not gt_tokens or not pred_tokens:
            return 0.0
        intersection = len(pred_tokens & gt_tokens)
        denominator = len(pred_tokens) + len(gt_tokens)
        return (2 * intersection / denominator) if denominator > 0 else 0.0

    @staticmethod
    def expected_calibration_error(
        predictions: List[Tuple[str, float, bool]],
        num_bins: int = 10
    ) -> float:
        """
        Calculate Expected Calibration Error (ECE) for confidence estimates.

        ECE measures how well confidence scores match actual accuracy.
        Lower is better (0 = perfectly calibrated).

        Correctness definition (§12.1, §15): a prediction is marked correct only
        if (a) the term is detected in the ground truth AND (b) Token F1 ≥ 0.5
        against the gold expansion/meaning/title. Detection-only correctness is
        insufficient.

        Args:
            predictions: List of (prediction, confidence, is_correct) tuples
                confidence: numeric score mapped via confidence_to_numeric
                            (HIGH → 0.95, LOW → 0.65)
                is_correct: True if detected AND Token F1 ≥ 0.5 against gold

        Returns:
            ECE score (0-1)

        Reference:
        Guo et al. (2017) "On Calibration of Modern Neural Networks"
        """
        if not predictions:
            return 0.0

        bins = defaultdict(list)
        bin_size = 1.0 / num_bins

        for pred, confidence, correct in predictions:
            bin_idx = min(int(confidence / bin_size), num_bins - 1)
            bins[bin_idx].append((confidence, correct))

        ece = 0.0
        total = len(predictions)

        for bin_idx in range(num_bins):
            if bin_idx not in bins:
                continue

            bin_items = bins[bin_idx]
            bin_count = len(bin_items)

            avg_confidence = sum(conf for conf, _ in bin_items) / bin_count

            accuracy = sum(1 for _, correct in bin_items if correct) / bin_count

            ece += (bin_count / total) * abs(avg_confidence - accuracy)

        return ece

    @staticmethod
    def confidence_to_numeric(confidence: str) -> float:
        """
        Map confidence tier to a numeric probability for ECE calculation.

        Confidence tiers (aligned with paper §5.2):
            HIGH   → 0.95   (DIE — deterministic regex extraction)
            MEDIUM → 0.65   (RAG — SLM inference that passed all post-filters)
            LOW    → 0.0    (Discarded — not rendered, excluded from eval)
        """
        mapping = {
            "HIGH":   0.95,
            "MEDIUM": 0.65,
            "LOW":    0.0,
        }
        return mapping.get(confidence, 0.65)

    @staticmethod
    def brier_score(
        predictions: List[Tuple[str, float, bool]]
    ) -> float:
        """
        Compute the Brier Score: mean squared error between confidence and outcome.

        Brier Score = (1/N) Σ (confidence_i - outcome_i)²

        A perfectly calibrated and sharp system scores 0.0.
        A system that assigns 0.5 to everything scores 0.25.

        Args:
            predictions: List of (term, confidence_numeric, is_correct) tuples
                         — same format as expected_calibration_error.

        Returns:
            Brier Score in [0, 1]  (lower is better)
        """
        if not predictions:
            return 0.0
        total = sum(
            (conf - (1.0 if correct else 0.0)) ** 2
            for _, conf, correct in predictions
        )
        return total / len(predictions)

    @staticmethod
    def mcnemar_test(
        correct_a: List[bool],
        correct_b: List[bool]
    ) -> Dict:
        """
        McNemar's test (with continuity correction) for comparing two systems
        on the same set of items.

        Paired items where both are wrong (n00) or both right (n11) are
        uninformative.  Only discordant pairs matter:
            n01 — System A wrong, System B correct
            n10 — System A correct, System B wrong

        Statistic (with Yates continuity correction):
            χ² = (|n01 − n10| − 1)² / (n01 + n10)

        p-value approximated from χ²(df=1) CDF.

        Args:
            correct_a: List of booleans for system A (one per item)
            correct_b: List of booleans for system B (one per item)

        Returns:
            dict with keys:
                chi2       – test statistic
                p_value    – two-tailed p-value
                n01        – A wrong, B correct
                n10        – A correct, B wrong
                n_pairs    – total paired items
                significant – True if p < 0.05
        """
        if len(correct_a) != len(correct_b):
            raise ValueError("Both lists must have equal length (paired items).")

        n01 = sum(1 for a, b in zip(correct_a, correct_b) if not a and b)
        n10 = sum(1 for a, b in zip(correct_a, correct_b) if a and not b)
        n_disc = n01 + n10

        if n_disc == 0:
            return {
                "chi2": 0.0,
                "p_value": 1.0,
                "n01": 0,
                "n10": 0,
                "n_pairs": len(correct_a),
                "significant": False,
                "note": "No discordant pairs — systems are identical on this set"
            }

        chi2 = (abs(n01 - n10) - 1.0) ** 2 / n_disc

        p_value = _chi2_sf(chi2, df=1)

        return {
            "chi2": round(chi2, 4),
            "p_value": round(p_value, 6),
            "n01": n01,
            "n10": n10,
            "n_pairs": len(correct_a),
            "significant": p_value < 0.05
        }


class EvaluationDataset:
    """
    Manage ground truth annotations for evaluation.

    Supports both the legacy flat format and the locked ground truth schema
    from §3.2 (paper_id-keyed dicts inside 'citations', 'abbreviations', 'symbols').
    """

    def __init__(self, json_path: Optional[str] = None):
        """Load ground truth dataset from JSON."""
        self.data = {
            "citations": [],
            "abbreviations": [],
            "symbols": []
        }

        if json_path and Path(json_path).exists():
            with open(json_path, 'r') as f:
                self.data = json.load(f)

    def save(self, json_path: str):
        """Save ground truth dataset to JSON."""
        with open(json_path, 'w') as f:
            json.dump(self.data, f, indent=2)

    def add_citation(self, text: str, title: str, year: str, page: int):
        """Add ground truth citation."""
        self.data["citations"].append({
            "text": text,
            "title": title,
            "year": year,
            "page": page
        })

    def add_abbreviation(self, text: str, full_form: str, page: int):
        """Add ground truth abbreviation."""
        self.data["abbreviations"].append({
            "text": text,
            "full_form": full_form,
            "page": page
        })

    def add_symbol(self, text: str, meaning: str, page: int):
        """Add ground truth symbol."""
        self.data["symbols"].append({
            "text": text,
            "meaning": meaning,
            "page": page
        })


class ResultsAnalyzer:
    """
    Analyze annotation results against ground truth.

    Generates metrics for VIS paper Section 5 (Evaluation).
    """

    def __init__(self, ground_truth: EvaluationDataset):
        """Initialize with ground truth dataset."""
        self.ground_truth = ground_truth.data

    @staticmethod
    def _extract_year(s: str) -> Optional[int]:
        """
        Extract a trailing year in parentheses from a title string, e.g. '... (2020)'.
        Returns an int year or None if not found/parseable.
        Used to parse years from the prediction 'Title (Year)' format.
        """
        if not s:
            return None
        m = re.search(r"\((\d{4}[a-z]?)\)\s*$", s)
        if m:
            try:
                return int(m.group(1)[:4])
            except (ValueError, TypeError):
                return None
        return None

    def evaluate_citations(self, predictions: List[Dict]) -> Dict:
        """
        Evaluate citation detection and extraction.

        Predictions must include:
          - 'text': the marker string (detection key)
          - 'title': extracted paper title string
          - 'year': extracted year as int (parsed from 'Title (Year)' by map_predictions)

        Ground truth is read from self.ground_truth['citations'], which may be either
        a list of dicts or a paper_id-keyed dict (locked GT schema).

        Returns metrics dict with:
          detection: precision, recall, f1
          extraction: exact_match, token_f1 (title), year_exact_match
        """
        pred_texts = [c["text"] for c in predictions]

        gt_texts = []
        gt_titles: Dict[str, str] = {}
        gt_years: Dict[str, Optional[int]] = {}
        gt_citations = self.ground_truth.get("citations", {})

        if isinstance(gt_citations, dict):
            for pid, entries in gt_citations.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    marker = entry.get("marker_in_body") or entry.get("text")
                    if not marker:
                        continue
                    gt_texts.append(marker)
                    gt_titles[marker] = entry.get("title", "")
                    y = entry.get("year")
                    try:
                        gt_years[marker] = int(y) if y is not None else None
                    except (ValueError, TypeError):
                        gt_years[marker] = None
        else:
            for item in gt_citations:
                marker = item.get("text") or item.get("marker_in_body")
                if not marker:
                    continue
                gt_texts.append(marker)
                gt_titles[marker] = item.get("title", "")
                y = item.get("year")
                try:
                    gt_years[marker] = int(y) if y is not None else None
                except (ValueError, TypeError):
                    gt_years[marker] = None

        precision, recall, f1 = AnnotationMetrics.precision_recall_f1(pred_texts, gt_texts)

        pred_titles = {c["text"]: c.get("title", "") for c in predictions}
        pred_years:  Dict[str, Optional[int]] = {c["text"]: c.get("year") for c in predictions}

        detected = set(pred_texts) & set(gt_texts)
        pred_title_subset = {k: v for k, v in pred_titles.items() if k in detected}
        gt_title_subset   = {k: v for k, v in gt_titles.items()   if k in detected}

        exact_match  = AnnotationMetrics.exact_match_accuracy(pred_title_subset, gt_title_subset)
        token_f1_acc = AnnotationMetrics.token_f1_accuracy(pred_title_subset, gt_title_subset)

        year_matches = 0
        for key in detected:
            gt_y   = gt_years.get(key)
            pred_y = pred_years.get(key)
            if gt_y is None:
                continue
            if pred_y == gt_y:
                year_matches += 1

        year_exact_match = (year_matches / len(detected)) if detected else 0.0

        return {
            "detection": {
                "precision": precision,
                "recall":    recall,
                "f1":        f1
            },
            "resolution": {
                "exact_match":       exact_match,
                "token_f1":          token_f1_acc,
                "year_exact_match":  year_exact_match
            }
        }

    def evaluate_abbreviations(self, predictions: List[Dict]) -> Dict:
        """
        Evaluate abbreviation detection and expansion accuracy.

        Returns metrics dict with detection P/R/F1 and expansion exact_match / token_f1.
        """
        pred_texts = [a["text"] for a in predictions]
        gt_texts = [a["text"] for a in self.ground_truth.get("abbreviations", [])]

        precision, recall, f1 = AnnotationMetrics.precision_recall_f1(pred_texts, gt_texts)

        pred_expansions = {a["text"]: a.get("full_form", "") for a in predictions}
        gt_expansions   = {a["text"]: a.get("full_form", "") for a in self.ground_truth.get("abbreviations", [])}

        detected       = set(pred_texts) & set(gt_texts)
        pred_subset    = {k: v for k, v in pred_expansions.items() if k in detected}
        gt_subset      = {k: v for k, v in gt_expansions.items()   if k in detected}

        exact_match  = AnnotationMetrics.exact_match_accuracy(pred_subset, gt_subset)
        token_f1_acc = AnnotationMetrics.token_f1_accuracy(pred_subset, gt_subset)

        return {
            "detection": {
                "precision": precision,
                "recall":    recall,
                "f1":        f1
            },
            "resolution": {
                "exact_match": exact_match,
                "token_f1":    token_f1_acc
            }
        }

    def evaluate_symbols(self, predictions: List[Dict]) -> Dict:
        """
        Evaluate symbol detection and meaning extraction accuracy.

        Returns metrics dict with detection P/R/F1 and meaning exact_match / token_f1.
        """
        pred_texts = [s["text"] for s in predictions]
        gt_texts   = [s["text"] for s in self.ground_truth.get("symbols", [])]

        precision, recall, f1 = AnnotationMetrics.precision_recall_f1(pred_texts, gt_texts)

        pred_meanings = {s["text"]: s.get("meaning", "") for s in predictions}
        gt_meanings   = {s["text"]: s.get("meaning", "") for s in self.ground_truth.get("symbols", [])}

        detected    = set(pred_texts) & set(gt_texts)
        pred_subset = {k: v for k, v in pred_meanings.items() if k in detected}
        gt_subset   = {k: v for k, v in gt_meanings.items()   if k in detected}

        exact_match  = AnnotationMetrics.exact_match_accuracy(pred_subset, gt_subset)
        token_f1_acc = AnnotationMetrics.token_f1_accuracy(pred_subset, gt_subset)

        return {
            "detection": {
                "precision": precision,
                "recall":    recall,
                "f1":        f1
            },
            "resolution": {
                "exact_match": exact_match,
                "token_f1":    token_f1_acc
            }
        }

    def evaluate_confidence_calibration(self, predictions: List[Dict], annotation_type: str) -> float:
        """
        Evaluate confidence calibration using ECE.

        Correctness definition (§12.1, §15):
          An annotation is correct if and only if:
            (a) the term is present in the ground truth set (detected), AND
            (b) Token F1 (Jaccard) ≥ 0.5 between the predicted and gold
                expansion / meaning / title.
          Detection-only correctness is insufficient — a system that finds the
          right abbreviation but returns a wrong expansion must not be credited.

        Args:
            predictions:     List of prediction dicts with 'text' and 'confidence'
            annotation_type: 'citations', 'abbreviations', or 'symbols'

        Returns:
            ECE score in [0, 1] (lower is better)
        """
        gt_data = self.ground_truth.get(annotation_type, [])

        gt_map: Dict[str, str] = {}
        for item in gt_data:
            text = item.get("text") or item.get("abbreviation") or item.get("symbol") or item.get("marker_in_body")
            if not text:
                continue
            if annotation_type == "citations":
                gt_map[text] = item.get("title", "")
            elif annotation_type == "abbreviations":
                gt_map[text] = item.get("full_form", "") or item.get("expansion", "")
            elif annotation_type == "symbols":
                gt_map[text] = item.get("meaning", "")

        pred_map: Dict[str, str] = {}
        for pred in predictions:
            text = pred.get("text")
            if not text:
                continue
            if annotation_type == "citations":
                pred_map[text] = pred.get("title", "")
            elif annotation_type == "abbreviations":
                pred_map[text] = pred.get("full_form", "")
            elif annotation_type == "symbols":
                pred_map[text] = pred.get("meaning", "")

        eval_data: List[Tuple[str, float, bool]] = []
        for pred in predictions:
            text           = pred.get("text")
            confidence_str = pred.get("confidence", "MEDIUM")
            confidence_num = AnnotationMetrics.confidence_to_numeric(confidence_str)

            detected = text in gt_map
            token_f1 = AnnotationMetrics.token_f1_score(
                pred_map.get(text, ""),
                gt_map.get(text, "")
            )
            is_correct = detected and (token_f1 >= 0.5)

            eval_data.append((text, confidence_num, is_correct))

        return AnnotationMetrics.expected_calibration_error(eval_data)

    def generate_report(self, predictions: Dict) -> str:
        """
        Generate formatted evaluation report for VIS paper.

        Args:
            predictions: Dict with 'citations', 'abbreviations', 'symbols' lists

        Returns:
            Markdown-formatted report string
        """
        report = "# GlossVis Evaluation Results\n\n"

        if "citations" in predictions:
            cit_metrics = self.evaluate_citations(predictions["citations"])
            report += "## Citations\n\n"
            report += "**Detection:**\n"
            report += f"- Precision: {cit_metrics['detection']['precision']:.3f}\n"
            report += f"- Recall:    {cit_metrics['detection']['recall']:.3f}\n"
            report += f"- F1:        {cit_metrics['detection']['f1']:.3f}\n\n"
            report += "**Extraction:**\n"
            report += f"- Title Exact Match:   {cit_metrics['extraction']['exact_match']:.3f}\n"
            report += f"- Title Token F1:      {cit_metrics['extraction']['token_f1']:.3f}\n"
            report += f"- Year Exact Match:    {cit_metrics['extraction']['year_exact_match']:.3f}\n\n"

        if "abbreviations" in predictions:
            abb_metrics = self.evaluate_abbreviations(predictions["abbreviations"])
            report += "## Abbreviations\n\n"
            report += "**Detection:**\n"
            report += f"- Precision: {abb_metrics['detection']['precision']:.3f}\n"
            report += f"- Recall:    {abb_metrics['detection']['recall']:.3f}\n"
            report += f"- F1:        {abb_metrics['detection']['f1']:.3f}\n\n"
            report += "**Expansion:**\n"
            report += f"- Exact Match: {abb_metrics['expansion']['exact_match']:.3f}\n"
            report += f"- Token F1:    {abb_metrics['expansion']['token_f1']:.3f}\n\n"

        if "symbols" in predictions:
            sym_metrics = self.evaluate_symbols(predictions["symbols"])
            report += "## Symbols\n\n"
            report += "**Detection:**\n"
            report += f"- Precision: {sym_metrics['detection']['precision']:.3f}\n"
            report += f"- Recall:    {sym_metrics['detection']['recall']:.3f}\n"
            report += f"- F1:        {sym_metrics['detection']['f1']:.3f}\n\n"
            report += "**Meaning:**\n"
            report += f"- Exact Match: {sym_metrics['meaning']['exact_match']:.3f}\n"
            report += f"- Token F1:    {sym_metrics['meaning']['token_f1']:.3f}\n\n"

        return report