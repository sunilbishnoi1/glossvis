import os
import sys
import json
import time
import asyncio
import argparse
import re
from pathlib import Path
from typing import Dict, List, Any, Optional

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from package.src.glosser.main import annotate
from package.src.glosser.services.evaluation import AnnotationMetrics, ResultsAnalyzer, EvaluationDataset


SCRIPT_DIR = Path(__file__).resolve().parent
PAPERS_DIR = SCRIPT_DIR / "papers"
GROUND_TRUTH_PATH = SCRIPT_DIR / "ground_truth" / "complete_groundtruth_LOCKED.json"
RESULTS_PATH = SCRIPT_DIR / "evaluation_results.json"

MODELS = [
    "gemma3:4b",        
    "qwen2.5:1.5b",
    "llama3.2:3b",
    "mistral:7b",
    "qwen2.5:7b",
    "phi4:14b",
]

PAPER_LIST = [
    "faster_rcnn.pdf", "unet.pdf", "gcn.pdf", "vit.pdf", "ddpm.pdf", "swin.pdf",
    "efficientnet.pdf", "TSGAN_Aggression_Forecasting.pdf", "resnet.pdf",
    "attention_transformer.pdf", "ppo.pdf", "bert.pdf"
]

REQUIRED_TIMING_FIELDS = [
    "parsing_seconds",
    "phase1_seconds",
    "phase2_seconds",
    "rendering_seconds",
    "total_seconds",
]


def load_ground_truth():
    if not GROUND_TRUTH_PATH.exists():
        print(f"ERROR: Locked ground truth file not found at {GROUND_TRUTH_PATH}")
        return None
    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def map_ground_truth(raw_gt: Dict, paper_name: str) -> Dict[str, List[Dict]]:
    """
    Map the locked GT JSON schema (§3.2) to the flat per-paper dicts that
    ResultsAnalyzer expects.

    Keys used:
      citations    → marker_in_body, title, year (int)
      abbreviations → abbreviation → text, expansion → full_form
      symbols      → symbol → text, meaning
    """
    paper_id = paper_name.replace(".pdf", "")
    mapped: Dict[str, List[Dict]] = {"citations": [], "abbreviations": [], "symbols": []}

    for c in raw_gt.get("citations", {}).get(paper_id, []):
        mapped["citations"].append({
            "text":  c.get("marker_in_body"),
            "title": c.get("title"),
            "year":  int(c["year"]) if c.get("year") is not None else None,
        })

    for a in raw_gt.get("abbreviations", {}).get(paper_id, []):
        mapped["abbreviations"].append({
            "text":      a.get("abbreviation"),
            "full_form": a.get("expansion"),
        })

    for s in raw_gt.get("symbols", {}).get(paper_id, []):
        mapped["symbols"].append({
            "text":    s.get("symbol"),
            "meaning": s.get("meaning"),
        })

    return mapped


def _extract_year_from_str(s: str) -> Optional[int]:
    """
    Parse a trailing year (possibly with a lowercase letter suffix) from a
    'Title (Year)' or 'Title (2020a)' formatted string.
    Returns an int year or None.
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


def map_predictions(raw_preds: Dict) -> Dict[str, List[Dict]]:
    """
    Map main.py output schema to the flat prediction dicts used by ResultsAnalyzer.

    §12.2 fix: extract year from the 'Title (Year)' definition string and pass
    it through as an int field 'year' on each citation prediction so that
    evaluate_citations can compute year exact-match.

    Confidence field is preserved (HIGH or MEDIUM); stage attribution:
    HIGH → Phase 1 (DIE), MEDIUM → Phase 2 (RAG).
    """
    mapped: Dict[str, List[Dict]] = {"citations": [], "abbreviations": [], "symbols": []}

    for c in raw_preds.get("citations", []):
        title = ""
        year: Optional[int] = None
        definition = c.get("definition", "")
        if definition:
            # Format produced by main.py: "Title (Year)" or "Title (2020a)"
            m = re.match(r"^(.*?)(?:\s+\((\d{4}[a-z]?)\))?$", definition)
            if m:
                title = m.group(1).strip()
                if m.group(2):
                    try:
                        year = int(m.group(2)[:4])
                    except (ValueError, TypeError):
                        year = None
            else:
                title = definition

        mapped["citations"].append({
            "text":       c["text"],
            "title":      title,
            "year":       year,           # §12.2: pass year through for year EM
            "confidence": c.get("confidence", "HIGH"),
            "source":     c.get("source", "DIE"),
        })

    for a in raw_preds.get("abbreviations", []):
        mapped["abbreviations"].append({
            "text":       a["text"],
            "full_form":  a.get("definition", ""),
            "confidence": a.get("confidence", "MEDIUM"),
            "source":     a.get("source", "DIE"),
        })

    for s in raw_preds.get("symbols", []):
        mapped["symbols"].append({
            "text":       s["text"],
            "meaning":    s.get("meaning", ""),
            "confidence": s.get("confidence", "MEDIUM"),
            "source":     s.get("source", "DIE"),
        })

    return mapped


def _validate_timing(timing: Dict, paper_name: str) -> None:
    """
    §12.2: Confirm that the timing dict from the annotate() call contains all
    required per-stage breakdown fields needed for Table E. Log a warning for
    any missing field so instrumentation gaps are caught at eval time.
    """
    missing = [f for f in REQUIRED_TIMING_FIELDS if f not in timing]
    if missing:
        print(
            f"    WARNING [{paper_name}]: log['timing'] is missing required field(s): "
            f"{missing}. Table E will have gaps. "
            f"Add timing instrumentation to the pipeline for these stages."
        )


def evaluate_run(mapped_preds: Dict[str, Any], mapped_gt: Dict[str, Any]) -> Dict:
    """Compute all metrics for a single paper run using ResultsAnalyzer."""
    gt_obj = EvaluationDataset()
    gt_obj.data = mapped_gt

    analyzer = ResultsAnalyzer(gt_obj)

    report_metrics = {
        "citations":     analyzer.evaluate_citations(mapped_preds.get("citations", [])),
        "abbreviations": analyzer.evaluate_abbreviations(mapped_preds.get("abbreviations", [])),
        "symbols":       analyzer.evaluate_symbols(mapped_preds.get("symbols", [])),
        "calibration": {
            "abbs_ece": analyzer.evaluate_confidence_calibration(
                mapped_preds.get("abbreviations", []), "abbreviations"
            ),
            "syms_ece": analyzer.evaluate_confidence_calibration(
                mapped_preds.get("symbols", []), "symbols"
            ),
        },
    }

    return report_metrics


def _get_cal_tuples(
    preds: List[Dict],
    gt_list: List[Dict],
    value_field: str,
) -> List:
    """
    Build (term_text, confidence_numeric, is_correct) calibration tuples.

    §12.1 / §12.2 fix: is_correct requires BOTH detection AND Token F1 ≥ 0.5
    against the gold value (expansion / meaning / title). Detection-only
    correctness is insufficient.

    Args:
        preds:       List of prediction dicts (with 'text', 'confidence', value_field)
        gt_list:     List of GT dicts (with 'text', value_field)
        value_field: The dict key for the textual value to compare ('full_form',
                     'meaning', or 'title')
    """
    gt_map = {item["text"]: item.get(value_field, "") for item in gt_list}
    tuples = []
    for p in preds:
        text       = p.get("text", "")
        conf_num   = AnnotationMetrics.confidence_to_numeric(p.get("confidence", "MEDIUM"))
        detected   = text in gt_map
        gold_val   = gt_map.get(text, "")
        pred_val   = p.get(value_field, "")
        token_f1   = AnnotationMetrics.token_f1_score(pred_val, gold_val)
        is_correct = detected and (token_f1 >= 0.5)
        tuples.append((text, conf_num, is_correct))
    return tuples


async def main():
    parser = argparse.ArgumentParser(description="Full Evaluation for GlossVis")
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="List of models to evaluate")
    parser.add_argument("--papers", nargs="+", default=PAPER_LIST,
                        help="List of papers to evaluate")
    args = parser.parse_args()

    raw_gt_data = load_ground_truth()
    if not raw_gt_data:
        return

    all_results = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "models":    args.models,
            "papers":    args.papers,
        },
        "per_model_summary": {},
        "raw_runs": [],
    }

    for model in args.models:
        print(f"\nEvaluating Model: {model}")

        model_accum = {
            "abbs_det_f1":  [], "syms_det_f1":  [], "cits_det_f1":  [],
            "abbs_res_f1":  [], "syms_res_f1":  [], "cits_res_f1":  [],
            "abbs_em":  [], "syms_em":  [], "cits_em":  [],
            "cits_year_em": [],
            "lat_total":    [], "lat_parsing": [],
            "lat_phase1":   [], "lat_phase2":  [], "lat_rendering": [],
            "abbs_cal_data": [], "syms_cal_data": [],
            "phase1_abbs": [], "phase2_abbs": [],
            "phase1_syms": [], "phase2_syms": [],
            "phase1_cits": [], "phase2_cits": [],
            "ilv_rejections": [],
        }

        for paper_name in args.papers:
            pdf_path = PAPERS_DIR / paper_name
            if not pdf_path.exists():
                print(f"  Skipping {paper_name} — PDF not found")
                continue

            print(f"  Processing {paper_name}...")

            try:
                out_path, processed, log = await annotate(
                    str(pdf_path),
                    use_local_llm=True,
                    model=model,
                    find_references=True,
                    find_abbreviation=True,
                    find_symbols=True,
                )

                timing = log.get("timing", {})
                _validate_timing(timing, paper_name)

                resolved_json_path = log.get("resolved_json_path")
                if resolved_json_path and Path(resolved_json_path).exists():
                    with open(resolved_json_path, "r", encoding="utf-8") as f:
                        raw_predictions = json.load(f)
                else:
                    json_path = Path(out_path).with_suffix(".json")
                    with open(json_path, "r", encoding="utf-8") as f:
                        raw_predictions = json.load(f)

                mapped_preds = map_predictions(raw_predictions)
                mapped_gt    = map_ground_truth(raw_gt_data, paper_name)

                run_metrics = evaluate_run(mapped_preds, mapped_gt)
                run_metrics["latency"] = timing
                run_metrics["model"]   = model
                run_metrics["paper"]   = paper_name

                ilv_rejections = log.get("ilv_rejections", None)
                if ilv_rejections is None:
                    print(
                        f"    WARNING [{paper_name}]: log['ilv_rejections'] not present. "
                        f"Add an ILV rejection counter to the abbreviation Phase 2 pipeline "
                        f"(§12.2). ILV Rejection Rate (§5.2) cannot be computed without it."
                    )
                    ilv_rejections = 0
                run_metrics["ilv_rejections"] = ilv_rejections

                all_results["raw_runs"].append(run_metrics)

                model_accum["cits_det_f1"].append(run_metrics["citations"]["detection"]["f1"])
                model_accum["abbs_det_f1"].append(run_metrics["abbreviations"]["detection"]["f1"])
                model_accum["syms_det_f1"].append(run_metrics["symbols"]["detection"]["f1"])

                model_accum["cits_res_f1"].append(run_metrics["citations"]["resolution"]["token_f1"])
                model_accum["abbs_res_f1"].append(run_metrics["abbreviations"]["resolution"]["token_f1"])
                model_accum["syms_res_f1"].append(run_metrics["symbols"]["resolution"]["token_f1"])

                model_accum["cits_em"].append(run_metrics["citations"]["resolution"]["exact_match"])
                model_accum["abbs_em"].append(run_metrics["abbreviations"]["resolution"]["exact_match"])
                model_accum["syms_em"].append(run_metrics["symbols"]["resolution"]["exact_match"])

                model_accum["cits_year_em"].append(
                    run_metrics["citations"]["resolution"]["year_exact_match"]
                )

                model_accum["lat_total"].append(timing.get("total_seconds", 0))
                model_accum["lat_parsing"].append(timing.get("parsing_seconds", 0))
                model_accum["lat_phase1"].append(timing.get("phase1_seconds", 0))
                model_accum["lat_phase2"].append(timing.get("phase2_seconds", 0))
                model_accum["lat_rendering"].append(timing.get("rendering_seconds", 0))
\
                model_accum["ilv_rejections"].append(ilv_rejections)

                def _count_by_phase(pred_list: List[Dict]):
                    s1 = sum(1 for p in pred_list if p.get("source", "DIE") == "DIE")
                    s2 = sum(1 for p in pred_list if p.get("source", "DIE") == "RAG")
                    return s1, s2

                s1_a, s2_a = _count_by_phase(mapped_preds["abbreviations"])
                s1_s, s2_s = _count_by_phase(mapped_preds["symbols"])
                s1_c, s2_c = _count_by_phase(mapped_preds["citations"])

                model_accum["phase1_abbs"].append(s1_a)
                model_accum["phase2_abbs"].append(s2_a)
                model_accum["phase1_syms"].append(s1_s)
                model_accum["phase2_syms"].append(s2_s)
                model_accum["phase1_cits"].append(s1_c)
                model_accum["phase2_cits"].append(s2_c)

                model_accum["abbs_cal_data"].extend(
                    _get_cal_tuples(
                        mapped_preds["abbreviations"],
                        mapped_gt["abbreviations"],
                        "full_form",
                    )
                )
                model_accum["syms_cal_data"].extend(
                    _get_cal_tuples(
                        mapped_preds["symbols"],
                        mapped_gt["symbols"],
                        "meaning",
                    )
                )

                print(
                    f"    Done. Det-F1(C/A/S): "
                    f"{run_metrics['citations']['detection']['f1']:.2f}/"
                    f"{run_metrics['abbreviations']['detection']['f1']:.2f}/"
                    f"{run_metrics['symbols']['detection']['f1']:.2f}"
                    f" | Res-F1(C/A/S): "
                    f"{run_metrics['citations']['resolution']['token_f1']:.2f}/"
                    f"{run_metrics['abbreviations']['resolution']['token_f1']:.2f}/"
                    f"{run_metrics['symbols']['resolution']['token_f1']:.2f}"
                    f" | YearEM: {run_metrics['citations']['resolution']['year_exact_match']:.2f}"
                    f" | ILV-rej: {ilv_rejections}"
                    f" | Time: {timing.get('total_seconds', 0):.1f}s"
                )

            except Exception as e:
                print(f"    FAILED: {paper_name}: {e}")

        if model_accum["lat_total"]:
            n = len(model_accum["lat_total"])

            def _avg(lst):
                return sum(lst) / len(lst) if lst else 0.0

            all_results["per_model_summary"][model] = {
                "avg_detection_f1": {
                    "citations":     _avg(model_accum["cits_det_f1"]),
                    "abbreviations": _avg(model_accum["abbs_det_f1"]),
                    "symbols":       _avg(model_accum["syms_det_f1"]),
                },
                "avg_resolution_f1": {
                    "citations":     _avg(model_accum["cits_res_f1"]),
                    "abbreviations": _avg(model_accum["abbs_res_f1"]),
                    "symbols":       _avg(model_accum["syms_res_f1"]),
                },
                "avg_exact_match": {
                    "citations":     _avg(model_accum["cits_em"]),
                    "abbreviations": _avg(model_accum["abbs_em"]),
                    "symbols":       _avg(model_accum["syms_em"]),
                },
                "avg_year_exact_match": {
                    "citations": _avg(model_accum["cits_year_em"]),
                },
                "latency_breakdown_avg": {
                    "total":      _avg(model_accum["lat_total"]),
                    "parsing":    _avg(model_accum["lat_parsing"]),
                    "phase1":     _avg(model_accum["lat_phase1"]),
                    "phase2":     _avg(model_accum["lat_phase2"]),
                    "rendering":  _avg(model_accum["lat_rendering"]),
                },
                # Table B: stage attribution totals (§12.2)
                "phase_attribution": {
                    "abbreviations": {
                        "phase1_total": sum(model_accum["phase1_abbs"]),
                        "phase2_total": sum(model_accum["phase2_abbs"]),
                    },
                    "symbols": {
                        "phase1_total": sum(model_accum["phase1_syms"]),
                        "phase2_total": sum(model_accum["phase2_syms"]),
                    },
                    "citations": {
                        "phase1_total": sum(model_accum["phase1_cits"]),
                        "phase2_total": sum(model_accum["phase2_cits"]),
                    },
                },
                # §5.2: ILV rejection rate secondary metric
                "ilv_rejections": {
                    "total":   sum(model_accum["ilv_rejections"]),
                    "per_paper_avg": _avg(model_accum["ilv_rejections"]),
                },
                # Table C: calibration
                "calibration": {
                    "abbs_ece": AnnotationMetrics.expected_calibration_error(
                        model_accum["abbs_cal_data"]
                    ),
                    "syms_ece": AnnotationMetrics.expected_calibration_error(
                        model_accum["syms_cal_data"]
                    ),
                },
            }

    # Save final results
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nFinal evaluation results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())