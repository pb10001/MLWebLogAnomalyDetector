import argparse
import subprocess
import sys
from pathlib import Path

from src.detector import (
    AUTO_SCORE_THRESHOLD,
    analyze_logs,
    evaluate_against_labels,
    summarize_suspicious_ips,
)
from src.generator import DEFAULT_LABELS_FILE, DEFAULT_OUTPUT_FILE, generate_logs

DASHBOARD_PATH = Path(__file__).resolve().parent / "src" / "dashboard.py"

EXPORT_COLUMNS = [
    "severity",
    "timestamp",
    "ip",
    "method",
    "path",
    "status",
    "anomaly_score",
    "request_score",
    "ip_score",
    "detection_layer",
    "reason",
    "ua",
]


def cmd_generate(args: argparse.Namespace) -> None:
    """Generate a synthetic Combined Log Format dataset."""
    labels_file = None if args.no_labels else args.labels
    count = generate_logs(
        output_file=args.output,
        num_lines=args.lines,
        attack_ratio=args.ratio,
        labels_file=labels_file,
        seed=args.seed,
    )
    msg = f"Generated {count:,} log entries in {args.output}"
    if labels_file:
        msg += f" (labels: {labels_file})"
    print(msg)


def cmd_detect(args: argparse.Namespace) -> None:
    """Run anomaly detection on a log file and display or export results."""
    if not args.logfile.exists():
        print(f"Error: log file not found: {args.logfile}", file=sys.stderr)
        sys.exit(1)

    contamination: float | str = "auto" if args.auto else args.contamination
    results = analyze_logs(
        args.logfile,
        contamination=contamination,
        score_threshold=args.threshold,
    )

    if results.empty:
        print(f"No valid Combined Log Format lines found in {args.logfile}.", file=sys.stderr)
        sys.exit(1)

    parse_stats = results.attrs.get("parse_stats", {})
    threshold = results.attrs.get("threshold", args.threshold)
    anomalies = results[results["is_anomaly"]].sort_values("anomaly_score", ascending=False)

    print(
        f"File: {args.logfile} | "
        f"Parsed: {parse_stats.get('parsed_lines', len(results)):,}/"
        f"{parse_stats.get('total_lines', len(results)):,} | "
        f"Flagged: {len(anomalies):,} ({len(anomalies) / len(results) * 100:.1f}%) | "
        f"Threshold: {threshold:.4f}"
    )

    if anomalies.empty:
        print("\nNo anomalies detected at the current threshold.")
        return

    print(f"\nTop {min(args.top, len(anomalies))} flagged requests:")
    display_cols = [
        "severity",
        "ip",
        "method",
        "path",
        "status",
        "anomaly_score",
        "detection_layer",
        "reason",
    ]
    print(anomalies[display_cols].head(args.top).to_string(index=False))

    ip_summary = summarize_suspicious_ips(results)
    if not ip_summary.empty:
        print("\nSuspicious source IPs:")
        ip_cols = [
            "ip",
            "max_severity",
            "flagged_requests",
            "total_requests",
            "error_rate",
            "max_score",
            "top_reasons",
        ]
        print(ip_summary[ip_cols].to_string(index=False))

    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        suffix = args.export.suffix.lower()
        if suffix == ".csv":
            anomalies[EXPORT_COLUMNS].to_csv(args.export, index=False)
        elif suffix == ".json":
            anomalies[EXPORT_COLUMNS].to_json(
                args.export, orient="records", date_format="iso", indent=2
            )
        else:
            print(
                f"Error: unsupported export format '{suffix}'. Use .csv or .json.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"\nExported {len(anomalies):,} flagged alerts to {args.export}")


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate detection accuracy against a ground-truth labels CSV."""
    if not args.logfile.exists():
        print(f"Error: log file not found: {args.logfile}", file=sys.stderr)
        sys.exit(1)
    if not args.labels.exists():
        print(f"Error: labels file not found: {args.labels}", file=sys.stderr)
        sys.exit(1)

    contamination: float | str = "auto" if args.auto else args.contamination
    results = analyze_logs(
        args.logfile,
        contamination=contamination,
        score_threshold=args.threshold,
    )
    metrics = evaluate_against_labels(results, args.labels)
    if not metrics:
        print(
            "Error: could not evaluate (row count mismatch or missing 'label' column).",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Evaluation on {args.logfile} (labels: {args.labels}):")
    print(f"  Flagged:   {int(results['is_anomaly'].sum()):,} / {len(results):,}")
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall:    {metrics['recall']:.3f}")
    print(f"  F1-score:  {metrics['f1']:.3f}")
    if "roc_auc" in metrics:
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")


def cmd_ui(args: argparse.Namespace) -> None:
    """Launch the interactive Streamlit dashboard."""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(DASHBOARD_PATH),
        "--server.port",
        str(args.port),
    ]
    if args.headless:
        cmd.extend(["--server.headless", "true"])

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-log-detector",
        description="Unsupervised ML Web Log Anomaly Detector CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_gen = subparsers.add_parser("generate", help="Generate synthetic web access logs")
    p_gen.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    p_gen.add_argument("-n", "--lines", type=int, default=1000, help="Number of log lines")
    p_gen.add_argument("-r", "--ratio", type=float, default=0.05, help="Attack traffic ratio")
    p_gen.add_argument("--labels", type=Path, default=DEFAULT_LABELS_FILE)
    p_gen.add_argument("--no-labels", action="store_true", help="Skip writing ground-truth CSV")
    p_gen.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    p_gen.set_defaults(func=cmd_generate)

    p_det = subparsers.add_parser("detect", help="Analyze an access log for anomalies")
    p_det.add_argument("logfile", type=Path, nargs="?", default=DEFAULT_OUTPUT_FILE)
    p_det.add_argument("-c", "--contamination", type=float, default=0.05)
    p_det.add_argument(
        "--auto",
        action="store_true",
        help="Use score threshold instead of contamination quantile",
    )
    p_det.add_argument("--threshold", type=float, default=AUTO_SCORE_THRESHOLD)
    p_det.add_argument("--top", type=int, default=15, help="Number of top alerts to display")
    p_det.add_argument("--export", type=Path, default=None, help="Export alerts (.csv or .json)")
    p_det.set_defaults(func=cmd_detect)

    p_eval = subparsers.add_parser("eval", help="Evaluate detector against ground-truth labels")
    p_eval.add_argument("logfile", type=Path, nargs="?", default=DEFAULT_OUTPUT_FILE)
    p_eval.add_argument("--labels", type=Path, default=DEFAULT_LABELS_FILE)
    p_eval.add_argument("-c", "--contamination", type=float, default=0.05)
    p_eval.add_argument("--auto", action="store_true")
    p_eval.add_argument("--threshold", type=float, default=AUTO_SCORE_THRESHOLD)
    p_eval.set_defaults(func=cmd_eval)

    p_ui = subparsers.add_parser("ui", help="Launch the Streamlit triage dashboard")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--headless", action="store_true", help="Run without opening a browser tab")
    p_ui.set_defaults(func=cmd_ui)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
