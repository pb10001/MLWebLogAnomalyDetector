import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

LOG_PATTERN = re.compile(
    r'^(?P<ip>\S+) \S+ \S+ '
    r'\[(?P<timestamp>[^\]]+)\] '
    r'"(?P<method>\S+) (?P<path>.+?) HTTP/\S+" '
    r'(?P<status>\d{3}) (?P<size>\d+|-) '
    r'"(?P<referer>[^"]*)" '
    r'"(?P<ua>[^"]*)"$'
)

SPECIAL_CHARS = set("';\"<>%|")
ENCODED_PATTERN = re.compile(r"%[0-9a-fA-F]{2}")
NUMERIC_SEGMENT_PATTERN = re.compile(r"/\d+(?=/|$)")
TRAVERSAL_INDICATORS = ("..", "/.env", "/.git")

REQUEST_FEATURE_COLUMNS = [
    "url_length_excess",
    "url_entropy_excess",
    "special_chars",
    "encoded_chars",
    "has_traversal",
    "error_path_rarity",
]

IP_FEATURE_COLUMNS = [
    "ip_error_rate",
    "ip_error_count_log",
    "ip_post_ratio",
    "ip_avg_special",
    "ip_max_entropy_excess",
    "ip_error_burst_rate",
]

AUTO_SCORE_THRESHOLD = 0.70
SEVERITY_CRITICAL_SCORE = 0.80
SEVERITY_HIGH_SCORE = 0.73


LogSource = str | Path | Iterable[str | bytes]


def parse_logs_with_stats(
    source: LogSource,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse Combined Log Format lines into a DataFrame and return line parse counts."""
    if isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    else:
        lines = list(source)

    records = []
    non_empty_lines = 0
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        stripped = line.strip()
        if not stripped:
            continue
        non_empty_lines += 1
        match = LOG_PATTERN.match(stripped)
        if match:
            records.append(match.groupdict())

    stats = {
        "total_lines": non_empty_lines,
        "parsed_lines": len(records),
        "skipped_lines": non_empty_lines - len(records),
    }

    if not records:
        empty_df = pd.DataFrame(
            columns=["ip", "timestamp", "method", "path", "status", "size", "referer", "ua"]
        )
        empty_df.attrs["parse_stats"] = stats
        return empty_df, stats

    df = pd.DataFrame(records)
    df["status"] = df["status"].astype(int)
    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0).astype(int)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], format="%d/%b/%Y:%H:%M:%S %z", errors="coerce"
    )
    df.attrs["parse_stats"] = stats
    return df, stats


def parse_logs(source: LogSource) -> pd.DataFrame:
    """Parse Nginx/Apache Combined Log Format lines into a DataFrame."""
    df, _ = parse_logs_with_stats(source)
    return df


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _normalize_path(path: str) -> str:
    """Strip query parameters and collapse numeric IDs to group equivalent endpoints."""
    base = path.split("?", 1)[0]
    return NUMERIC_SEGMENT_PATTERN.sub("/{id}", base)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract lexical, endpoint, and per-IP behavioral features."""
    features = df.copy()
    features.attrs = dict(df.attrs)

    if features.empty:
        for col in REQUEST_FEATURE_COLUMNS + [
            "url_length",
            "url_entropy",
            "is_error_status",
            "is_post",
            "ip_request_count",
            "ip_error_rate",
            "ip_post_ratio",
        ]:
            features[col] = pd.Series(dtype=float)
        return features

    paths = features["path"].astype(str)
    features["url_length"] = paths.str.len()
    features["url_entropy"] = paths.apply(shannon_entropy)
    features["special_chars"] = paths.apply(lambda p: sum(ch in SPECIAL_CHARS for ch in p))
    features["encoded_chars"] = paths.apply(lambda p: len(ENCODED_PATTERN.findall(p)))
    features["has_traversal"] = paths.apply(
        lambda p: int(any(ind in p.lower() for ind in TRAVERSAL_INDICATORS))
    )
    features["is_error_status"] = (features["status"] >= 400).astype(int)
    features["is_post"] = (features["method"].str.upper() == "POST").astype(int)

    # One-sided excess above median prevents short benign routes (e.g. '/') from scoring as outliers
    features["url_length_excess"] = (
        features["url_length"] - features["url_length"].median()
    ).clip(lower=0)
    features["url_entropy_excess"] = (
        features["url_entropy"] - features["url_entropy"].median()
    ).clip(lower=0)

    # Distinguish common benign errors (e.g. /favicon.ico across many IPs) from rare recon probes
    path_templates = paths.apply(_normalize_path)
    path_unique_ips = features.groupby(path_templates)["ip"].transform("nunique")
    features["error_path_rarity"] = features["is_error_status"] / path_unique_ips

    features["ip_request_count"] = features.groupby("ip")["ip"].transform("count")
    features["ip_error_rate"] = features.groupby("ip")["is_error_status"].transform("mean")
    features["ip_post_ratio"] = features.groupby("ip")["is_post"].transform("mean")
    return features


def _build_ip_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate behavioral features per unique source IP."""
    ip_df = df.groupby("ip").agg(
        ip_error_rate=("is_error_status", "mean"),
        ip_error_count=("is_error_status", "sum"),
        ip_post_ratio=("is_post", "mean"),
        ip_avg_special=("special_chars", "mean"),
        ip_max_entropy_excess=("url_entropy_excess", "max"),
        t_min=("timestamp", "min"),
        t_max=("timestamp", "max"),
    )
    span_minutes = (
        (ip_df["t_max"] - ip_df["t_min"]).dt.total_seconds() / 60.0
    ).fillna(1.0).clip(lower=1.0)
    ip_df["ip_error_burst_rate"] = ip_df["ip_error_count"] / span_minutes
    ip_df["ip_error_count_log"] = np.log1p(ip_df["ip_error_count"])
    return ip_df


def _classify_severity(score: float, is_anomaly: bool) -> str:
    if not is_anomaly:
        return "Normal"
    if score >= SEVERITY_CRITICAL_SCORE:
        return "Critical"
    if score >= SEVERITY_HIGH_SCORE:
        return "High"
    return "Medium"


def _classify_layer(req_score: float, ip_score: float, threshold: float, is_anomaly: bool) -> str:
    if not is_anomaly:
        return "-"
    req_hit = req_score >= threshold
    ip_hit = ip_score >= threshold
    if req_hit and ip_hit:
        return "Request + IP"
    if req_hit:
        return "Request"
    return "IP Behavior"


def _explain_row(row: pd.Series) -> str:
    """Generate a concise human-readable reason for a flagged request."""
    reasons = []
    if row["has_traversal"]:
        reasons.append("path traversal / hidden file")
    if row["special_chars"] > 0 or row["encoded_chars"] > 0:
        reasons.append("injection / encoded payload")
    if row["error_path_rarity"] >= 0.5:
        reasons.append("rare error endpoint")
    if row["ip_score"] >= row["request_score"] and row["ip_error_rate"] >= 0.5:
        if row["ip_post_ratio"] >= 0.5:
            reasons.append("high-error POST burst (possible brute-force)")
        else:
            reasons.append("anomalous IP error rate")
    if not reasons:
        if row["url_length_excess"] > 0 or row["url_entropy_excess"] > 0:
            reasons.append("unusual URL length / entropy")
        else:
            reasons.append("statistical outlier")
    return ", ".join(reasons)


def detect_anomalies(
    df: pd.DataFrame,
    contamination: Union[float, str] = 0.05,
    score_threshold: float = AUTO_SCORE_THRESHOLD,
    n_estimators: int = 150,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run two-layer (request-level + IP-level) Isolation Forest anomaly detection."""
    result = df.copy()
    result.attrs = dict(df.attrs)

    if not all(col in result.columns for col in REQUEST_FEATURE_COLUMNS):
        result = extract_features(result)

    if len(result) < 2:
        result["request_score"] = 0.0
        result["ip_score"] = 0.0
        result["anomaly_score"] = 0.0
        result["is_anomaly"] = False
        result["prediction"] = 1
        result["severity"] = "Normal"
        result["detection_layer"] = "-"
        result["reason"] = ""
        result.attrs["threshold"] = float(score_threshold)
        return result

    # Layer 1: request-level model captures lexical and single-request payload attacks
    req_model = IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        random_state=random_state,
    )
    req_model.fit(result[REQUEST_FEATURE_COLUMNS])
    result["request_score"] = -req_model.score_samples(result[REQUEST_FEATURE_COLUMNS])

    # Layer 2: IP-level model captures volumetric/behavioral bursts without duplicate-row masking
    ip_profiles = _build_ip_profiles(result)
    if len(ip_profiles) >= 2:
        ip_model = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            random_state=random_state,
        )
        ip_model.fit(ip_profiles[IP_FEATURE_COLUMNS])
        ip_scores = pd.Series(
            -ip_model.score_samples(ip_profiles[IP_FEATURE_COLUMNS]),
            index=ip_profiles.index,
        )
        result["ip_score"] = result["ip"].map(ip_scores)
    else:
        result["ip_score"] = 0.0

    result["anomaly_score"] = np.maximum(result["request_score"], result["ip_score"])

    if contamination == "auto":
        threshold = float(score_threshold)
    else:
        threshold = float(np.quantile(result["anomaly_score"], 1.0 - float(contamination)))

    result.attrs["threshold"] = threshold
    result["is_anomaly"] = result["anomaly_score"] >= threshold
    result["prediction"] = np.where(result["is_anomaly"], -1, 1)
    result["severity"] = [
        _classify_severity(s, flag)
        for s, flag in zip(result["anomaly_score"], result["is_anomaly"])
    ]
    result["detection_layer"] = [
        _classify_layer(rs, ips, threshold, flag)
        for rs, ips, flag in zip(result["request_score"], result["ip_score"], result["is_anomaly"])
    ]
    result["reason"] = ""
    flagged_mask = result["is_anomaly"]
    if flagged_mask.any():
        result.loc[flagged_mask, "reason"] = result.loc[flagged_mask].apply(_explain_row, axis=1)
    return result


def summarize_suspicious_ips(df: pd.DataFrame) -> pd.DataFrame:
    """Build an IP-level threat summary table from detection results."""
    flagged = df[df["is_anomaly"]]
    columns = [
        "ip",
        "max_severity",
        "flagged_requests",
        "total_requests",
        "error_rate",
        "post_ratio",
        "max_score",
        "first_seen",
        "last_seen",
        "top_reasons",
    ]
    if flagged.empty:
        return pd.DataFrame(columns=columns)

    severity_rank = {"Critical": 3, "High": 2, "Medium": 1, "Normal": 0}

    def pick_max_severity(series: pd.Series) -> str:
        return max(series, key=lambda val: severity_rank.get(val, 0))

    def top_reason_summary(series: pd.Series) -> str:
        counts = Counter(r for r in series if r)
        return "; ".join(reason for reason, _ in counts.most_common(2))

    summary = (
        flagged.groupby("ip")
        .agg(
            max_severity=("severity", pick_max_severity),
            flagged_requests=("is_anomaly", "count"),
            total_requests=("ip_request_count", "first"),
            error_rate=("ip_error_rate", "first"),
            post_ratio=("ip_post_ratio", "first"),
            max_score=("anomaly_score", "max"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            top_reasons=("reason", top_reason_summary),
        )
        .reset_index()
        .sort_values(["max_score", "flagged_requests"], ascending=False)
    )
    summary["error_rate"] = (summary["error_rate"] * 100).round(1)
    summary["post_ratio"] = (summary["post_ratio"] * 100).round(1)
    summary["max_score"] = summary["max_score"].round(4)
    return summary[columns]


def evaluate_against_labels(results: pd.DataFrame, labels_path: Union[str, Path]) -> dict[str, float] | None:
    """Compute classification metrics when a matching ground-truth CSV exists."""
    path = Path(labels_path)
    if not path.exists() or results.empty:
        return None
    labels = pd.read_csv(path)
    if len(labels) != len(results) or "label" not in labels.columns:
        return None
    y_true = labels["label"].to_numpy()
    y_pred = results["is_anomaly"].astype(int).to_numpy()
    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, results["anomaly_score"].to_numpy()))
    return metrics


def analyze_logs(
    source: LogSource,
    contamination: Union[float, str] = 0.05,
    score_threshold: float = AUTO_SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Run the full parsing, feature extraction, and anomaly detection pipeline."""
    df = parse_logs(source)
    df = extract_features(df)
    return detect_anomalies(df, contamination=contamination, score_threshold=score_threshold)


if __name__ == "__main__":
    sample_log = Path("data/sample_access.log")
    sample_labels = Path("data/sample_access.labels.csv")
    results = analyze_logs(sample_log, contamination=0.05)
    parse_stats = results.attrs.get("parse_stats", {})

    print(
        f"Parsed {parse_stats.get('parsed_lines', len(results))}/"
        f"{parse_stats.get('total_lines', len(results))} lines | "
        f"Flagged anomalies: {int(results['is_anomaly'].sum())} "
        f"(threshold={results.attrs.get('threshold', 0.0):.4f})"
    )

    top_anomalies = (
        results[results["is_anomaly"]].sort_values("anomaly_score", ascending=False).head(15)
    )
    print("\nTop 15 most anomalous requests:")
    print(
        top_anomalies[
            ["severity", "ip", "method", "path", "status", "anomaly_score", "detection_layer", "reason"]
        ].to_string(index=False)
    )

    metrics = evaluate_against_labels(results, sample_labels)
    if metrics:
        print("\nEvaluation against ground truth:")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  F1-score:  {metrics['f1']:.3f}")
        if "roc_auc" in metrics:
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
