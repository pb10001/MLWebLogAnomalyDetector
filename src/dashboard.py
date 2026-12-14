import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.detector import (
    AUTO_SCORE_THRESHOLD,
    analyze_logs,
    evaluate_against_labels,
    summarize_suspicious_ips,
)
from src.generator import DEFAULT_LABELS_FILE, DEFAULT_OUTPUT_FILE, generate_logs

DEFAULT_LOG_PATH = ROOT_DIR / DEFAULT_OUTPUT_FILE
DEFAULT_LABELS_PATH = ROOT_DIR / DEFAULT_LABELS_FILE

CLASS_COLORS = alt.Scale(
    domain=["Normal", "Anomaly"],
    range=["#4C78A8", "#E45756"],
)

st.set_page_config(
    page_title="ML Web Log Anomaly Detector",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def run_analysis(
    raw_bytes: bytes,
    contamination: float | str,
    score_threshold: float,
) -> tuple[pd.DataFrame, float, dict[str, int]]:
    lines = raw_bytes.splitlines()
    df = analyze_logs(
        lines,
        contamination=contamination,
        score_threshold=score_threshold,
    )
    threshold = float(df.attrs.get("threshold", score_threshold))
    parse_stats = dict(df.attrs.get("parse_stats", {}))
    return df, threshold, parse_stats


def load_log_bytes(uploaded_file) -> tuple[bytes | None, str, bool]:
    if uploaded_file is not None:
        return uploaded_file.getvalue(), uploaded_file.name, False

    if not DEFAULT_LOG_PATH.exists():
        generate_logs(DEFAULT_LOG_PATH, labels_file=DEFAULT_LABELS_PATH)

    if DEFAULT_LOG_PATH.exists():
        return DEFAULT_LOG_PATH.read_bytes(), DEFAULT_LOG_PATH.name, True

    return None, "", False


def build_score_histogram(df: pd.DataFrame, threshold: float) -> alt.LayerChart | alt.FacetChart:
    chart_df = df[["anomaly_score", "is_anomaly"]].copy()
    chart_df["Classification"] = chart_df["is_anomaly"].map({True: "Anomaly", False: "Normal"})

    bars = (
        alt.Chart(chart_df)
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X("anomaly_score:Q", bin=alt.Bin(maxbins=40), title="Anomaly Score"),
            y=alt.Y("count():Q", title="Request Count"),
            color=alt.Color("Classification:N", scale=CLASS_COLORS),
            tooltip=["Classification:N", "count():Q"],
        )
    )

    rule_df = pd.DataFrame({"threshold": [threshold]})
    rule = (
        alt.Chart(rule_df)
        .mark_rule(color="#F58518", strokeDash=[5, 4], strokeWidth=2)
        .encode(
            x="threshold:Q",
            tooltip=[alt.Tooltip("threshold:Q", title="Decision Threshold", format=".4f")],
        )
    )

    return alt.layer(bars, rule).properties(height=300)


def build_timeline_chart(df: pd.DataFrame) -> alt.Chart | None:
    valid = df.dropna(subset=["timestamp"]).copy()
    if valid.empty:
        return None

    valid["Classification"] = valid["is_anomaly"].map({True: "Anomaly", False: "Normal"})
    span_seconds = (valid["timestamp"].max() - valid["timestamp"].min()).total_seconds()
    freq = "5min" if span_seconds > 7200 else "1min"
    valid["bucket"] = valid["timestamp"].dt.floor(freq)

    grouped = (
        valid.groupby(["bucket", "Classification"])
        .size()
        .reset_index(name="requests")
    )

    return (
        alt.Chart(grouped)
        .mark_area(opacity=0.75)
        .encode(
            x=alt.X("bucket:T", title="Time (UTC)"),
            y=alt.Y("requests:Q", title="Requests per Interval", stack=True),
            color=alt.Color("Classification:N", scale=CLASS_COLORS),
            tooltip=[
                alt.Tooltip("bucket:T", title="Window"),
                "Classification:N",
                alt.Tooltip("requests:Q", title="Requests"),
            ],
        )
        .properties(height=300)
    )


def build_two_layer_scatter(df: pd.DataFrame, threshold: float) -> alt.LayerChart | alt.FacetChart:
    sample_df = df if len(df) <= 2500 else pd.concat(
        [
            df[df["is_anomaly"]],
            df[~df["is_anomaly"]].sample(n=max(1, 2500 - int(df["is_anomaly"].sum())), random_state=42),
        ]
    )
    plot_df = sample_df[
        ["request_score", "ip_score", "is_anomaly", "ip", "method", "path", "status", "reason"]
    ].copy()
    plot_df["Classification"] = plot_df["is_anomaly"].map({True: "Anomaly", False: "Normal"})

    points = (
        alt.Chart(plot_df)
        .mark_circle(size=55, opacity=0.7)
        .encode(
            x=alt.X("request_score:Q", title="Layer 1: Request Score", scale=alt.Scale(zero=False)),
            y=alt.Y("ip_score:Q", title="Layer 2: IP Behavior Score", scale=alt.Scale(zero=False)),
            color=alt.Color("Classification:N", scale=CLASS_COLORS),
            tooltip=[
                "ip:N",
                "method:N",
                "path:N",
                "status:Q",
                alt.Tooltip("request_score:Q", format=".3f"),
                alt.Tooltip("ip_score:Q", format=".3f"),
                "reason:N",
            ],
        )
    )

    vline = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#F58518", strokeDash=[4, 4], opacity=0.7
    ).encode(x="t:Q")
    hline = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#F58518", strokeDash=[4, 4], opacity=0.7
    ).encode(y="t:Q")

    return alt.layer(points, vline, hline).properties(height=320).interactive()


def build_status_chart(df: pd.DataFrame) -> alt.Chart:
    status_df = df[["status", "is_anomaly"]].copy()
    status_df["status_str"] = status_df["status"].astype(str)
    status_df["Classification"] = status_df["is_anomaly"].map({True: "Anomaly", False: "Normal"})

    return (
        alt.Chart(status_df)
        .mark_bar()
        .encode(
            x=alt.X("status_str:N", title="HTTP Status Code", sort="x"),
            y=alt.Y("count():Q", title="Request Count"),
            color=alt.Color("Classification:N", scale=CLASS_COLORS),
            tooltip=["status_str:N", "Classification:N", "count():Q"],
        )
        .properties(height=280)
    )


def main() -> None:
    st.title("ML Web Log Anomaly Detector")
    st.caption(
        "Unsupervised two-layer Isolation Forest (request-level + IP-level) for HTTP access log triage."
    )

    with st.sidebar:
        st.header("Log Source & Sensitivity")
        uploaded_file = st.file_uploader(
            "Upload Nginx/Apache access log",
            type=["log", "txt"],
            help="Supports Combined Log Format. Leave empty to inspect data/sample_access.log.",
        )

        threshold_mode = st.radio(
            "Detection Mode",
            options=["Manual contamination", "Auto score threshold"],
            index=0,
        )

        if threshold_mode == "Manual contamination":
            contamination: float | str = st.slider(
                "Expected anomaly rate (contamination)",
                min_value=0.01,
                max_value=0.20,
                value=0.05,
                step=0.01,
                format="%.2f",
            )
            score_threshold = AUTO_SCORE_THRESHOLD
        else:
            contamination = "auto"
            score_threshold = st.slider(
                "Anomaly score cutoff",
                min_value=0.55,
                max_value=0.85,
                value=AUTO_SCORE_THRESHOLD,
                step=0.01,
                format="%.2f",
            )

        st.divider()
        with st.expander("Synthetic Log Generator", expanded=False):
            gen_lines = st.slider("Log lines", min_value=200, max_value=5000, value=1000, step=200)
            gen_ratio = st.slider(
                "Attack ratio", min_value=0.00, max_value=0.15, value=0.05, step=0.01, format="%.2f"
            )
            use_seed = st.checkbox("Fixed seed (reproducible)", value=False)
            gen_seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=42)) if use_seed else None

            if st.button("Generate sample_access.log", width="stretch"):
                generate_logs(
                    DEFAULT_LOG_PATH,
                    num_lines=gen_lines,
                    attack_ratio=gen_ratio,
                    labels_file=DEFAULT_LABELS_PATH,
                    seed=gen_seed,
                )
                st.cache_data.clear()
                st.rerun()

    raw_bytes, source_name, is_sample_log = load_log_bytes(uploaded_file)
    if not raw_bytes:
        st.error("No log file available to analyze.")
        return

    with st.spinner(f"Analyzing {source_name}..."):
        df, threshold, parse_stats = run_analysis(raw_bytes, contamination, score_threshold)

    if df.empty:
        st.warning("No valid Combined Log Format lines were found in the selected file.")
        return

    skipped = parse_stats.get("skipped_lines", 0)
    if skipped > 0:
        st.sidebar.warning(f"Skipped {skipped:,} unparseable line(s).")
    else:
        st.sidebar.success(f"Parsed {len(df):,} lines from `{source_name}`.")

    anomalies = df[df["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    total_requests = len(df)
    anomaly_count = len(anomalies)
    anomaly_pct = (anomaly_count / total_requests) * 100
    high_crit_count = int(anomalies["severity"].isin(["Critical", "High"]).sum())
    suspicious_ips = int(anomalies["ip"].nunique())
    error_rate_pct = float(df["is_error_status"].mean() * 100)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Requests", f"{total_requests:,}")
    k2.metric("Anomalies Detected", f"{anomaly_count:,}", f"{anomaly_pct:.1f}% of traffic")
    k3.metric("Critical / High", f"{high_crit_count:,}")
    k4.metric("Suspicious IPs", f"{suspicious_ips:,}")
    k5.metric("Overall HTTP Errors", f"{error_rate_pct:.1f}%")

    tab_overview, tab_alerts, tab_ips, tab_diagnostics = st.tabs(
        ["Overview", "Alert Triage", "Threat Actors (IPs)", "Model Diagnostics"]
    )

    with tab_overview:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Anomaly Score Distribution")
            st.altair_chart(build_score_histogram(df, threshold), width="stretch")
        with c2:
            st.subheader("Traffic & Anomalies Over Time")
            timeline = build_timeline_chart(df)
            if timeline is not None:
                st.altair_chart(timeline, width="stretch")
            else:
                st.info("Timestamps unavailable for timeline chart.")

        st.subheader("Two-Layer Detection Space (Request Score vs. IP Score)")
        st.caption(
            "Top-left: volumetric/behavioral IP attacks (e.g. brute-force). "
            "Bottom-right: single-request payload attacks. Top-right: combined signals."
        )
        st.altair_chart(build_two_layer_scatter(df, threshold), width="stretch")

    with tab_alerts:
        st.subheader(f"Flagged Requests ({source_name})")
        f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
        search_query = f1.text_input(
            "Search IP, path, reason, or User-Agent",
            placeholder="e.g. 45.33.32.156, UNION, brute-force...",
        )
        severity_options = ["Critical", "High", "Medium"]
        selected_severities = f2.multiselect("Severity", severity_options, default=severity_options)
        layer_options = ["Request + IP", "Request", "IP Behavior"]
        selected_layers = f3.multiselect("Layer", layer_options, default=layer_options)
        method_options = sorted(df["method"].unique().tolist())
        selected_methods = f4.multiselect("Method", method_options, default=method_options)

        filtered = anomalies[
            anomalies["severity"].isin(selected_severities)
            & anomalies["detection_layer"].isin(selected_layers)
            & anomalies["method"].isin(selected_methods)
        ]
        if search_query.strip():
            q = search_query.strip().lower()
            mask = (
                filtered["ip"].str.lower().str.contains(q, regex=False)
                | filtered["path"].str.lower().str.contains(q, regex=False)
                | filtered["reason"].str.lower().str.contains(q, regex=False)
                | filtered["ua"].str.lower().str.contains(q, regex=False)
            )
            filtered = filtered[mask]

        display_cols = [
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
        st.caption(f"Showing {len(filtered):,} of {anomaly_count:,} flagged requests.")
        st.dataframe(
            filtered[display_cols],
            hide_index=True,
            width="stretch",
            column_config={
                "severity": "Severity",
                "anomaly_score": st.column_config.NumberColumn("Score", format="%.4f"),
                "request_score": st.column_config.NumberColumn("Req Score", format="%.4f"),
                "ip_score": st.column_config.NumberColumn("IP Score", format="%.4f"),
                "detection_layer": "Layer",
            },
        )

        if not filtered.empty:
            exp1, exp2, _ = st.columns([1, 1, 4])
            exp1.download_button(
                label="Export CSV",
                data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="flagged_anomalies.csv",
                mime="text/csv",
                width="stretch",
            )
            exp2.download_button(
                label="Export JSON",
                data=filtered[display_cols].to_json(orient="records", date_format="iso", indent=2).encode("utf-8"),
                file_name="flagged_anomalies.json",
                mime="application/json",
                width="stretch",
            )

    with tab_ips:
        st.subheader("Suspicious Source IP Summary")
        ip_summary = summarize_suspicious_ips(df)
        if ip_summary.empty:
            st.info("No suspicious IPs flagged at the current threshold.")
        else:
            st.dataframe(
                ip_summary,
                hide_index=True,
                width="stretch",
                column_config={
                    "ip": "Source IP",
                    "max_severity": "Max Severity",
                    "flagged_requests": "Flagged",
                    "total_requests": "Total Reqs",
                    "error_rate": st.column_config.NumberColumn("Error Rate", format="%.1f%%"),
                    "post_ratio": st.column_config.NumberColumn("POST Ratio", format="%.1f%%"),
                    "max_score": st.column_config.NumberColumn("Max Score", format="%.4f"),
                    "top_reasons": "Top Signals",
                },
            )

            st.divider()
            st.subheader("IP Activity Inspector")
            selected_ip = st.selectbox(
                "Select a suspicious IP to inspect its full request history",
                options=ip_summary["ip"].tolist(),
            )
            if selected_ip is not None:
                ip_events = df[df["ip"] == selected_ip].sort_values("timestamp")
                ic1, ic2, ic3 = st.columns(3)
                ic1.metric("Requests from IP", len(ip_events))
                ic2.metric("Unique Paths", ip_events["path"].nunique())
                ic3.metric("Distinct User-Agents", ip_events["ua"].nunique())

                st.dataframe(
                    ip_events[
                        ["timestamp", "is_anomaly", "severity", "method", "path", "status", "anomaly_score", "reason", "ua"]
                    ],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "is_anomaly": "Flagged",
                        "anomaly_score": st.column_config.NumberColumn("Score", format="%.4f"),
                    },
                )

    with tab_diagnostics:
        d1, d2 = st.columns(2)
        with d1:
            st.subheader("HTTP Status Breakdown")
            st.altair_chart(build_status_chart(df), width="stretch")

        with d2:
            st.subheader("Feature Averages (Normal vs. Anomaly)")
            diag_cols = [
                "url_length",
                "url_entropy",
                "special_chars",
                "encoded_chars",
                "has_traversal",
                "error_path_rarity",
                "ip_error_rate",
                "ip_post_ratio",
            ]
            grouped_feats = (
                df.assign(Class=df["is_anomaly"].map({False: "Normal", True: "Anomaly"}))
                .groupby("Class")[diag_cols]
                .mean()
                .round(3)
                .T
            )
            st.dataframe(grouped_feats, width="stretch")

        if is_sample_log:
            metrics = evaluate_against_labels(df, DEFAULT_LABELS_PATH)
            if metrics:
                st.divider()
                st.subheader("Benchmark Against Ground-Truth Labels")
                st.caption(f"Evaluated using `{DEFAULT_LABELS_PATH.name}` (synthetic dataset only).")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Precision", f"{metrics['precision']:.3f}")
                m2.metric("Recall", f"{metrics['recall']:.3f}")
                m3.metric("F1-Score", f"{metrics['f1']:.3f}")
                if "roc_auc" in metrics:
                    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
