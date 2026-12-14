import tempfile
import unittest
from pathlib import Path

from src.detector import (
    analyze_logs,
    evaluate_against_labels,
    extract_features,
    parse_logs_with_stats,
    shannon_entropy,
    summarize_suspicious_ips,
)
from src.generator import generate_logs


class TestDetectorPipeline(unittest.TestCase):
    def test_shannon_entropy(self) -> None:
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertEqual(shannon_entropy("aaaa"), 0.0)
        self.assertGreater(
            shannon_entropy("/items?id=1%20UNION%20SELECT%20username,password%20FROM%20users--"),
            shannon_entropy("/about"),
        )

    def test_parse_logs_handles_spaces_bytes_and_malformed_lines(self) -> None:
        raw_lines = [
            b'192.168.1.10 - - [14/Dec/2026:10:00:01 +0000] "GET /products/42 HTTP/1.1" 200 5120 "-" "Mozilla/5.0"\n',
            b'45.33.32.156 - - [14/Dec/2026:10:00:02 +0000] "GET /login?user=admin\' OR \'1\'=\'1-- HTTP/1.1" 403 153 "-" "sqlmap/1.7"\n',
            b"not a valid log line\n",
            b"\n",
        ]
        df, stats = parse_logs_with_stats(raw_lines)
        self.assertEqual(len(df), 2)
        self.assertEqual(stats, {"total_lines": 3, "parsed_lines": 2, "skipped_lines": 1})
        self.assertEqual(df.loc[1, "path"], "/login?user=admin' OR '1'='1--")
        self.assertEqual(df.loc[0, "status"], 200)

    def test_feature_extraction_signals(self) -> None:
        lines = [
            '192.168.1.10 - - [14/Dec/2026:10:00:01 +0000] "GET / HTTP/1.1" 200 6200 "-" "Mozilla/5.0"',
            '192.168.1.11 - - [14/Dec/2026:10:00:02 +0000] "GET /favicon.ico HTTP/1.1" 404 153 "-" "Mozilla/5.0"',
            '192.168.1.12 - - [14/Dec/2026:10:00:03 +0000] "GET /favicon.ico HTTP/1.1" 404 153 "-" "Mozilla/5.0"',
            '45.33.32.156 - - [14/Dec/2026:10:00:04 +0000] "GET /download?file=../../../../etc/passwd HTTP/1.1" 400 157 "-" "Nikto/2.1.6"',
        ]
        df, _ = parse_logs_with_stats(lines)
        feats = extract_features(df)
        self.assertEqual(feats.loc[0, "url_length_excess"], 0)
        self.assertEqual(feats.loc[3, "has_traversal"], 1)
        self.assertGreater(feats.loc[3, "error_path_rarity"], feats.loc[1, "error_path_rarity"])

    def test_end_to_end_detection_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "test.log"
            labels_path = Path(tmpdir) / "test.labels.csv"
            count = generate_logs(
                output_file=log_path,
                num_lines=1000,
                attack_ratio=0.05,
                labels_file=labels_path,
                seed=42,
            )
            self.assertEqual(count, 1000)

            results = analyze_logs(log_path, contamination=0.05)
            metrics = evaluate_against_labels(results, labels_path)
            self.assertIsNotNone(metrics)
            assert metrics is not None
            self.assertGreaterEqual(metrics["f1"], 0.90)
            self.assertGreaterEqual(metrics["roc_auc"], 0.98)

            ip_summary = summarize_suspicious_ips(results)
            self.assertFalse(ip_summary.empty)
            self.assertNotIn("192.168.1.5", ip_summary["ip"].values)


if __name__ == "__main__":
    unittest.main()
