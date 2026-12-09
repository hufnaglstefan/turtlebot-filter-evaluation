#!/usr/bin/env python3
"""
Wertet gespeicherte Filter-Laufzeitlogs (Runtime [ms]) im Workspace ~/ros2_ws aus:
  1. Sucht automatisch nach runtime_*.log und runtime_logs.txt (oder nutzt übergebene Pfade).
  2. Parst die Callback-Statistiken (n, mean, median, p99, max) für KF, EKF und PF.
  3. Berechnet die aufsummierte Callback-Rechenzeit (total_cpu_ms = mean_ms * n) sowie
     die relativen Kosten im Vergleich zum linearen Kalman-Filter (vs_KF).
  4. Speichert die Einzeldatensätze in runtime_records.csv und gibt eine Filterübersicht aus.
"""

import csv
import glob
import os
import re
import sys
import numpy as np

# Regex zum Extrahieren der Runtime-Zeilen aus den ROS-2-Node-Logs
LINE_RE = re.compile(
    r"\[(?P<node>kalman_filter_node|ekf_node|particle_filter_node)\]:\s+"
    r"Runtime \[ms\] \(n=(?P<n>\d+)\):\s+"
    r"mean=(?P<mean>[0-9.]+),\s+median=(?P<median>[0-9.]+),\s+"
    r"p99=(?P<p99>[0-9.]+),\s+max=(?P<max>[0-9.]+)"
)
# Erkennt Rosbag-Namen (z. B. bag_circle_q0.051_r0.021) aus Dateiname oder Log-Zeilen
BAG_RE = re.compile(r"\b(bag_[a-zA-Z0-9_.-]+)\b")

# Abbildung der ROS-2-Node-Namen auf kurze Filter-Kürzel
NODE_TO_FILTER = {
    "kalman_filter_node": "kf",
    "ekf_node": "ekf",
    "particle_filter_node": "pf",
}


def default_bag_from_filename(log_path: str) -> str:
    """Leitet einen Standard-Bag-Namen aus dem Log-Dateinamen ab, falls vorhanden."""
    base = os.path.basename(log_path)
    m = BAG_RE.search(base)
    return m.group(1) if m else "unknown"


def parse_logs(log_path: str):
    """
    Liest eine Log-Datei zeilenweise ein, aktualisiert den aktiven Bag-Kontext
    und sammelt alle erkannten Runtime-Messungen als Dictionaries.
    """
    records = []
    current_bag = default_bag_from_filename(log_path)
    source_file = os.path.basename(log_path)

    with open(log_path, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            # Falls eine Log- oder Trennzeile einen neuen Bag-Namen nennt, Kontext aktualisieren
            bag_match = BAG_RE.search(raw_line)
            if bag_match:
                current_bag = bag_match.group(1)

            m = LINE_RE.search(raw_line)
            if not m:
                continue

            n = int(m.group("n"))
            mean_ms = float(m.group("mean"))
            median_ms = float(m.group("median"))
            p99_ms = float(m.group("p99"))
            max_ms = float(m.group("max"))
            # Näherung für die aufsummierte Callback-Laufzeit aller n Updates dieses Runs
            total_cpu_ms = mean_ms * n

            records.append({
                "source_file": source_file,
                "bag": current_bag,
                "filter": NODE_TO_FILTER[m.group("node")],
                "n": n,
                "mean_ms": mean_ms,
                "median_ms": median_ms,
                "p99_ms": p99_ms,
                "max_ms": max_ms,
                "total_cpu_ms": total_cpu_ms,
            })
    return records


def discover_log_files(workspace_dir: str) -> list[str]:
    """Sammelt alle passenden Runtime-Logdateien im Workspace ohne Duplikate ein."""
    candidates = []
    for pattern in [
        os.path.join(workspace_dir, "runtime_*.log"),
        os.path.join(workspace_dir, "runtime_logs.txt"),
    ]:
        candidates.extend(glob.glob(pattern))
    return sorted({os.path.abspath(p) for p in candidates if os.path.isfile(p)})


def main():
    workspace_dir = os.path.expanduser("~/ros2_ws")
    # Entweder explizit übergebene Logdateien nutzen oder automatisch im Workspace suchen
    log_files = sys.argv[1:] if len(sys.argv) > 1 else discover_log_files(workspace_dir)

    if not log_files:
        print(f"Keine Log-Dateien unter {workspace_dir}/runtime_*.log gefunden.")
        return

    print("Eingelesene Log-Dateien:")
    for lf in log_files:
        print(f"  - {lf}")

    records = []
    for lf in log_files:
        records.extend(parse_logs(lf))

    if not records:
        print("Keine passenden 'Runtime [ms]'-Zeilen in den Log-Dateien gefunden.")
        return

    # Einzelwerte aller gelesenen Läufe in runtime_records.csv schreiben
    out_csv = os.path.join(workspace_dir, "runtime_records.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_file", "bag", "filter", "n",
                "mean_ms", "median_ms", "p99_ms", "max_ms", "total_cpu_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(records)

    # Kennzahlen filterweise über alle erfassten Runs aggregieren
    print("\n=== Zusammenfassung pro Filter (über alle eingelesenen Logs) ===")
    summary = {}
    for flt in ["kf", "ekf", "pf"]:
        sub = [r for r in records if r["filter"] == flt]
        if not sub:
            continue
        means = np.array([r["mean_ms"] for r in sub])
        medians = np.array([r["median_ms"] for r in sub])
        p99s = np.array([r["p99_ms"] for r in sub])
        maxes = np.array([r["max_ms"] for r in sub])
        totals = np.array([r["total_cpu_ms"] for r in sub])

        summary[flt] = {
            "runs": len(sub),
            "avg_mean_ms": float(np.mean(means)),
            "avg_median_ms": float(np.mean(medians)),
            "avg_p99_ms": float(np.mean(p99s)),
            "worst_max_ms": float(np.max(maxes)),
            "avg_total_cpu_ms": float(np.mean(totals)),
        }

    # KF als Referenz (1.00x) verwenden, um relative Mehrkosten von EKF und PF zu zeigen
    kf_mean = summary["kf"]["avg_mean_ms"] if "kf" in summary else np.nan
    for flt, s in summary.items():
        rel_to_kf = (s["avg_mean_ms"] / kf_mean) if (kf_mean and not np.isnan(kf_mean)) else np.nan
        print(
            f"  {flt:<3} (runs={s['runs']:2d}): "
            f"mean={s['avg_mean_ms']:.4f} ms | median={s['avg_median_ms']:.4f} ms | "
            f"p99={s['avg_p99_ms']:.4f} ms | max_peak={s['worst_max_ms']:.4f} ms | "
            f"avg_sum_cpu={s['avg_total_cpu_ms']:.1f} ms | vs_KF={rel_to_kf:.2f}x"
        )

    print(f"\nEinzelwerte gespeichert unter: {out_csv}\n")


if __name__ == "__main__":
    main()