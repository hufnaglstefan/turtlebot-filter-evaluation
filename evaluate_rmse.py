#!/usr/bin/env python3
"""
Wertet alle ROS-2-Rosbags (bag_*) im Workspace ~/ros2_ws aus:
  1. Liest /odom sowie /estimated_pose/{kf,ekf,pf} aus MCAP-/DB3-Bags mit ROS-2-Jazzy-Typen.
  2. Berechnet den 2D-Positions-RMSE jedes Filters gegen den zeitlich nächsten /odom-Referenzpunkt.
  3. Fasst die Nachrichten-Kadenz (dt in ms: mean, p95, max) für alle Topics zusammen.
  4. Gibt eine Übersichtstabelle im Terminal aus und schreibt die Ergebnisse in rmse_results.csv.
"""

import csv
import glob
import os
import re
import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import get_typestore, Stores

# Reihenfolge der Topics und Kadenz-Kennzahlen für Konsolenausgabe und CSV-Spalten
CADENCE_SOURCES = ['odom', 'kf', 'ekf', 'pf']
CADENCE_METRICS = ['mean', 'p95', 'max']
CADENCE_COLUMNS = [
    f"{src}_{metric}_ms" for src in CADENCE_SOURCES for metric in CADENCE_METRICS
]


def parse_bag_name(bag_name: str):
    """
    Extrahiert Trajektorie sowie Prozess- (Q) und Messrauschen (R) aus dem Bag-Namen.

    Erwartet Namen wie:
      bag_straight_q0.05_r0.02
      bag_circle_q0.1_r0.05
    """
    # Führendes 'bag_' entfernen, falls vorhanden
    stem = bag_name[4:] if bag_name.startswith('bag_') else bag_name

    # Numerische Werte hinter 'q' bzw. 'r' (am Anfang oder nach '_') auslesen
    q_match = re.search(r'(?:^|_)q([0-9]+(?:\.[0-9]+)?)', stem, flags=re.IGNORECASE)
    r_match = re.search(r'(?:^|_)r([0-9]+(?:\.[0-9]+)?)', stem, flags=re.IGNORECASE)

    q_val = float(q_match.group(1)) if q_match else np.nan
    r_val = float(r_match.group(1)) if r_match else np.nan

    # Alles vor dem ersten '_q<Zahl>' als Trajektoriennamen interpretieren
    traj_part = re.split(r'_q[0-9]', stem, maxsplit=1, flags=re.IGNORECASE)[0].strip('_')
    trajectory = traj_part if traj_part else 'unknown'

    return {
        'trajectory': trajectory,
        'q': '' if np.isnan(q_val) else q_val,
        'r': '' if np.isnan(r_val) else r_val,
    }


def summarize_cadence(timestamps_ns):
    """
    Berechnet aus sortierten Zeitstempeln (in Nanosekunden) die Zeitabstände dt in ms
    und gibt Mittelwert (mean), 95.-Perzentil (p95) sowie Maximum (max) zurück.
    """
    if len(timestamps_ns) < 2:
        return np.nan, np.nan, np.nan
    ts = np.sort(np.array(timestamps_ns, dtype=np.int64))
    dt_ms = np.diff(ts) * 1e-6  # ns -> ms
    return float(np.mean(dt_ms)), float(np.percentile(dt_ms, 95)), float(np.max(dt_ms))


def build_cadence_row_fields(source_series: dict[str, list]):
    """
    Baut ein Dictionary mit allen CSV-Spalten für die Kadenz-Statistiken aller Quellen.
    """
    fields = {}
    for name in CADENCE_SOURCES:
        data = source_series.get(name, [])
        ts_only = [row[0] for row in data]
        mean_dt, p95_dt, max_dt = summarize_cadence(ts_only)
        values = {'mean': mean_dt, 'p95': p95_dt, 'max': max_dt}
        for metric in CADENCE_METRICS:
            val = values[metric]
            fields[f"{name}_{metric}_ms"] = '' if np.isnan(val) else round(val, 4)
    return fields


def evaluate_bag(bag_path: str):
    """
    Liest einen einzelnen Rosbag-Ordner ein, berechnet RMSE und Kadenz für alle Filter
    und gibt die Ergebniszeile für die Tabelle und CSV-Datei zurück.
    """
    bag_name = os.path.basename(bag_path)
    meta = parse_bag_name(bag_name)
    print(f"Lese {bag_name} [traj={meta['trajectory']}, q={meta['q']}, r={meta['r']}] ...")

    # Listen für Tupel aus (timestamp_ns, x, y) je Topic
    odom_data = []
    kf_data = []
    ekf_data = []
    pf_data = []

    topic_map = {
        '/odom': odom_data,
        '/estimated_pose/kf': kf_data,
        '/estimated_pose/ekf': ekf_data,
        '/estimated_pose/pf': pf_data,
    }

    # Typestore für ROS 2 Jazzy initialisieren, um CDR-serialisierte Nachrichten zu dekodieren
    typestore = get_typestore(Stores.ROS2_JAZZY)

    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():
            if connection.topic in topic_map:
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                # Sowohl nav_msgs/msg/Odometry als auch PoseWithCovarianceStamped besitzen msg.pose.pose.position
                x = float(msg.pose.pose.position.x)
                y = float(msg.pose.pose.position.y)
                topic_map[connection.topic].append((int(timestamp), x, y))

    source_series = {
        'odom': odom_data,
        'kf': kf_data,
        'ekf': ekf_data,
        'pf': pf_data,
    }
    cadence_fields = build_cadence_row_fields(source_series)

    # Ohne Referenz-/odom-Nachrichten kann kein RMSE berechnet werden
    if len(odom_data) == 0:
        print(f"  Warnung: Keine /odom-Daten in {bag_name}.")
        return {
            'bag': bag_name,
            **meta,
            'rmse_kf': np.nan,
            'rmse_ekf': np.nan,
            'rmse_pf': np.nan,
            **cadence_fields,
        }

    odom = np.array(odom_data, dtype=np.float64)

    def compute_rmse(filter_data):
        """
        Ordnet jeder Filterschätzung den zeitlich nächsten /odom-Messpunkt zu
        und berechnet den euklidischen 2D-Positionsfehler sowie dessen RMSE in Metern.
        """
        if len(filter_data) == 0:
            return np.nan

        f_arr = np.array(filter_data, dtype=np.float64)
        errors = []
        for t, x, y in f_arr:
            idx = int(np.argmin(np.abs(odom[:, 0] - t)))
            true_x, true_y = odom[idx, 1], odom[idx, 2]
            error = np.sqrt((x - true_x) ** 2 + (y - true_y) ** 2)
            errors.append(error)

        return float(np.sqrt(np.mean(np.array(errors) ** 2)))

    rmse_kf = compute_rmse(kf_data)
    rmse_ekf = compute_rmse(ekf_data)
    rmse_pf = compute_rmse(pf_data)

    print(f"  -> RMSE: KF={rmse_kf:.5f} m | EKF={rmse_ekf:.5f} m | PF={rmse_pf:.5f} m")

    # Kadenz-Kennzahlen pro Topic übersichtlich auf der Konsole ausgeben
    for name in CADENCE_SOURCES:
        data = source_series[name]
        if len(data) >= 2:
            mean_dt = cadence_fields[f"{name}_mean_ms"]
            p95_dt = cadence_fields[f"{name}_p95_ms"]
            max_dt = cadence_fields[f"{name}_max_ms"]
            print(
                f"    Cadence {name:<4}: mean={mean_dt:.2f} ms, "
                f"p95={p95_dt:.2f} ms, max={max_dt:.2f} ms"
            )

    return {
        'bag': bag_name,
        **meta,
        'rmse_kf': rmse_kf,
        'rmse_ekf': rmse_ekf,
        'rmse_pf': rmse_pf,
        **cadence_fields,
    }


def find_bags(base_dir: str):
    """Findet alle Verzeichnisse unter base_dir, deren Name mit 'bag_' beginnt."""
    pattern = os.path.join(base_dir, 'bag_*')
    return sorted([p for p in glob.glob(pattern) if os.path.isdir(p)])


def main():
    workspace_dir = os.path.expanduser('~/ros2_ws')
    bag_paths = find_bags(workspace_dir)

    if not bag_paths:
        print(f"Keine Bag-Ordner unter {workspace_dir}/bag_* gefunden.")
        return

    results = [evaluate_bag(p) for p in bag_paths]

    # Kompakte Gesamttabelle der RMSE-Ergebnisse ausgeben
    print("\n" + "=" * 92)
    print(
        f"{'Bag-Name':<28} | {'Traj.':<10} | {'Q':>6} | {'R':>6} | "
        f"{'KF [m]':>8} | {'EKF [m]':>8} | {'PF [m]':>8}"
    )
    print("=" * 92)
    for r in results:
        q_str = f"{r['q']}" if r['q'] != '' else "N/A"
        r_str = f"{r['r']}" if r['r'] != '' else "N/A"
        kf_str = f"{r['rmse_kf']:.5f}" if not np.isnan(r['rmse_kf']) else "N/A"
        ekf_str = f"{r['rmse_ekf']:.5f}" if not np.isnan(r['rmse_ekf']) else "N/A"
        pf_str = f"{r['rmse_pf']:.5f}" if not np.isnan(r['rmse_pf']) else "N/A"
        print(
            f"{r['bag']:<28} | {r['trajectory']:<10} | {q_str:>6} | {r_str:>6} | "
            f"{kf_str:>8} | {ekf_str:>8} | {pf_str:>8}"
        )
    print("=" * 92)

    # Alle Ergebnisse inklusive Kadenz-Spalten in rmse_results.csv speichern
    fieldnames = [
        'bag', 'trajectory', 'q', 'r',
        'rmse_kf', 'rmse_ekf', 'rmse_pf',
        *CADENCE_COLUMNS,
    ]
    csv_path = os.path.join(workspace_dir, 'rmse_results.csv')
    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV gespeichert unter: {csv_path}\n")


if __name__ == '__main__':
    main()