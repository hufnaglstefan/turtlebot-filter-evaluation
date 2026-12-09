#!/usr/bin/env python3
"""
Analysiert den zeitlichen Nachrichtenabstand (Kadenz / Jitter dt in ms) aller relevanten
Topics in ROS-2-Rosbags und erzeugt pro Bag einen Zeitreihen-Plot:
  1. Liest Aufnahme-Zeitstempel (in ns) für /odom sowie /estimated_pose/{kf,ekf,pf}.
  2. Berechnet die Differenzen dt zwischen aufeinanderfolgenden Nachrichten in ms.
  3. Gibt min, median, p95 und max im Terminal aus.
  4. Speichert die Plots unter ~/ros2_ws/lag_plots/<bag_name>_lag.png.
"""

import glob
import os
import sys
import matplotlib
# Headless-Backend 'Agg' erzwingen, damit Plots ohne X-Server/GUI erzeugt werden können
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import get_typestore, Stores

# Zu prüfende ROS-Topics und ihre Kurzbezeichnungen für Konsole, Legende und Plots
TOPICS = [
    ('/odom', 'odom'),
    ('/estimated_pose/kf', 'kf'),
    ('/estimated_pose/ekf', 'ekf'),
    ('/estimated_pose/pf', 'pf'),
]


def load_timestamps_s(bag_path: str, topic: str, typestore):
    """
    Extrahiert die Zeitstempel (in ns) eines Topics aus dem Rosbag, sortiert sie
    und liefert die relative Zeitachse t_rel_s (in s) sowie die Abstände dt_ms (in ms).
    """
    ts_ns = []
    with Reader(bag_path) as reader:
        for conn, timestamp, _ in reader.messages():
            if conn.topic == topic:
                ts_ns.append(int(timestamp))

    # Mindestens zwei Zeitstempel werden für eine Differenz dt benötigt
    if len(ts_ns) < 2:
        return None, None

    ts_sorted = np.sort(np.array(ts_ns, dtype=np.int64))
    # Zeitachse ab dem ersten Sample (0.0 s) für jeden dt-Wert ab dem zweiten Sample
    t_rel_s = (ts_sorted[1:] - ts_sorted[0]) * 1e-9
    dt_ms = np.diff(ts_sorted) * 1e-6  # ns -> ms
    return t_rel_s, dt_ms


def plot_bag_lag(bag_name: str, series_by_label: dict, out_path: str):
    """
    Zeichnet dt [ms] über die relative Zeit [s] für alle verfügbaren Topics eines Bags
    und speichert die Grafik unter out_path.
    """
    fig, ax = plt.subplots(figsize=(11, 5.2))

    has_any = False
    for _, label in TOPICS:
        item = series_by_label.get(label)
        if item is None:
            continue
        t_rel_s, dt_ms = item
        if t_rel_s.size == 0:
            continue
        has_any = True
        ax.plot(t_rel_s, dt_ms, linewidth=1.1, alpha=0.9, label=label)

    # Leere Figure verwerfen, falls für kein Topic verwertbare dt-Daten vorliegen
    if not has_any:
        plt.close(fig)
        return False

    ax.set_title(f'Zeitabstand dt pro Topic — Rosbag: {bag_name}', fontsize=12, fontweight='bold')
    ax.set_xlabel('Relative Zeit [s]')
    ax.set_ylabel('Zeitabstand dt [ms]')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right')

    # Fußzeile mit Bag-Namen zur eindeutigen Zuordnung in Abbildungen des Berichts
    fig.text(
        0.5,
        0.01,
        f'Rosbag: {bag_name}',
        ha='center',
        va='bottom',
        fontsize=9,
        color='dimgray',
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def analyze_bag(bag_path: str, out_dir: str, typestore):
    """
    Wertet alle Topics eines einzelnen Rosbags aus, druckt die Kennzahlen ins Terminal
    und erstellt den zugehörigen *_lag.png-Plot.
    """
    bag_name = os.path.basename(os.path.normpath(bag_path))
    print(f"\n=== {bag_name} ===")

    series_by_label = {}
    for topic, label in TOPICS:
        t_rel_s, dt_ms = load_timestamps_s(bag_path, topic, typestore)
        if dt_ms is None or dt_ms.size == 0:
            print(f"  {label:<4} ({topic}): zu wenige Nachrichten")
            continue
        series_by_label[label] = (t_rel_s, dt_ms)
        print(
            f"  {label:<4}: min={np.min(dt_ms):6.2f} ms | median={np.median(dt_ms):6.2f} ms | "
            f"p95={np.percentile(dt_ms, 95):6.2f} ms | max={np.max(dt_ms):6.2f} ms"
        )

    out_path = os.path.join(out_dir, f"{bag_name}_lag.png")
    if plot_bag_lag(bag_name, series_by_label, out_path):
        print(f"  Plot gespeichert: {out_path}")


def find_bags(workspace_dir: str):
    """Sucht alle Rosbag-Verzeichnisse (bag_*) im Workspace und sortiert sie alphabetisch."""
    return sorted([p for p in glob.glob(os.path.join(workspace_dir, 'bag_*')) if os.path.isdir(p)])


def main():
    workspace_dir = os.path.expanduser('~/ros2_ws')
    out_dir = os.path.join(workspace_dir, 'lag_plots')
    os.makedirs(out_dir, exist_ok=True)

    # Optionale Bag-Pfade als CLI-Argumente übernehmen; sonst alle bag_* im Workspace auswerten
    bag_paths = sys.argv[1:] if len(sys.argv) > 1 else find_bags(workspace_dir)
    if not bag_paths:
        print(f"Keine Bag-Ordner unter {workspace_dir}/bag_* gefunden.")
        return

    # Typestore einmalig für ROS 2 Jazzy laden, um alle Bags effizient auszulesen
    typestore = get_typestore(Stores.ROS2_JAZZY)
    for bag_path in bag_paths:
        analyze_bag(bag_path, out_dir, typestore)

    print(f"\nFertig. Plots liegen unter: {out_dir}")


if __name__ == '__main__':
    main()