#!/usr/bin/env python3
"""
Erzeugt für alle ROS-2-Rosbags (bag_*) im Workspace ~/ros2_ws jeweils eine zweigeteilte
Vergleichsgrafik unter ~/ros2_ws/plots/<bag_name>.png:
  1. Links: 2D-Trajektorie (x [m] vs. y [m]) von /odom (Referenz) sowie KF, EKF und PF.
  2. Rechts: Euklidischer 2D-Positionsfehler [m] jedes Filters gegen den zeitlich
     nächsten /odom-Referenzpunkt über die relative Zeit [s].
"""

import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from rosbags.rosbag2 import Reader
from rosbags.typesys import get_typestore, Stores


def load_topic_xy(bag_path: str, topic: str, typestore):
    """
    Liest Zeitstempel (in Sekunden, relativ zum ersten Sample des Topics) sowie
    2D-Positionen (x, y in Metern) für ein Topic aus dem Rosbag.
    Gibt ein Array der Form (N, 3) mit Spalten [t_rel_s, x, y] zurück.
    """
    rows = []
    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():
            if connection.topic == topic:
                msg = typestore.deserialize_cdr(rawdata, connection.msgtype)
                t_sec = int(timestamp) * 1e-9
                x = float(msg.pose.pose.position.x)
                y = float(msg.pose.pose.position.y)
                rows.append((t_sec, x, y))

    if not rows:
        return np.empty((0, 3), dtype=np.float64)

    arr = np.array(rows, dtype=np.float64)
    arr[:, 0] -= arr[0, 0]  # Zeit relativ zum Start des Topics in Sekunden
    return arr


def compute_errors(ref_arr: np.ndarray, est_arr: np.ndarray):
    """
    Berechnet für jeden Schätzpunkt in est_arr [t, x, y] den euklidischen 2D-Abstand
    zum zeitlich nächsten Referenzpunkt in ref_arr [t, x, y].
    """
    if len(ref_arr) == 0 or len(est_arr) == 0:
        return np.empty(0), np.empty(0)

    t_vals = []
    err_vals = []
    for t, x, y in est_arr:
        idx = int(np.argmin(np.abs(ref_arr[:, 0] - t)))
        dx = x - ref_arr[idx, 1]
        dy = y - ref_arr[idx, 2]
        t_vals.append(t)
        err_vals.append(np.hypot(dx, dy))

    return np.array(t_vals), np.array(err_vals)


def plot_bag(bag_path: str, out_dir: str, typestore):
    """
    Lädt /odom und die drei Filter-Topics eines Bags und speichert den
    2D-Trajektorien- und Fehlervergleich als PNG im Zielordner.
    """
    bag_name = os.path.basename(bag_path)
    odom = load_topic_xy(bag_path, '/odom', typestore)
    kf = load_topic_xy(bag_path, '/estimated_pose/kf', typestore)
    ekf = load_topic_xy(bag_path, '/estimated_pose/ekf', typestore)
    pf = load_topic_xy(bag_path, '/estimated_pose/pf', typestore)

    # Ohne Referenztrajektorie (/odom) ist ein Vergleich nicht sinnvoll
    if len(odom) == 0:
        print(f"Überspringe {bag_name}: keine /odom-Daten.")
        return

    fig, (ax_xy, ax_err) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(f"Trajektorienvergleich: {bag_name}", fontsize=12)

    # Linker Plot: 2D-Trajektorie (X vs. Y) im Welt-/Odometrie-Koordinatensystem
    ax_xy.plot(odom[:, 1], odom[:, 2], label="Reference (/odom)", linewidth=2.2, color="black")
    if len(kf) > 0:
        ax_xy.plot(kf[:, 1], kf[:, 2], label="KF", linestyle="--", linewidth=1.6)
    if len(ekf) > 0:
        ax_xy.plot(ekf[:, 1], ekf[:, 2], label="EKF", linestyle="-.", linewidth=1.6)
    if len(pf) > 0:
        ax_xy.plot(pf[:, 1], pf[:, 2], label="PF (N=100)", linestyle=":", linewidth=1.8)

    # Startpunkt markieren, um Bewegungsrichtung und Ausgangslage hervorzuheben
    ax_xy.scatter([odom[0, 1]], [odom[0, 2]], marker="o", s=45, color="green", label="Start")
    ax_xy.set_title("2D-Pfad in der XY-Ebene")
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.axis("equal")  # Gleicher Maßstab auf X und Y verhindert geometrische Verzerrung
    ax_xy.grid(True, alpha=0.3)
    ax_xy.legend(loc="best")

    # Rechter Plot: Positionsfehler zur /odom-Referenz über die Zeit
    for arr, label in [(kf, "KF"), (ekf, "EKF"), (pf, "PF (N=100)")]:
        t_err, err = compute_errors(odom, arr)
        if len(err) > 0:
            ax_err.plot(t_err, err, label=label, linewidth=1.5)

    ax_err.set_title("Abweichung zur /odom-Referenz")
    ax_err.set_xlabel("Zeit [s]")
    ax_err.set_ylabel("Positionsfehler [m]")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(loc="best")

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{bag_name}.png")
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Gespeichert: {out_path}")


def main():
    ws_dir = os.path.expanduser('~/ros2_ws')
    out_dir = os.path.join(ws_dir, 'plots')
    os.makedirs(out_dir, exist_ok=True)

    bag_paths = sorted([p for p in glob.glob(os.path.join(ws_dir, 'bag_*')) if os.path.isdir(p)])
    if not bag_paths:
        print(f"Keine Bag-Ordner unter {ws_dir}/bag_* gefunden.")
        return

    # Typestore für ROS 2 Jazzy einmalig instanziieren
    typestore = get_typestore(Stores.ROS2_JAZZY)
    for bag_path in bag_paths:
        plot_bag(bag_path, out_dir, typestore)


if __name__ == '__main__':
    main()