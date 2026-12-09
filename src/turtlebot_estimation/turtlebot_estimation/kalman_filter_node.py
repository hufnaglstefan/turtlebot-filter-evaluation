#!/usr/bin/env python3
"""
ROS-2-Node für einen linearen Kalman-Filter (KF) zur 2D-Zustandsschätzung [px, py, vx, vy]^T
aus Position und kartesischer Geschwindigkeit in /odom:
  1. Prädiziert Position und Geschwindigkeit über ein lineares Konstantgeschwindigkeitsmodell
     (Zustandsübergangsmatrix F) und aktualisiert die Kovarianzmatrix P mit Prozessrauschen Q.
  2. Führt das lineare Mess-Update mit [px, py, vx, vy]^T aus /odom durch und leitet bei
     ausreichender Bewegung einen Orientierungswinkel (Yaw) aus (vx, vy) ab.
  3. Veröffentlicht die geschätzte Pose als PoseWithCovarianceStamped auf /estimated_pose/kf
     und protokollert die Callback-Laufzeiten in Millisekunden.
"""

import time
import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped


class KalmanFilterNode(Node):
    """Linearer Kalman-Filter-Node für die 2D-Pose- und Geschwindigkeitsschätzung."""

    def __init__(self):
        super().__init__('kalman_filter_node')

        # ROS 2 Parameter für Q und R deklarieren und auslesen
        self.declare_parameter('process_noise_q', 0.05)
        self.declare_parameter('measurement_noise_r', 0.02)

        q_val = float(self.get_parameter('process_noise_q').value)
        r_val = float(self.get_parameter('measurement_noise_r').value)

        self.get_logger().info(f"Linearer KF gestartet mit Q={q_val}, R={r_val}")

        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/estimated_pose/kf', 10)

        # Zustand x = [px, py, vx, vy]^T sowie Kovarianzmatrizen und Messmatrix H
        self.x = np.zeros((4, 1))
        self.P = np.eye(4) * 0.1
        self.Q = np.eye(4) * q_val
        self.R = np.eye(4) * r_val
        self.H = np.eye(4)  # Direkte Beobachtung aller vier Zustandsgrößen [px, py, vx, vy]
        self.last_time = None
        self.last_yaw = 0.0
        self.exec_times_ms = []  # Speichert gemessene Callback-Laufzeiten [ms]

    def odom_callback(self, msg: Odometry):
        """Führt pro eingehender /odom-Nachricht einen linearen KF-Prädiktions- und Update-Schritt aus."""
        # Erste Nachricht nur zur Initialisierung von Zeitstempel und Anfangszustand verwenden
        if self.last_time is None:
            self.last_time = msg.header.stamp
            self.x[0, 0] = msg.pose.pose.position.x
            self.x[1, 0] = msg.pose.pose.position.y
            self.x[2, 0] = msg.twist.twist.linear.x
            self.x[3, 0] = msg.twist.twist.linear.y
            return

        # Zeitdifferenz dt aus den Header-Zeitstempeln der Odometrie berechnen
        dt = (
            (msg.header.stamp.sec - self.last_time.sec)
            + (msg.header.stamp.nanosec - self.last_time.nanosec) * 1e-9
        )
        self.last_time = msg.header.stamp
        if dt <= 0.0:
            return

        # Zeitmessung für Prädiktion, Update und Publikation starten
        t_start = time.perf_counter()

        # 1. Lineare Prädiktion (ohne Jakobimatrix und ohne nichtlineare Winkelfunktionen)
        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

        # 2. Lineares Update mit Messung aus /odom
        z = np.array([
            [msg.pose.pose.position.x],
            [msg.pose.pose.position.y],
            [msg.twist.twist.linear.x],
            [msg.twist.twist.linear.y],
        ])

        # Innovation (Messresiduum), Innovationskovarianz S und Kalman-Gain K berechnen
        innovation = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Zustand und Fehlerkovarianz aktualisieren
        self.x = self.x + K @ innovation
        self.P = (np.eye(4) - K @ self.H) @ self.P

        # Orientierung aus geschätztem Geschwindigkeitsvektor ableiten (falls Bewegung vorhanden)
        vx_est = float(self.x[2, 0])
        vy_est = float(self.x[3, 0])
        if np.hypot(vx_est, vy_est) > 1e-3:
            self.last_yaw = float(np.arctan2(vy_est, vx_est))

        # 3. PoseWithCovarianceStamped für reine 2D-Rotation um Z publizieren
        out_msg = PoseWithCovarianceStamped()
        out_msg.header.stamp = msg.header.stamp
        out_msg.header.frame_id = msg.header.frame_id if msg.header.frame_id else 'odom'
        out_msg.pose.pose.position.x = float(self.x[0, 0])
        out_msg.pose.pose.position.y = float(self.x[1, 0])
        out_msg.pose.pose.position.z = 0.0
        out_msg.pose.pose.orientation.x = 0.0
        out_msg.pose.pose.orientation.y = 0.0
        out_msg.pose.pose.orientation.z = float(np.sin(self.last_yaw / 2.0))
        out_msg.pose.pose.orientation.w = float(np.cos(self.last_yaw / 2.0))

        self.pose_pub.publish(out_msg)

        t_end = time.perf_counter()
        self.exec_times_ms.append((t_end - t_start) * 1e3)


def main(args=None):
    """Initialisiert rclpy, betreibt den KF-Node und gibt beim Beenden die Runtime-Statistik aus."""
    rclpy.init(args=args)
    node = KalmanFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Gesammelte Callback-Laufzeiten auswerten und als Summary loggen
        if node.exec_times_ms:
            arr = np.array(node.exec_times_ms, dtype=np.float64)
            node.get_logger().info(
                f"Runtime [ms] (n={len(arr)}): "
                f"mean={np.mean(arr):.4f}, median={np.median(arr):.4f}, "
                f"p99={np.percentile(arr, 99):.4f}, max={np.max(arr):.4f}"
            )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()