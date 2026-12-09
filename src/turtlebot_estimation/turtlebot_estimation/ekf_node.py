#!/usr/bin/env python3
"""
ROS-2-Node für einen Extended Kalman Filter (EKF) zur 2D-Zustandsschätzung [px, py, yaw]^T
aus Odometrie-Geschwindigkeiten (v, omega) und Odometrie-Posen (/odom):
  1. Prädiziert die 2D-Pose über ein exaktes Differential-Drive-/Bogenmodell (bzw. Geradeaus-Grenzfall)
     und linearisiert die Zustandsübergangsfunktion über die Jakobimatrix G.
  2. Führt den Messabgleich (Update) mit Position (x, y) und Gierwinkel (yaw) aus /odom durch
     und normalisiert Winkeldifferenzen sowie den geschätzten Yaw-Winkel auf [-pi, pi].
  3. Veröffentlicht die geschätzte Pose als PoseWithCovarianceStamped auf /estimated_pose/ekf
     und misst die Callback-Laufzeit in Millisekunden.
"""

import time
import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped


def wrap_to_pi(angle: float) -> float:
    """Normalisiert einen Winkel (in Radiant) auf das Intervall [-pi, pi)."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Wandelt ein Orientierungs-Quaternion in den Gierwinkel (Yaw um die Z-Achse) um."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(np.arctan2(siny_cosp, cosy_cosp))


class ExtendedKalmanFilterNode(Node):
    """EKF-Node für die 2D-Pose-Schätzung auf Basis von /odom."""

    def __init__(self):
        super().__init__('ekf_node')

        # ROS-Parameter für Prozessrauschen Q und Messrauschen R deklarieren und auslesen
        self.declare_parameter('process_noise_q', 0.05)
        self.declare_parameter('measurement_noise_r', 0.02)

        q_val = float(self.get_parameter('process_noise_q').value)
        r_val = float(self.get_parameter('measurement_noise_r').value)

        self.get_logger().info(f"EKF gestartet mit Q={q_val}, R={r_val}")

        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/estimated_pose/ekf', 10)

        # Zustand x = [px, py, yaw]^T sowie Kovarianzmatrizen und Messmatrix H
        self.x = np.zeros((3, 1))
        self.P = np.eye(3) * 0.1
        self.Q = np.eye(3) * q_val
        self.R = np.eye(3) * r_val
        self.H = np.eye(3)  # Direkte Beobachtung von [px, py, yaw]
        self.last_time = None
        self.exec_times_ms = []  # Speichert gemessene Callback-Laufzeiten [ms]

    def odom_callback(self, msg: Odometry):
        """Führt pro eingehender /odom-Nachricht einen EKF-Prädiktions- und Update-Schritt aus."""
        # Erste Nachricht nur zur Initialisierung von Zeitstempel und Startzustand nutzen
        if self.last_time is None:
            self.last_time = msg.header.stamp
            q = msg.pose.pose.orientation
            self.x[0, 0] = msg.pose.pose.position.x
            self.x[1, 0] = msg.pose.pose.position.y
            self.x[2, 0] = quaternion_to_yaw(q.x, q.y, q.z, q.w)
            return

        # Zeitdifferenz dt aus den Header-Zeitstempeln der Odometrie berechnen
        dt = (
            (msg.header.stamp.sec - self.last_time.sec)
            + (msg.header.stamp.nanosec - self.last_time.nanosec) * 1e-9
        )
        self.last_time = msg.header.stamp
        if dt <= 0.0:
            return

        # Zeitmessung für den eigentlichen Filter- und Publikationsschritt starten
        t_start = time.perf_counter()

        v = float(msg.twist.twist.linear.x)
        omega = float(msg.twist.twist.angular.z)
        theta = float(self.x[2, 0])

        # 1. Nichtlineare EKF-Prädiktion (Kreisbogen-Modell bei omega != 0, sonst Geradeausfahrt)
        if abs(omega) > 1e-6:
            px_pred = self.x[0, 0] - (v / omega) * np.sin(theta) + (v / omega) * np.sin(theta + omega * dt)
            py_pred = self.x[1, 0] + (v / omega) * np.cos(theta) - (v / omega) * np.cos(theta + omega * dt)
        else:
            px_pred = self.x[0, 0] + v * np.cos(theta) * dt
            py_pred = self.x[1, 0] + v * np.sin(theta) * dt

        yaw_pred = wrap_to_pi(theta + omega * dt)
        self.x = np.array([[px_pred], [py_pred], [yaw_pred]])

        # 2. Jakobimatrix G bzgl. Zustand [px, py, yaw] an der aktuellen Schätzung auswerten
        G = np.eye(3)
        if abs(omega) > 1e-6:
            G[0, 2] = -(v / omega) * np.cos(theta) + (v / omega) * np.cos(theta + omega * dt)
            G[1, 2] = -(v / omega) * np.sin(theta) + (v / omega) * np.sin(theta + omega * dt)
        else:
            G[0, 2] = -v * np.sin(theta) * dt
            G[1, 2] = v * np.cos(theta) * dt

        self.P = G @ self.P @ G.T + self.Q

        # 3. EKF-Update mit Position und Yaw aus /odom
        q = msg.pose.pose.orientation
        meas_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        z = np.array([
            [msg.pose.pose.position.x],
            [msg.pose.pose.position.y],
            [meas_yaw],
        ])

        # Innovation (Messresiduum) berechnen und Winkelabweichung auf [-pi, pi) wrappen
        innovation = z - (self.H @ self.x)
        innovation[2, 0] = wrap_to_pi(float(innovation[2, 0]))

        # Innovationskovarianz S und Kalman-Gain K berechnen
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Zustand und Kovarianz aktualisieren (Joseph- bzw. Standardform)
        self.x = self.x + K @ innovation
        self.x[2, 0] = wrap_to_pi(float(self.x[2, 0]))
        self.P = (np.eye(3) - K @ self.H) @ self.P

        # 4. PoseWithCovarianceStamped für reine 2D-Rotation um Z (roll=0, pitch=0) publizieren
        out_msg = PoseWithCovarianceStamped()
        out_msg.header.stamp = msg.header.stamp
        out_msg.header.frame_id = msg.header.frame_id if msg.header.frame_id else 'odom'
        out_msg.pose.pose.position.x = float(self.x[0, 0])
        out_msg.pose.pose.position.y = float(self.x[1, 0])
        out_msg.pose.pose.position.z = 0.0
        out_msg.pose.pose.orientation.x = 0.0
        out_msg.pose.pose.orientation.y = 0.0
        out_msg.pose.pose.orientation.z = float(np.sin(self.x[2, 0] / 2.0))
        out_msg.pose.pose.orientation.w = float(np.cos(self.x[2, 0] / 2.0))

        self.pose_pub.publish(out_msg)

        t_end = time.perf_counter()
        self.exec_times_ms.append((t_end - t_start) * 1e3)


def main(args=None):
    """Startet den EKF-Node, gibt beim Beenden die Runtime-Statistik aus und räumt auf."""
    rclpy.init(args=args)
    node = ExtendedKalmanFilterNode()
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