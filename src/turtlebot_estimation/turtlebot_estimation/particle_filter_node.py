#!/usr/bin/env python3
"""
ROS-2-Node für einen Partikelfilter (PF / Sequential Monte Carlo) zur 2D-Pose-Schätzung
[x, y, theta] auf Basis von Odometrie-Geschwindigkeiten (v, w) und Position (/odom):
  1. Initialisiert N = 100 Partikel mit kleiner Streuung um den Ursprung und gleichmäßigen Gewichten.
  2. Prädiziert jedes Partikel mit verrauschten Steuergrößen (v, w) aus dem Prozessrauschen Q.
  3. Gewichtet Partikel anhand der euklidischen Distanz zur gemessenen 2D-Position (x, y)
     über ein Gaußsches Likelihood-Modell mit Standardabweichung sqrt(R) und führt
     systematisches Resampling (Low-Variance Sampling) durch.
  4. Berechnet die mittlere Pose (inkl. zirkulärem Mittelwert für theta), veröffentlicht sie als
     PoseWithCovarianceStamped auf /estimated_pose/pf und protokolliert die Laufzeit [ms].
"""

import time
import rclpy
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry


class ParticleFilterNode(Node):
    """Partikelfilter-Node für die 2D-Lokalisierung / Pose-Schätzung auf Basis von /odom."""

    def __init__(self):
        super().__init__('particle_filter_node')

        # ROS 2 Parameter analog zu KF/EKF für Q (Prozess) und R (Messung)
        self.declare_parameter('process_noise_q', 0.05)
        self.declare_parameter('measurement_noise_r', 0.02)

        self.q_val = float(self.get_parameter('process_noise_q').value)
        self.r_val = float(self.get_parameter('measurement_noise_r').value)

        self.get_logger().info(f"Partikelfilter gestartet mit Prozess-Noise (Q)={self.q_val}, Mess-Noise (R)={self.r_val}")

        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/estimated_pose/pf', 10)

        # Partikelmenge [x, y, theta] initialisieren und Gewichte gleichverteilen
        self.num_particles = 100
        self.particles = np.zeros((self.num_particles, 3))
        self.particles[:, 0] = np.random.normal(0.0, 0.1, self.num_particles)
        self.particles[:, 1] = np.random.normal(0.0, 0.1, self.num_particles)
        self.particles[:, 2] = np.random.normal(0.0, 0.05, self.num_particles)

        self.weights = np.ones(self.num_particles) / self.num_particles
        self.last_time = None
        self.exec_times_ms = []  # Speichert gemessene Callback-Laufzeiten [ms]

    def odom_callback(self, msg):
        """Führt pro eingehender /odom-Nachricht Prädiktion, Update, Resampling und Publikation aus."""
        # Erste Nachricht nur zur Zeitstempel-Initialisierung nutzen
        if self.last_time is None:
            self.last_time = msg.header.stamp
            return

        dt = (msg.header.stamp.sec - self.last_time.sec) + (msg.header.stamp.nanosec - self.last_time.nanosec) * 1e-9
        self.last_time = msg.header.stamp
        if dt <= 0.0:
            return

        # Callback-Laufzeit für den kompletten PF-Zeitschritt erfassen
        t_start = time.perf_counter()

        self.predict(msg, dt)
        self.update(msg)
        self.publish_estimated_pose(msg.header.stamp)

        t_end = time.perf_counter()
        self.exec_times_ms.append((t_end - t_start) * 1e3)

    def predict(self, odom_msg, dt):
        """Propagiert jedes Partikel über ein verrauschtes Geschwindigkeits-Bewegungsmodell."""
        v = odom_msg.twist.twist.linear.x
        w = odom_msg.twist.twist.angular.z

        for i in range(self.num_particles):
            # Prozessrauschen q_val wird als Varianz -> Standardabweichung sqrt(q_val) genutzt
            v_noisy = v + np.random.normal(0, np.sqrt(self.q_val))
            w_noisy = w + np.random.normal(0, np.sqrt(self.q_val))

            theta = self.particles[i, 2]
            self.particles[i, 0] += v_noisy * np.cos(theta) * dt
            self.particles[i, 1] += v_noisy * np.sin(theta) * dt
            self.particles[i, 2] += w_noisy * dt
            # Winkel theta auf [-pi, pi] normalisieren
            self.particles[i, 2] = np.arctan2(np.sin(self.particles[i, 2]), np.cos(self.particles[i, 2]))

    def update(self, measurement_msg):
        """Gewichtet die Partikel anhand der 2D-Positionsmessung aus /odom und führt Resampling aus."""
        meas_x = measurement_msg.pose.pose.position.x
        meas_y = measurement_msg.pose.pose.position.y

        # Messrauschen r_val bestimmt die Varianz der Gewichtung (Standardabweichung sigma = sqrt(r_val))
        sigma = np.sqrt(self.r_val)

        for i in range(self.num_particles):
            dist = np.sqrt((self.particles[i, 0] - meas_x)**2 + (self.particles[i, 1] - meas_y)**2)
            # Kleiner Offset +1e-300 verhindert exakte Null-Gewichte bei großen Distanzen
            self.weights[i] = np.exp(-(dist**2) / (2 * sigma**2)) + 1e-300

        # Gewichte auf Summe 1 normieren
        self.weights /= np.sum(self.weights)
        self.resample()

    def resample(self):
        """Führt systematisches Resampling (Low-Variance Sampling) durch und setzt Gewichte zurück."""
        cumulative_sum = np.cumsum(self.weights)
        cumulative_sum[-1] = 1.0  # Rundungsfehler am Ende auf exakte 1.0 korrigieren
        step = 1.0 / self.num_particles
        start = np.random.uniform(0, step)
        positions = start + np.arange(self.num_particles) * step
        indices = np.searchsorted(cumulative_sum, positions)

        self.particles = self.particles[indices]
        self.weights = np.ones(self.num_particles) / self.num_particles

    def publish_estimated_pose(self, timestamp):
        """Berechnet die mittlere Partikelpose und publiziert sie als PoseWithCovarianceStamped."""
        mean_x = np.mean(self.particles[:, 0])
        mean_y = np.mean(self.particles[:, 1])
        # Zirkulärer Mittelwert für den Orientierungswinkel theta (vermeidet Wrap-Around-Artefakte)
        mean_theta = np.arctan2(np.mean(np.sin(self.particles[:, 2])), np.mean(np.cos(self.particles[:, 2])))

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = timestamp
        msg.header.frame_id = 'odom'
        msg.pose.pose.position.x = float(mean_x)
        msg.pose.pose.position.y = float(mean_y)
        msg.pose.pose.orientation.z = float(np.sin(mean_theta / 2.0))
        msg.pose.pose.orientation.w = float(np.cos(mean_theta / 2.0))
        self.pose_pub.publish(msg)


def main(args=None):
    """Startet den PF-Node, gibt beim Beenden die Runtime-Statistik aus und räumt auf."""
    rclpy.init(args=args)
    node = ParticleFilterNode()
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