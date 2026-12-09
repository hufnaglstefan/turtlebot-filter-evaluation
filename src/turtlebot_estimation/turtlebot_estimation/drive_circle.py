#!/usr/bin/env python3
"""
ROS-2-Node zum Abfahren eines geschlossenen Kreises (genau eine volle Umdrehung = 2*pi rad)
basierend auf der laufenden Aufsummierung des Gierwinkels (Yaw) aus /odom:
  1. Wartet auf gültige Odometrie-Nachrichten (/odom) und extrahiert den aktuellen Yaw-Winkel.
  2. Publiziert konstante Geschwindigkeitsbefehle (linear.x, angular.z) auf /cmd_vel.
  3. Akkumuliert den zurückgelegten Winkel unter Berücksichtigung des +/-pi-Wrap-Arounds.
  4. Stoppt den Roboter nach 2*pi Radiant und fährt den Node sauber herunter.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import time


class DriveCircleNode(Node):
    """Steuert eine Kreisbahn über /cmd_vel und überwacht den Fortschritt per /odom."""

    def __init__(self):
        super().__init__('drive_circle_node')
        # Publisher für Geschwindigkeitsbefehle an den Roboter / die Simulation
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        # Subscriber für Odometrie-Daten zur Bestimmung des aktuellen Gierwinkels (Yaw)
        self.subscription = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.current_yaw = 0.0
        self.odom_received = False

        # --- KONFIGURATION FÜR DEN KREIS ---
        self.linear_speed = 0.2       # m/s (Geschwindigkeit vorwärts)
        self.angular_speed = 0.4      # rad/s (Konstante Drehung)
        # Radius des Kreises ergibt sich aus v / omega (hier: 0.2 / 0.4 = 0.5 Meter Radius)

        self.get_logger().info('Odometrie-gesteuertes Kreis-Skript bereit.')

    def odom_callback(self, msg):
        """Aktualisiert den aktuellen Yaw-Winkel aus dem Orientierungs-Quaternion in /odom."""
        self.odom_received = True
        # Quaternion (x, y, z, w) in Yaw (Rotation um die Z-Achse) umwandeln
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def wait_for_odom(self):
        """Blockiert kurz, bis mindestens eine /odom-Nachricht eingegangen ist."""
        while not self.odom_received and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

    def run(self):
        """Führt den Kreisbefehl aus, bis 2*pi Radiant aufsummiert wurden, und stoppt."""
        # Kurze Wartezeit, damit DDS-Publisher/-Subscriber-Verbindungen sauber stehen
        time.sleep(1.0)
        self.wait_for_odom()

        self.get_logger().info('Starte Kreisbahn (genau 1 volle Umdrehung)...')

        start_yaw = self.current_yaw
        total_accumulated_angle = 0.0
        last_yaw = start_yaw

        # Zielgeschwindigkeit für die Kreisbahn vorbereiten
        twist = Twist()
        twist.linear.x = self.linear_speed
        twist.angular.z = self.angular_speed

        while rclpy.ok():
            # Auf neue Callbacks (insbesondere odom_callback) warten
            rclpy.spin_once(self, timeout_sec=0.05)

            # Differenz zum letzten Schritt berechnen, um Sprünge bei den Grenzen (-pi / pi) abzufangen
            diff = self.current_yaw - last_yaw
            if diff > math.pi:
                diff -= 2.0 * math.pi
            elif diff < -math.pi:
                diff += 2.0 * math.pi

            total_accumulated_angle += abs(diff)
            last_yaw = self.current_yaw

            # Wenn eine volle Umdrehung (2 * pi ≈ 6.283 Radiant) erreicht ist: Abbruch
            if total_accumulated_angle >= (2.0 * math.pi):
                break

            self.publisher_.publish(twist)

        # Roboter am Zielpunkt gezielt durch Null-Geschwindigkeiten stoppen
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher_.publish(twist)
        self.get_logger().info('Kreisbahn erfolgreich beendet und gestoppt!')


def main(args=None):
    """Initialisiert rclpy, führt DriveCircleNode aus und räumt Ressourcen auf."""
    rclpy.init(args=args)
    node = DriveCircleNode()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()