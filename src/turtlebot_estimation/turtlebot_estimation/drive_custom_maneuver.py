#!/usr/bin/env python3
"""
ROS-2-Node zum Abfahren eines dreiteiligen benutzerdefinierten Manövers (Gerade -> 90° Drehung -> Gerade)
auf Basis der aktuellen Pose und Orientierung aus /odom:
  1. Wartet auf gültige /odom-Nachrichten und liest Position (x, y) sowie Gierwinkel (Yaw).
  2. Teil 1: Fährt geradeaus, bis die Zielstrecke (target_distance) ab dem Startpunkt erreicht ist.
  3. Teil 2: Dreht links um 90° (pi/2 rad) bis innerhalb einer kleinen Winkeltoleranz zum Ziel-Yaw.
  4. Teil 3: Fährt eine zweite Gerade über target_distance und stoppt den Roboter am Ende sauber.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import time


class CustomManeuverNode(Node):
    """Führt ein odometrieüberwachtes L-/Winkelmanöver über /cmd_vel und /odom aus."""

    def __init__(self):
        super().__init__('custom_maneuver_node')
        # Publisher für Geschwindigkeitsbefehle an den Roboter / die Simulation
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        # Subscriber für Odometrie-Daten (Position und Orientierung)
        self.subscription = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.odom_received = False

        # --- KONFIGURATION ---
        self.linear_speed = 0.2       # m/s
        self.angular_speed = 0.5      # rad/s
        self.target_distance = 1.5    # Meter für die Gerade (entspricht ca. 4s bei 0.2 m/s)
        self.target_angle = math.pi / 2 # 90 Grad (1.5708 rad)

        self.get_logger().info('Odometrie-gesteuertes Manöver-Skript bereit.')

    def odom_callback(self, msg):
        """Aktualisiert aktuelle 2D-Position (x, y) und Yaw-Winkel aus einer /odom-Nachricht."""
        self.odom_received = True
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        # Quaternion (x, y, z, w) in Yaw (Rotation um die Z-Achse) umwandeln
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def wait_for_odom(self):
        """Wartet, bis mindestens eine /odom-Nachricht empfangen wurde."""
        while not self.odom_received and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

    def run_maneuver(self):
        """Führt Teil 1 (Gerade), Teil 2 (90°-Drehung) und Teil 3 (Gerade) sequenziell aus."""
        # Kurz warten, damit Publisher/Subscriber sauber verbunden sind
        time.sleep(1.0)
        self.wait_for_odom()
        twist = Twist()

        # --- TEIL 1: Geradeaus bis Distanz erreicht ---
        self.get_logger().info(f'Fahre Teil 1: Geradeaus bis {self.target_distance}m...')
        start_x = self.current_x
        start_y = self.current_y

        twist.linear.x = self.linear_speed
        twist.angular.z = 0.0

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            # Euklidische Distanz ab Startpunkt der ersten Geraden berechnen
            dist = math.sqrt((self.current_x - start_x)**2 + (self.current_y - start_y)**2)
            if dist >= self.target_distance:
                break
            self.publisher_.publish(twist)

        # Vorwärtsbewegung stoppen und kurz beruhigen lassen
        twist.linear.x = 0.0
        self.publisher_.publish(twist)
        time.sleep(0.5)

        # --- TEIL 2: Exakte 90 Grad Linksdrehung ---
        self.get_logger().info('Fahre Teil 2: 90° Linksdrehung...')
        start_yaw = self.current_yaw
        target_yaw = start_yaw + self.target_angle
        # Zielwinkel auf das Intervall [-pi, pi] normalisieren
        target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))

        twist.angular.z = self.angular_speed

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            # Kleinste signierte Winkeldifferenz zum Zielwinkel auf [-pi, pi] berechnen
            diff = math.atan2(math.sin(target_yaw - self.current_yaw), math.cos(target_yaw - self.current_yaw))
            if abs(diff) < 0.03:  # Toleranz von ca. 1.7 Grad
                break
            self.publisher_.publish(twist)

        # Drehbewegung stoppen und kurz warten
        twist.angular.z = 0.0
        self.publisher_.publish(twist)
        time.sleep(0.5)

        # --- TEIL 3: Zweite Gerade ---
        self.get_logger().info(f'Fahre Teil 3: Zweite Gerade bis {self.target_distance}m...')
        start_x = self.current_x
        start_y = self.current_y

        twist.linear.x = self.linear_speed
        twist.angular.z = 0.0

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            # Distanz der zweiten Geraden ab dem neuen Startpunkt nach der Drehung messen
            dist = math.sqrt((self.current_x - start_x)**2 + (self.current_y - start_y)**2)
            if dist >= self.target_distance:
                break
            self.publisher_.publish(twist)

        # Finale Stopp-Nachricht (Translation und Rotation auf 0.0 setzen)
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher_.publish(twist)
        self.get_logger().info('Manöver erfolgreich und lag-sicher beendet!')


def main(args=None):
    """Initialisiert rclpy, führt CustomManeuverNode aus und beendet den Node sauber."""
    rclpy.init(args=args)
    node = CustomManeuverNode()
    node.run_maneuver()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()