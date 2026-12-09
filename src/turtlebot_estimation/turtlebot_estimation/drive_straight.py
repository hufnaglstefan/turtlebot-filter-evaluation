#!/usr/bin/env python3
"""
ROS-2-Node zum Abfahren einer definierten Geradeausstrecke (target_distance in Metern)
auf Basis der 2D-Position aus /odom:
  1. Wartet auf gültige Odometrie-Nachrichten (/odom) und erfasst die aktuelle Position (x, y).
  2. Publiziert konstante Vorwärtsgeschwindigkeitsbefehle (linear.x, angular.z = 0.0) auf /cmd_vel.
  3. Berechnet fortlaufend die euklidische Distanz ab dem Startpunkt der Fahrt.
  4. Stoppt den Roboter nach Erreichen von target_distance und beendet den Node sauber.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import math
import time


class DriveStraightNode(Node):
    """Steuert eine odometrieüberwachte Geradeausfahrt über /cmd_vel und /odom."""

    def __init__(self):
        super().__init__('drive_straight_node')
        # Publisher für Geschwindigkeitsbefehle an den Roboter / die Simulation
        self.publisher_ = self.create_publisher(Twist, '/cmd_vel', 10)
        # Subscriber für Odometrie-Daten zur Positionsüberwachung
        self.subscription = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.current_x = 0.0
        self.current_y = 0.0
        self.odom_received = False

        # --- KONFIGURATION ---
        self.linear_speed = 0.2     # m/s
        self.target_distance = 4.0  # Gewünschte Streckenlänge in Metern

        self.get_logger().info('Odometrie-gesteuertes Straight-Line-Skript bereit.')

    def odom_callback(self, msg):
        """Aktualisiert die aktuelle 2D-Position (x, y) aus einer /odom-Nachricht."""
        self.odom_received = True
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

    def wait_for_odom(self):
        """Blockiert kurz, bis mindestens eine /odom-Nachricht empfangen wurde."""
        while not self.odom_received and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

    def run(self):
        """Fährt geradeaus bis target_distance ab Startpunkt und stoppt anschließend."""
        # Kurz warten, damit Publisher und Subscriber sauber verbunden sind
        time.sleep(1.0)
        self.wait_for_odom()

        self.get_logger().info(f'Fahre geradeaus bis exakt {self.target_distance}m...')
        start_x = self.current_x
        start_y = self.current_y

        # Reinen Translationsbefehl ohne Gierrate (angular.z = 0.0) vorbereiten
        twist = Twist()
        twist.linear.x = self.linear_speed
        twist.angular.z = 0.0

        while rclpy.ok():
            # Neue /odom-Callbacks abarbeiten
            rclpy.spin_once(self, timeout_sec=0.05)
            # Zurückgelegte euklidische Distanz seit Fahrtbeginn berechnen
            dist = math.sqrt((self.current_x - start_x)**2 + (self.current_y - start_y)**2)
            if dist >= self.target_distance:
                break
            self.publisher_.publish(twist)

        # Finale Stopp-Nachricht senden, um den Roboter an der Zielposition anzuhalten
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.publisher_.publish(twist)
        self.get_logger().info('Geradeaus-Fahrt erfolgreich beendet!')


def main(args=None):
    """Initialisiert rclpy, führt DriveStraightNode aus und räumt Ressourcen auf."""
    rclpy.init(args=args)
    node = DriveStraightNode()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()