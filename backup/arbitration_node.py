import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
from geometry_msgs.msg import Twist
import datetime
import time
import math

# State Machine States
STATE_FOLLOWING_INTENT = "FOLLOWING"
STATE_AVOIDING_OBSTACLE = "AVOIDING"

# Kinematics
WHEEL_BASE_METERS = 0.16
MAX_PWM_LIMIT = 120 
PWM_GAIN = 800

# Avoidance Maneuver
AVOIDANCE_MANEUVER_DURATION_SEC = 0.5 
AVOIDANCE_TURN_SPEED = 70 

class ArbitrationNode(Node):
    def __init__(self):
        super().__init__('arbitration_node')

        # Subscribers
        self.create_subscription(
            Twist,
            '/cmd_vel_intent',
            self.intent_callback,
            10)

        self.create_subscription(
            Bool,
            '/safety/ultrasonic_warning',
            self.safety_callback,
            10)

        # Publisher
        self.action_publisher_ = self.create_publisher(String, 'action', 10)

        # State Variables
        self.current_intent = Twist()     
        self.is_danger = False            
        self.current_state = STATE_FOLLOWING_INTENT
        self.avoidance_start_time = None
        
        # Watchdog: Track the last time we heard a command
        self.last_cmd_time = self.get_clock().now()

        # Decision Loop (10 Hz)
        self.create_timer(0.1, self.decision_loop) 

        self.get_logger().info("Arbitration Node (With Watchdog) has started.")

    def intent_callback(self, msg):
        """Stores the latest command and updates the watchdog timer."""
        self.current_intent = msg
        self.last_cmd_time = self.get_clock().now()

    def safety_callback(self, msg):
        self.is_danger = msg.data

    def decision_loop(self):
        """Runs 10x per second to decide what to send to motors."""

        # State 1: FOLLOWING_INTENT
        if self.current_state == STATE_FOLLOWING_INTENT:
            # 1. Check Safety
            if self.is_danger:
                self.get_logger().warn("DANGER! Switching to AVOIDING_OBSTACLE state.")
                self.current_state = STATE_AVOIDING_OBSTACLE
                self.avoidance_start_time = self.get_clock().now()
                self.send_final_command(0, 0)
                return 

            # 2. Check Watchdog (Timeout)
            # If we haven't heard a command in > 0.5 seconds, STOP.
            time_since_cmd = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
            if time_since_cmd > 0.5:
                # Safe stop (Coast)
                self.send_final_command(0, 0)
                return

            # 3. Normal Operation
            left, right = self.convert_twist_to_motors(self.current_intent)
            self.send_final_command(left, right)

        # State 2: AVOIDING_OBSTACLE
        elif self.current_state == STATE_AVOIDING_OBSTACLE:
            if self.is_danger:
                self.get_logger().warn("Still in danger... Stopping.")
                self.avoidance_start_time = self.get_clock().now() # Reset timer
                self.send_final_command(0, 0)
                return

            # Execute timed maneuver
            time_elapsed_sec = (self.get_clock().now() - self.avoidance_start_time).nanoseconds / 1e9

            if time_elapsed_sec < AVOIDANCE_MANEUVER_DURATION_SEC:
                # Turn Left to escape
                left_turn = -AVOIDANCE_TURN_SPEED
                right_turn = AVOIDANCE_TURN_SPEED
                self.send_final_command(left_turn, right_turn)
            else:
                self.get_logger().info("Maneuver complete. Resuming.")
                self.current_state = STATE_FOLLOWING_INTENT
                self.send_final_command(0, 0)

    def convert_twist_to_motors(self, twist_msg):
        left_vel_ms = twist_msg.linear.x - (twist_msg.angular.z * WHEEL_BASE_METERS / 2.0)
        right_vel_ms = twist_msg.linear.x + (twist_msg.angular.z * WHEEL_BASE_METERS / 2.0)

        left_speed = left_vel_ms * PWM_GAIN 
        right_speed = right_vel_ms * PWM_GAIN
        left_speed = max(min(left_speed, MAX_PWM_LIMIT), -MAX_PWM_LIMIT)
        right_speed = max(min(right_speed, MAX_PWM_LIMIT), -MAX_PWM_LIMIT)
        
        return int(left_speed), int(right_speed)

    def send_final_command(self, left_motor_speed, right_motor_speed):
        msg = String()
        timestamp = str(datetime.datetime.now())
        msg.data = f'{timestamp},g,-1,-1,-2,{int(left_motor_speed)};{int(right_motor_speed)}'
        self.action_publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = ArbitrationNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.send_final_command(0, 0)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
