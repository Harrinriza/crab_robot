import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav_msgs.msg import Odometry       
from geometry_msgs.msg import Quaternion 
import serial
import threading                        
import math                            
import time                           

# Odometry Constants 
TICKS_PER_REVOLUTION = 194 
WHEEL_DIAMETER_M = 0.065
WHEEL_CIRCUMFERENCE_M = math.pi * WHEEL_DIAMETER_M
WHEEL_BASE_M = 0.160 
METERS_PER_TICK = WHEEL_CIRCUMFERENCE_M / TICKS_PER_REVOLUTION

class SerialBridge(Node):
    def __init__(self):
        super().__init__('serial_bridge')
        
        self.subscription = self.create_subscription(String, '/action', self.action_listener_callback, 10)
        self.odom_publisher = self.create_publisher(Odometry, '/odom', 10)

        try:
            self.serial_port = serial.Serial('/dev/ttyUSB0', 115200, timeout=1)
            self.get_logger().info('Successfully connected to /dev/ttyUSB0 at 115200 baud')
        except Exception as e:
            self.get_logger().error(f'Failed to connect to /dev/ttyUSB0: {e}')
            rclpy.shutdown()
            return

        # Odometry state 
        self.x_pos = 0.0
        self.y_pos = 0.0
        self.theta = 0.0
        self.last_time = self.get_clock().now()
        
        # Tick delta calculation
        self.prev_left_ticks = None
        self.prev_right_ticks = None

        self.serial_thread = threading.Thread(target=self.serial_read_loop)
        self.serial_thread.daemon = True
        self.serial_thread.start()

    def action_listener_callback(self, msg):
        if self.serial_port and self.serial_port.is_open:
            command = msg.data + '\n'
            self.serial_port.write(command.encode())

    def serial_read_loop(self):
        while rclpy.ok():
            try:
                line = self.serial_port.readline().decode('utf-8').strip()
                if line and line.startswith('O,'):
                    self.process_odometry_line(line)
            except Exception:
                pass 

    def process_odometry_line(self, line):
        try:
            parts = line.split(',')
            
            # Packet check
            if len(parts) != 3:
                return 

            # Total ticks 
            current_left_ticks = int(parts[1])
            current_right_ticks = int(parts[2])
            
            if self.prev_left_ticks is None:
                self.prev_left_ticks = current_left_ticks
                self.prev_right_ticks = current_right_ticks
                return 

            # Calculate delta
            delta_left_ticks = current_left_ticks - self.prev_left_ticks
            delta_right_ticks = current_right_ticks - self.prev_right_ticks

            # Update previous for next loop
            self.prev_left_ticks = current_left_ticks
            self.prev_right_ticks = current_right_ticks
            
        except ValueError:
            return 

        # Calculate odometry 
        current_time = self.get_clock().now()
        dt_sec = (current_time - self.last_time).nanoseconds / 1e9
        
        if dt_sec < 0.0001:
            dt_sec = 0.0001
            
        self.last_time = current_time

        # Ticks to meters 
        dist_left_m = delta_left_ticks * METERS_PER_TICK
        dist_right_m = delta_right_ticks * METERS_PER_TICK

        # Average distance and angle change
        delta_s = (dist_right_m + dist_left_m) / 2.0
        delta_theta = (dist_right_m - dist_left_m) / WHEEL_BASE_M

        # Update pose
        self.x_pos += delta_s * math.cos(self.theta + delta_theta / 2.0)
        self.y_pos += delta_s * math.sin(self.theta + delta_theta / 2.0)
        self.theta += delta_theta
        
        # Normalize angle
        if self.theta > math.pi:
            self.theta -= 2.0 * math.pi
        if self.theta < -math.pi:
            self.theta += 2.0 * math.pi

        # Calculate Velocities
        vx = delta_s / dt_sec
        vth = delta_theta / dt_sec

        # Publish Message
        odom_msg = Odometry()
        odom_msg.header.stamp = current_time.to_msg()
        odom_msg.header.frame_id = "odom"
        odom_msg.child_frame_id = "base_link"

        odom_msg.pose.pose.position.x = self.x_pos
        odom_msg.pose.pose.position.y = self.y_pos
        odom_msg.pose.pose.orientation = self.eul_to_quat(self.theta)

        odom_msg.twist.twist.linear.x = vx
        odom_msg.twist.twist.angular.z = vth

        # Standard Covariance
        odom_msg.pose.covariance = [
            1e-3, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1e-3, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1e6, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1e6, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1e6, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1e-3]
        odom_msg.twist.covariance = odom_msg.pose.covariance

        self.odom_publisher.publish(odom_msg)

    def eul_to_quat(self, yaw):
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin(yaw / 2.0)
        q.w = math.cos(yaw / 2.0)
        return q

def main(args=None):
    rclpy.init(args=args)
    bridge = SerialBridge()
    rclpy.spin(bridge)
    bridge.serial_port.close()
    bridge.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
