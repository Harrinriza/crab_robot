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
        
        # ROS 2 Subscriptions & Publishers 
        self.subscription = self.create_subscription(
            String, 
            '/action', 
            self.action_listener_callback, 
            10)
            
        # This is the new publisher for odometry data
        self.odom_publisher = self.create_publisher(
            Odometry, 
            '/odom', 
            10)

        # Serial Port Setup 
        try:
            self.serial_port = serial.Serial('/dev/ttyUSB0', 9600, timeout=1)
            self.get_logger().info('Successfully connected to /dev/ttyUSB0')
        except Exception as e:
            self.get_logger().error(f'Failed to connect to /dev/ttyUSB0: {e}')
            rclpy.shutdown() # Critical failure, shutdown the node
            return

        # --- Odometry State Variables ---
        self.x_pos = 0.0      # Robot's X position (meters)
        self.y_pos = 0.0      # Robot's Y position (meters)
        self.theta = 0.0    # Robot's heading (radians)
        self.last_time = self.get_clock().now()

        # --- Serial Read Thread ---
        # We MUST read from serial in a separate thread
        # so it doesn't block the main ROS 2 spin
        self.serial_thread = threading.Thread(target=self.serial_read_loop)
        self.serial_thread.daemon = True # Thread will close when node is shut down
        self.serial_thread.start()
        self.get_logger().info('Serial read thread started.')

    def action_listener_callback(self, msg):
        """Sends motor commands TO the Arduino."""
        if self.serial_port and self.serial_port.is_open:
            command = msg.data + '\n'
            self.serial_port.write(command.encode())
            # self.get_logger().info(f'Sent to Arduino: {command.strip()}') # Uncomment for debug
        else:
            self.get_logger().warn('Cannot send command: Serial port not available.')

    def serial_read_loop(self):
        """Runs in a separate thread, continuously reading from Arduino."""
        while rclpy.ok():
            try:
                line = self.serial_port.readline().decode('utf-8').strip()
                if line:
                    # self.get_logger().info(f'Received from Arduino: {line}') # Uncomment for debug
                    
                    # Check if this is an odometry line (e.g., "O,50,51")
                    if line.startswith('O,'):
                        self.process_odometry_line(line)
                    # You could add other checks here, e.g., if line.startswith('D,'):
                    #   self.process_debug_line(line)
            except Exception as e:
                # This can happen if the Arduino is unplugged
                self.get_logger().warn(f'Error in serial read thread: {e}')
                time.sleep(1.0) # Wait a bit before retrying

    def process_odometry_line(self, line):
        """Calculates and publishes odometry from an 'O,left,right' line."""
        try:
            # Format: "O,left_ticks,right_ticks"
            parts = line.split(',')
            delta_left_ticks = int(parts[1])
            delta_right_ticks = int(parts[2])
        except Exception as e:
            self.get_logger().warn(f'Could not parse odom line: {line} | Error: {e}')
            return

        # --- Calculate Odometry (Dead Reckoning) ---
        current_time = self.get_clock().now()
        dt_sec = (current_time - self.last_time).nanoseconds / 1e9
        
        # Avoid division by zero if dt is too small (e.g., first message)
        if dt_sec < 0.0001:
            dt_sec = 0.0001 # Avoid zero, but this first calc will be off
            
        self.last_time = current_time

        # Convert ticks to meters
        dist_left_m = delta_left_ticks * METERS_PER_TICK
        dist_right_m = delta_right_ticks * METERS_PER_TICK

        # Calculate change in distance (s) and heading (theta)
        delta_s = (dist_right_m + dist_left_m) / 2.0
        delta_theta = (dist_right_m - dist_left_m) / WHEEL_BASE_M

        # Update the robot's pose
        self.x_pos += delta_s * math.cos(self.theta + delta_theta / 2.0)
        self.y_pos += delta_s * math.sin(self.theta + delta_theta / 2.0)
        self.theta += delta_theta
        
        # Keep theta between -pi and +pi
        if self.theta > math.pi:
            self.theta -= 2.0 * math.pi
        if self.theta < -math.pi:
            self.theta += 2.0 * math.pi

        # --- Calculate Velocity (Twist) ---
        vx = delta_s / dt_sec      # Linear velocity in m/s
        vth = delta_theta / dt_sec # Angular velocity in rad/s

        # --- Build the Odometry Message ---
        odom_msg = Odometry()
        odom_msg.header.stamp = current_time.to_msg()
        odom_msg.header.frame_id = "odom"
        odom_msg.child_frame_id = "base_link"

        # Set the pose
        odom_msg.pose.pose.position.x = self.x_pos
        odom_msg.pose.pose.position.y = self.y_pos
        odom_msg.pose.pose.orientation = self.eul_to_quat(self.theta)

        # Set the twist (velocity)
        odom_msg.twist.twist.linear.x = vx
        odom_msg.twist.twist.angular.z = vth

        # Set covariance (for now, simple identity)
        # The Kalman filter will use these values
        odom_msg.pose.covariance = [
            1e-3, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1e-3, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 1e6, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1e6, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 1e6, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 1e-3] # Yaw covariance
            
        odom_msg.twist.covariance = odom_msg.pose.covariance

        # Publish the message
        self.odom_publisher.publish(odom_msg)

    def eul_to_quat(self, yaw):
        """Converts a Yaw angle (in radians) to a Quaternion message."""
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
    
    # On shutdown
    bridge.get_logger().info('Shutting down, closing serial port.')
    bridge.serial_port.close()
    bridge.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
