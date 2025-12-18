import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseWithCovarianceStamped, Quaternion
import math

# --- Constants ---
ROBOT_FRONT_ID = 6
ROBOT_BACK_ID = 7
NUMBER_SPIRALS = 10

METERS_PER_PIXEL = 0.0015

class PoseEstimatorNode(Node):
    def __init__(self):
        super().__init__('pose_estimator')

        self.subscription = self.create_subscription(
            String,
            'robotPositions',
            self.position_callback,
            10)

        self.pose_publisher_ = self.create_publisher(
            PoseWithCovarianceStamped, 
            '/camera_pose', 
            10)
        
        self.get_logger().info('Pose Estimator Node (METERS) has started.')
        self.get_logger().warn(f'Using METERS_PER_PIXEL scale: {METERS_PER_PIXEL}')

    def position_callback(self, msg):
        try:
            cleaned_str = msg.data.strip("[]")
            cleaned_str = cleaned_str.replace(";", " ")
            str_list = cleaned_str.split()
            data_array = [float(x) for x in str_list]
            
            if len(data_array) != 50:
                self.get_logger().warn(f"Malformed data, got {len(data_array)}")
                return
        except Exception as e:
            self.get_logger().error(f"Failed to parse data string: {e}")
            return

        # --- 1. Get Raw Data (Millimeters) ---
        idx_f = ROBOT_FRONT_ID * 5
        idx_b = ROBOT_BACK_ID * 5
        
        # We assume the camera sends 
        raw_long_front = data_array[idx_f + 1]      # Index 0
        raw_short_front = data_array[idx_f] # Index 1
        
        raw_long_back = data_array[idx_b + 1]
        raw_short_back = data_array[idx_b]

        if raw_short_front == -1: return

        MM_TO_M = 0.001

        # X = Short Axis (0 to 1536)
        x_meters = raw_short_front * MM_TO_M
        back_x_m = raw_short_back * MM_TO_M

        # Y = Long Axis (0 to 2048)
        y_meters = raw_long_front * MM_TO_M
        back_y_m = raw_long_back * MM_TO_M

        # atan2(y, x) means 0 degrees is along the Positive X axis.
        # Since X is "Down" (Short), 0 degrees means pointing "Down".
        dy = y_meters - back_y_m
        dx = x_meters - back_x_m
        robot_heading_rad = math.atan2(dy, dx)
        # self.get_logger().info(f'Camera Pose: x={x_meters:.2f}m, y={y_meters:.2f}m, heading={math.degrees(robot_heading_rad):.1f}°')
        
        # --- 3. Create and Publish the Message (in METERS) ---
        pose_msg = PoseWithCovarianceStamped()
        
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "odom" 
        
        pose_msg.pose.pose.position.x = x_meters
        pose_msg.pose.pose.position.y = y_meters
        pose_msg.pose.pose.position.z = 0.0
        pose_msg.pose.pose.orientation = self.eul_to_quat(robot_heading_rad)
        
        pose_msg.pose.covariance = [
            1e-2, 0.0, 0.0, 0.0, 0.0, 0.0,   # X
            0.0, 1e-2, 0.0, 0.0, 0.0, 0.0,   # Y
            0.0, 0.0, 1e6, 0.0, 0.0, 0.0,   # Z
            0.0, 0.0, 0.0, 1e6, 0.0, 0.0,   # Roll
            0.0, 0.0, 0.0, 0.0, 1e6, 0.0,   # Pitch
            0.0, 0.0, 0.0, 0.0, 0.0, 1e-2]  # Yaw
        
        self.pose_publisher_.publish(pose_msg)

    def eul_to_quat(self, yaw):
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = math.sin( yaw / 2.0)
        q.w = math.cos( yaw / 2.0)
        return q

def main(args=None):
    rclpy.init(args=args)
    pose_estimator = PoseEstimatorNode()
    rclpy.spin(pose_estimator)
    pose_estimator.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
