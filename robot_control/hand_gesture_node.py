import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose2D, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from ament_index_python.packages import get_package_share_directory
import cv2
import mediapipe as mp
import numpy as np
import math
import os
import heapq
from gpiozero import Servo 
from time import sleep      

# Config
CAM_URL = "http://192.168.1.2/mjpg/video.mjpg"
OPENCV_FPS = 30.0           

FRAME_WIDTH = 2048           
FRAME_HEIGHT = 1536          
METERS_PER_PIXEL = 0.0015   
BLOCK_SIZE = 80             

# Target Locations
SHELTER_X_M = 2.022
SHELTER_Y_M = 0.137
ARRIVAL_THRESHOLD_METERS = 0.15

# PD Controller
ANGULAR_KP = 0.5 
ANGULAR_KD = 3 
LINEAR_SPEED_MAX = 0.1 
LINEAR_KP = 0.8          
PIVOT_THRESHOLD = 0.35   
LOOKAHEAD_STEPS = 2

class HandGestureNode(Node):
    def __init__(self):
        super().__init__('hand_gesture_node')
        
        self.pose_subscriber_ = self.create_subscription(
                Odometry, '/odometry/filtered', self.pose_callback, 10)
            
        self.intent_publisher_ = self.create_publisher(Twist, '/cmd_vel_intent', 10)
        
          
        self.robot_pose = None
        self.prev_angle_error = 0.0 
        self.is_tracking = False 
        self.has_warned_pose = False

        # Gripper Setup
        self.has_arrived = False 
        self.servo = None
        try:
            self.servo = Servo(12, min_pulse_width=0.0009, max_pulse_width=0.0021, initial_value=-1)
            sleep(0.5)
            self.servo.value = None
        except Exception: pass

        # Load grid map
        self.occupancy_grid = None
        self.rows = 0
        self.cols = 0
        try:
            pkg_share = get_package_share_directory('robot_control')
            map_path = os.path.join(pkg_share, 'obstacles.npy')
            self.occupancy_grid = np.load(map_path)
            self.rows, self.cols = self.occupancy_grid.shape
            self.get_logger().info(f"Map Loaded: {self.rows}x{self.cols}")
        except Exception as e:
            self.get_logger().error(f"Map Load Error: {e}")

        # Vision
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.3)
        
        self.cap = cv2.VideoCapture(CAM_URL)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        self.timer_ = self.create_timer(1.0 / OPENCV_FPS, self.control_loop)
        self.get_logger().info(f"Hand Gesture Node Started (High Res: {FRAME_WIDTH}x{FRAME_HEIGHT})")

    def pose_callback(self, msg: Odometry):
        p = Pose2D()
        p.x = msg.pose.pose.position.x
        p.y = msg.pose.pose.position.y
        p.theta = self.quat_to_eul(msg.pose.pose.orientation)
        self.robot_pose = p 

    def run_astar(self, start, goal):
        if self.occupancy_grid is None: return []
        rows, cols = self.occupancy_grid.shape

        # Euclidean Heuristic 
        def heuristic(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])
        
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

        open_heap = []
        heapq.heappush(open_heap, (heuristic(start, goal), 0, start))
        came_from = {}
        g_score = {start: 0}
        closed = set()

        while open_heap:
            _, g, current = heapq.heappop(open_heap)
            if current in closed: continue
            if current == goal:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            closed.add(current)
            for dr, dc in neighbors:
                neighbor = (current[0] + dr, current[1] + dc)
                if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols:
                    if self.occupancy_grid[neighbor[0], neighbor[1]] == 0:
                        if neighbor not in closed:
                            move_cost = math.hypot(dr, dc)
                            tentative_g = g + move_cost
                            
                            if tentative_g < g_score.get(neighbor, float('inf')):
                                g_score[neighbor] = tentative_g
                                f = tentative_g + heuristic(neighbor, goal)
                                came_from[neighbor] = current
                                heapq.heappush(open_heap, (f, tentative_g, neighbor))
        return []

    def control_loop(self):
        ret, frame = self.cap.read(); 
        if not ret or frame is None: return

        if frame.shape[1] != FRAME_WIDTH: frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
      
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        intent_msg = Twist()
        
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            wrist = hand.landmark[0]
            
            tips = [8, 12, 16, 20]; pips = [6, 10, 14, 18] 
            count = sum(1 for t, p in zip(tips, pips) if math.hypot(hand.landmark[t].x - wrist.x, hand.landmark[t].y - wrist.y) > math.hypot(hand.landmark[p].x - wrist.x, hand.landmark[p].y - wrist.y))
            gesture = "OPEN_PALM" if count >= 4 else "FIST" if count == 0 else "OTHER"

            lm = hand.landmark
            avg_x = sum(l.x for l in lm) / len(lm)
            avg_y = sum(l.y for l in lm) / len(lm)
            
            col_px = int(avg_x * FRAME_WIDTH)   
            row_px = int(avg_y * FRAME_HEIGHT)  
            
            hand_x_m = row_px * METERS_PER_PIXEL 
            hand_y_m = col_px * METERS_PER_PIXEL 

            if self.robot_pose:
                target_x_m, target_y_m = None, None
                if gesture == "OPEN_PALM":
                    target_x_m, target_y_m = hand_x_m, hand_y_m
                    self.has_arrived = False
                elif gesture == "FIST":
                    target_x_m, target_y_m = SHELTER_X_M, SHELTER_Y_M

                if target_x_m is not None:
                    start_grid = self.world_to_grid(self.robot_pose.x, self.robot_pose.y)
                    end_grid = self.world_to_grid(target_x_m, target_y_m)
                    
                    # self.get_logger().info(f"DETECTED HAND at Grid: {end_grid} (Row, Col)")

                    path = self.run_astar(start_grid, end_grid)

                    # self.get_logger().info(f"Robot: {start_grid} -> Hand: {end_grid}")

                    if path and len(path) > 1:
                        target_idx = min(len(path) - 1, LOOKAHEAD_STEPS)
                        target_grid = path[target_idx]
                        # self.get_logger().info(f"Path Len: {len(path)} | Lookahead Idx: {target_idx} | Target Grid: {target_grid}")
                        tx_m, ty_m = self.grid_to_world(target_grid[0], target_grid[1])
                    else:
                        tx_m, ty_m = target_x_m, target_y_m

                    dist = math.hypot(target_x_m - self.robot_pose.x, target_y_m - self.robot_pose.y)
                    angle_to_target = math.atan2(ty_m - self.robot_pose.y, tx_m - self.robot_pose.x)

                    if dist <= ARRIVAL_THRESHOLD_METERS:
                        intent_msg.linear.x = 0.0; intent_msg.angular.z = 0.0
                        self.is_tracking = False
                        
                        if not self.has_arrived:
                            self.get_logger().info(f"Arrived at target, activating gripper.")
                        
                            if self.servo:
                                self.servo.max()  # Open
                                sleep(1)
                                self.servo.min()  # Close
                                sleep(1)
                                self.servo.value = None
                        
                            self.has_arrived = True
                    else:
                        angle_err = angle_to_target - self.robot_pose.theta
                        while angle_err > math.pi: angle_err -= 2*math.pi
                        while angle_err < -math.pi: angle_err += 2*math.pi

                        if not self.is_tracking:
                            self.prev_angle_error = angle_err
                            self.is_tracking = True
                        derivative = angle_err - self.prev_angle_error
                        self.prev_angle_error = angle_err

                        if abs(angle_err) < 0.2:
                            angle_err = 0.0
                            derivative = 0.0


                        turn = (ANGULAR_KP * angle_err) + (ANGULAR_KD * derivative)

                        turn = max(min(turn, 0.8), -0.8)
                        if turn > 0: turn += 0.2
                        elif turn < 0: turn -= 0.2
                        intent_msg.angular.z = float(turn)

                        if abs(angle_err) > PIVOT_THRESHOLD: intent_msg.linear.x = 0.0
                        else: intent_msg.linear.x = min(LINEAR_SPEED_MAX, LINEAR_KP * dist)

                    self.intent_publisher_.publish(intent_msg)

    def world_to_grid(self, x_m, y_m):
        if self.occupancy_grid is None: return (0,0)
        row_px = int(x_m / METERS_PER_PIXEL)
        col_px = int(y_m / METERS_PER_PIXEL)
        r = max(0, min(row_px // BLOCK_SIZE, self.rows - 1))
        c = max(0, min(col_px // BLOCK_SIZE, self.cols - 1))
        return (r, c)

    def grid_to_world(self, r, c):
        row_px = (r * BLOCK_SIZE) + (BLOCK_SIZE // 2)
        col_px = (c * BLOCK_SIZE) + (BLOCK_SIZE // 2)
        return row_px * METERS_PER_PIXEL, col_px * METERS_PER_PIXEL

    def quat_to_eul(self, q):
        t3 = +2.0 * (q.w * q.z + q.x * q.y)
        t4 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(t3, t4)

def main(args=None):
    rclpy.init(args=args)
    node = HandGestureNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == '__main__':
    main()
