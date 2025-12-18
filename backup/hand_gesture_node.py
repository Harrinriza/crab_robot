import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose2D
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory
import cv2
import mediapipe as mp
import numpy as np
import math
import os
from gpiozero import Servo 
from time import sleep      
from .pathfinding import AStarPathfinder

# --- Constants ---
CAM_URL = "http://192.168.1.2/mjpg/video.mjpg"
OPENCV_FPS = 30.0
FRAME_HEIGHT = 1536
FRAME_WIDTH = 2048
METERS_PER_PIXEL = 0.0015
BLOCK_SIZE = 80 

# --- Tuning ---
ARRIVAL_THRESHOLD_METERS = 0.15
ANGULAR_KP = 0.8 
ANGULAR_KD = 4 
LINEAR_SPEED = 0.1    
LOOKAHEAD_STEPS = 3

class HandGestureNode(Node):
    def __init__(self):
        super().__init__('hand_gesture_node')
        
        self.pose_subscriber_ = self.create_subscription(
            Odometry, '/odometry/filtered', self.pose_callback, 10)
        self.intent_publisher_ = self.create_publisher(Twist, '/cmd_vel_intent', 10)
        self.debug_pub_ = self.create_publisher(Image, '/path_debug_feed', 10)
        
        self.bridge = CvBridge()
        self.robot_pose = None
        self.prev_angle_error = 0.0 
        self.is_tracking = False 
        self.has_warned_pose = False

        # --- Gripper Setup ---
        self.has_arrived = False # State flag to prevent looping the gripper
        self.servo = None
        try:
            # GPIO12, adjusted pulse width for TS90A as requested
            self.servo = Servo(12, min_pulse_width=0.0009, max_pulse_width=0.0021, initial_value=-1)
            sleep(0.5)
            self.servo.value = None
            self.get_logger().info("Gripper Servo Initialized on GPIO 12")
        except Exception as e:
            self.get_logger().error(f"Could not initialize Servo: {e}")

        # --- Pathfinding Setup ---
        self.pathfinder = None
        self.obstacle_overlay = None 

        try:
            package_share_directory = get_package_share_directory('robot_control')
            map_path = os.path.join(package_share_directory, 'obstacles.npy')
            self.pathfinder = AStarPathfinder(map_path)
            
            if self.pathfinder.grid is not None:
                self.get_logger().info("Generating Obstacle Visualization...")
                self.obstacle_overlay = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                rows, cols = self.pathfinder.grid.shape
                for r in range(rows):
                    for c in range(cols):
                        if self.pathfinder.grid[r, c] == 1:
                            x = c * BLOCK_SIZE
                            y = r * BLOCK_SIZE
                            cv2.rectangle(self.obstacle_overlay, (x, y), (x+BLOCK_SIZE, y+BLOCK_SIZE), (0, 0, 255), -1)

        except Exception as e:
            self.get_logger().error(f"Map load error: {e}")

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3)
            
        self.cap = cv2.VideoCapture(CAM_URL)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        self.timer_ = self.create_timer(1.0 / OPENCV_FPS, self.timer_callback)
        self.get_logger().info("Hand Gesture Node (No Hysteresis) started.")

    def pose_callback(self, msg: Odometry):
        p = Pose2D()
        p.x = msg.pose.pose.position.x
        p.y = msg.pose.pose.position.y
        p.theta = self.quat_to_eul(msg.pose.pose.orientation)
        self.robot_pose = p 

    def detect_gesture(self, hand_landmarks):
        wrist = hand_landmarks.landmark[0]
        tips = [8, 12, 16, 20]; pips = [6, 10, 14, 18] 
        count = 0
        for tip_idx, pip_idx in zip(tips, pips):
            tip = hand_landmarks.landmark[tip_idx]
            pip = hand_landmarks.landmark[pip_idx]
            dist_wrist_to_tip = math.sqrt((tip.x - wrist.x)**2 + (tip.y - wrist.y)**2)
            dist_wrist_to_pip = math.sqrt((pip.x - wrist.x)**2 + (pip.y - wrist.y)**2)
            if dist_wrist_to_tip > dist_wrist_to_pip: count += 1
        if count >= 3: return "OPEN_PALM"
        elif count == 0: return "FIST"
        else: return "OTHER"

    def world_to_grid(self, x_m, y_m):
        row_px = int(x_m / METERS_PER_PIXEL)
        col_px = int(y_m / METERS_PER_PIXEL)
        r = max(0, min(row_px // BLOCK_SIZE, self.pathfinder.rows - 1))
        c = max(0, min(col_px // BLOCK_SIZE, self.pathfinder.cols - 1))
        return (r, c)

    def grid_to_world(self, r, c):
        row_px = (r * BLOCK_SIZE) + (BLOCK_SIZE // 2)
        col_px = (c * BLOCK_SIZE) + (BLOCK_SIZE // 2)
        return row_px * METERS_PER_PIXEL, col_px * METERS_PER_PIXEL

    def timer_callback(self):
        ret, frame = self.cap.read(); 
        if not ret: return
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        intent_msg = Twist()
        debug_img = frame.copy()

        # Draw Obstacles Overlay
        if self.obstacle_overlay is not None:
            debug_img = cv2.addWeighted(debug_img, 1.0, self.obstacle_overlay, 0.4, 0)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            gesture = self.detect_gesture(hand)
            lm = hand.landmark

            avg_x = sum(l.x for l in lm) / len(lm)
            avg_y = sum(l.y for l in lm) / len(lm)
            
            col_px = int(avg_x * FRAME_WIDTH)   
            row_px = int(avg_y * FRAME_HEIGHT)  

            hand_x_m = row_px * METERS_PER_PIXEL 
            hand_y_m = col_px * METERS_PER_PIXEL 

            if self.robot_pose is None:
                if not self.has_warned_pose:
                    self.get_logger().warn("Waiting for EKF pose...")
                    self.has_warned_pose = True
                return 

            # --- A* INTEGRATION (NO HYSTERESIS) ---
            
            # Always calculate path fresh
            start_grid = self.world_to_grid(self.robot_pose.x, self.robot_pose.y)
            end_grid = self.world_to_grid(hand_x_m, hand_y_m)
            
            path = self.pathfinder.find_path(start_grid, end_grid)
            
            # Logging
            if path and len(path) > 1:
                pass # self.get_logger().info(f"Path: {len(path)} steps")
            else:
                self.get_logger().warn("No Path")

            # Lookahead Logic
            if len(path) > 1:
                target_idx = min(len(path) - 1, LOOKAHEAD_STEPS)
                target_r, target_c = path[target_idx]
                target_x, target_y = self.grid_to_world(target_r, target_c)

                # Visual Debug
                for i in range(len(path)-1):
                    p1 = path[i]; p2 = path[i+1]
                    pt1 = (p1[1]*BLOCK_SIZE + BLOCK_SIZE//2, p1[0]*BLOCK_SIZE + BLOCK_SIZE//2)
                    pt2 = (p2[1]*BLOCK_SIZE + BLOCK_SIZE//2, p2[0]*BLOCK_SIZE + BLOCK_SIZE//2)
                    cv2.line(debug_img, pt1, pt2, (255, 0, 255), 2)
                
                tgt_pt = (target_c*BLOCK_SIZE + BLOCK_SIZE//2, target_r*BLOCK_SIZE + BLOCK_SIZE//2)
                cv2.circle(debug_img, tgt_pt, 6, (0, 255, 0), -1)
            else:
                target_x, target_y = hand_x_m, hand_y_m

            angle_to_target = math.atan2(target_y - self.robot_pose.y, target_x - self.robot_pose.x)
            # --- END A* INTEGRATION ---

            if gesture == "OPEN_PALM":
                dist_to_final = math.sqrt((hand_x_m - self.robot_pose.x)**2 + (hand_y_m - self.robot_pose.y)**2)
                
                if dist_to_final <= ARRIVAL_THRESHOLD_METERS:
                    intent_msg.linear.x = 0.0; intent_msg.angular.z = 0.0
                    self.intent_publisher_.publish(intent_msg)
                    self.is_tracking = False 
                    
                    if not self.has_arrived:
                        self.get_logger().info(f"Arrived at Target (Dist: {dist_to_final:.2f}m). Activating Gripper.")
                        
                        if self.servo:
                            try:
                                # Execute user's sequence
                                self.servo.max()  # Open
                                sleep(1)
                                self.servo.min()  # Close
                                sleep(1)
                                self.servo.value = None

                            except Exception as e:
                                self.get_logger().error(f"Servo Error: {e}")
                        
                        self.has_arrived = True

                else:
                    angle_err = angle_to_target - self.robot_pose.theta
                    while angle_err > math.pi: angle_err -= 2 * math.pi
                    while angle_err < -math.pi: angle_err += 2 * math.pi

                    if not self.is_tracking:
                        self.prev_angle_error = angle_err
                        self.is_tracking = True
                    derivative = angle_err - self.prev_angle_error
                    self.prev_angle_error = angle_err

                    if abs(angle_err) < 0.2: 
                        angle_err = 0.0
                        derivative = 0.0

                    raw_turn = (ANGULAR_KP * angle_err) + (ANGULAR_KD * derivative)
                    
                    MAX_TURN_SPEED = 0.8
                    if raw_turn > MAX_TURN_SPEED: raw_turn = MAX_TURN_SPEED
                    if raw_turn < -MAX_TURN_SPEED: raw_turn = -MAX_TURN_SPEED

                    MIN_TURN_KICK = 0.2
                    if raw_turn > 0: raw_turn += MIN_TURN_KICK
                    elif raw_turn < 0: raw_turn -= MIN_TURN_KICK

                    intent_msg.angular.z = float(raw_turn)

                    # Standard Threshold Logic
                    if abs(angle_err) == 0.0: 
                        intent_msg.linear.x = LINEAR_SPEED
                    elif abs(angle_err) > 0.35: 
                        intent_msg.linear.x = 0.0
                    else: 
                        intent_msg.linear.x = LINEAR_SPEED

                self.intent_publisher_.publish(intent_msg)

            elif gesture == "FIST":
                # Stop robot immediately
                intent_msg.linear.x = 0.0
                intent_msg.angular.z = 0.0
                self.intent_publisher_.publish(intent_msg)

                self.is_tracking = False
                self.get_logger().info("Fist detected! Activating gripper 3 times.")

                if self.servo:
                    try:
                        # Run gripper sequence 3 times
                        for i in range(3):
                            self.get_logger().info(f"Gripper sequence {i+1}/3")
                            self.servo.max()   # Open
                            sleep(1)
                            self.servo.min()   # Close
                            sleep(1)
                            self.servo.value = None
                        return

                    except Exception as e:
                        self.get_logger().error(f"Servo Error: {e}")

        else:
            self.is_tracking = False

        try:
            ros_img = self.bridge.cv2_to_imgmsg(debug_img, "bgr8")
            self.debug_pub_.publish(ros_img)
        except Exception: pass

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
