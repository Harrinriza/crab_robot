import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool  
from gpiozero import DistanceSensor
from time import sleep

# Constants 
TRIG_PIN = 23  
ECHO_PIN = 24 
DANGER_THRESHOLD_CM = 10.0  
                           
PUBLISH_RATE_HZ = 10.0      

class UltrasonicNode(Node):
    def __init__(self):
        super().__init__('ultrasonic_node')
        
        self.publisher_ = self.create_publisher(Bool, '/safety/ultrasonic_warning', 10)
        
        try:
            self.sensor = DistanceSensor(echo=ECHO_PIN, trigger=TRIG_PIN)
            self.get_logger().info(f"Successfully connected to ultrasonic sensor (Trig:{TRIG_PIN}, Echo:{ECHO_PIN})")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize DistanceSensor: {e}")
            self.get_logger().warn("GPIO pins might not be set. Is 'gpiozero' installed?")
            self.sensor = None
            return

        # ROS 2 timer instead of a 'while True' loop
        self.timer_ = self.create_timer(1.0 / PUBLISH_RATE_HZ, self.timer_callback)

    def timer_callback(self):
        if self.sensor is None:
            return
            
        distance_cm = self.sensor.distance * 100
        msg = Bool()

        if distance_cm < DANGER_THRESHOLD_CM:
            # DANGER! Publish True
            msg.data = True
            self.get_logger().warn(f"DANGER! Object detected at {distance_cm:.1f} cm")
        else:
            # Path is clear. Publish False
            msg.data = False
            # self.get_logger().info(f"Path clear. Distance: {distance_cm:.1f} cm")
        
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    ultrasonic_node = UltrasonicNode()
    
    try:
        rclpy.spin(ultrasonic_node)
    except KeyboardInterrupt:
        ultrasonic_node.get_logger().info('Keyboard interrupt, stopping node.')
    finally:
        ultrasonic_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
