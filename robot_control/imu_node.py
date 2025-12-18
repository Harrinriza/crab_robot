import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
import smbus
import math

# ITG-3200 Registers 
ITG_ADDR = 0x68
REG_WHO_AM_I = 0x00
REG_DLPF_FS = 0x16  
REG_INT_CFG = 0x17
REG_PWR_MGM = 0x3E

# Data Registers (High byte, Low byte)
REG_GYRO_Z_H = 0x21
REG_GYRO_Z_L = 0x22

class IMUNode(Node):
    def __init__(self):
        super().__init__('imu_node')
        
        self.publisher_ = self.create_publisher(Imu, '/imu/data', 10)
        self.timer = self.create_timer(0.02, self.timer_callback) # 10 Hz

        try:
            self.bus = smbus.SMBus(1) 
            self.init_itg3200()
            self.get_logger().info("ITG-3200 Gyroscope Connected (0x68)")
        except Exception as e:
            self.get_logger().error(f"Failed to connect to I2C: {e}")
            self.bus = None

    def init_itg3200(self):
        self.bus.write_byte_data(ITG_ADDR, REG_PWR_MGM, 0x00)
        self.bus.write_byte_data(ITG_ADDR, REG_DLPF_FS, 0x18)

    def read_word_2c(self, reg):
        h = self.bus.read_byte_data(ITG_ADDR, reg)
        l = self.bus.read_byte_data(ITG_ADDR, reg + 1)
        value = (h << 8) + l
        
        if value >= 0x8000:
            return -((65535 - value) + 1)
        else:
            return value

    def timer_callback(self):
        if self.bus is None: return

        try:
            z_raw = self.read_word_2c(REG_GYRO_Z_H)
            
            degrees_per_sec = z_raw / 14.375
            radians_per_sec = degrees_per_sec * (math.pi / 180.0)

            # Create Message
            msg = Imu()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            
            msg.angular_velocity.x = 0.0
            msg.angular_velocity.y = 0.0
            msg.angular_velocity.z = radians_per_sec
            
            # only Gyro data, so I leave Accel/Orient empty
            msg.orientation_covariance[0] = -1.0
            msg.linear_acceleration_covariance[0] = -1.0
            
            #  are accurate, so low variance
            msg.angular_velocity_covariance = [
                0.001, 0.0, 0.0,
                0.0, 0.001, 0.0,
                0.0, 0.0, 0.001
            ]

            self.publisher_.publish(msg)

        except Exception as e:
            self.get_logger().warn(f"I2C Read Error: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = IMUNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
