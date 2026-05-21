#!/usr/bin/env python3
"""Eye-in-Hand 手眼标定脚本 - 4x4棋盘格版本
支持预览模式手动调整 + 实时检测 + 自动标定
"""

import argparse
import importlib
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# 路径配置
PROJECT_ROOT = Path(__file__).resolve().parent
for p in [PROJECT_ROOT,
          PROJECT_ROOT / "xcoresdk_python-v0.6.0",
          PROJECT_ROOT / "xcoresdk_python-v0.6.0/example",
          Path("/home/shelf"),
          Path("/home/shelf/xcoresdk_python-v0.6.0/example"),
          Path("/home/shelf/GRCNN")]:
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import setup_path
except ImportError:
    pass


def _load_sdk():
    platform = {"nt": "windows", "posix": "linux"}.get(os.name)
    if not platform:
        raise ImportError("不支持的操作系统")
    try:
        return importlib.import_module(f"Release.{platform}.xCoreSDK_python")
    except ImportError:
        sdk_path = Path("/home/shelf/xcoresdk_python-v0.6.0/Release/linux")
        if str(sdk_path) not in sys.path:
            sys.path.insert(0, str(sdk_path))
        import xCoreSDK_python
        return xCoreSDK_python

xCoreSDK = _load_sdk()
import pyrealsense2 as rs


class Camera:
    """基于 pyrealsense2 的 RealSense D415/D435 相机类"""

    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.profile = None
        self.align = rs.align(rs.stream.color)
        self.intrinsics = np.array([
            [615.0, 0.0, 320.0],
            [0.0, 615.0, 240.0],
            [0.0, 0.0, 1.0]
        ])

    def start(self):
        """启动相机"""
        if self.profile is None:
            self.profile = self.pipeline.start(self.config)
            color_profile = self.profile.get_stream(rs.stream.color)
            intr = color_profile.as_video_stream_profile().get_intrinsics()
            self.intrinsics = np.array([
                [intr.fx, 0.0, intr.ppx],
                [0.0, intr.fy, intr.ppy],
                [0.0, 0.0, 1.0]
            ])

    def get_data(self):
        """获取颜色和深度图"""
        if self.profile is None:
            self.start()

        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            return None, None

        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        return color_image, depth_image

    def stop(self):
        """停止相机"""
        if self.profile is not None:
            try:
                self.pipeline.stop()
            except:
                pass
            self.profile = None

    def __del__(self):
        self.stop()


@dataclass
class Config:
    board_cols: int = 4
    board_rows: int = 4
    square_size: float = 0.015
    num_poses: int = 30
    settle_time: float = 1.5
    speed: float = 50.0
    zone: float = 5.0
    timeout: float = 60.0
    output_dir: str = "calibration_results_4x4"

    @property
    def board_shape(self):
        return (self.board_cols, self.board_rows)


@dataclass
class CalibData:
    robot_poses: List[np.ndarray] = field(default_factory=list)
    camera_poses: List[np.ndarray] = field(default_factory=list)
    images: List[np.ndarray] = field(default_factory=list)

    def __len__(self):
        return len(self.robot_poses)


def pose_to_matrix(pos, euler):
    """将位置和欧拉角转换为4x4齐次变换矩阵"""
    rx, ry, rz = euler
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    T = np.eye(4)
    T[:3,:3] = Rz @ Ry @ Rx
    T[:3,3] = pos
    return T


def matrix_to_pose(T):
    """将4x4齐次变换矩阵转换为位置和欧拉角"""
    pos = T[:3,3].copy()
    R = T[:3,:3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        rx = np.arctan2(R[2,1], R[2,2])
        ry = np.arctan2(-R[2,0], sy)
        rz = np.arctan2(R[1,0], R[0,0])
    else:
        rx = np.arctan2(-R[1,2], R[1,1])
        ry = np.arctan2(-R[2,0], sy)
        rz = 0
    return pos, np.array([rx, ry, rz])


class RokaeRobot:
    """Rokae 机器人控制类"""
    def __init__(self, ip: str, local_ip: Optional[str], cfg: Config):
        self.cfg = cfg
        self.ec = {}
        self.current_pose = np.zeros(6)
        self.robot = xCoreSDK.xMateRobot(ip, local_ip) if local_ip else xCoreSDK.xMateRobot(ip)
        self._init()

    def _init(self):
        r, ec = self.robot, self.ec
        r.setOperateMode(xCoreSDK.OperateMode.manual, ec)
        r.setPowerState(True, ec)
        r.setMotionControlMode(xCoreSDK.MotionControlMode.NrtCommandMode, ec)
        r.setDefaultSpeed(self.cfg.speed, ec)
        r.setDefaultZone(self.cfg.zone, ec)
        r.moveReset(ec)

    def wait_idle(self):
        """等待机械臂停止运动"""
        deadline = time.time() + self.cfg.timeout
        # 先等待一小段时间，让运动开始
        time.sleep(0.1)

        last_state = None
        while time.time() < deadline:
            try:
                state = self.robot.operationState(self.ec)
                # 打印状态变化（调试用）
                if state != last_state:
                    last_state = state
                    # state_name = str(state).split('.')[-1] if state else 'unknown'
                    # print(f"  机器人状态: {state_name}")

                if state in (xCoreSDK.OperationState.idle, xCoreSDK.OperationState.unknown):
                    # 再次确认确实是空闲状态
                    time.sleep(0.1)
                    state2 = self.robot.operationState(self.ec)
                    if state2 in (xCoreSDK.OperationState.idle, xCoreSDK.OperationState.unknown):
                        return
            except Exception as e:
                pass
            time.sleep(0.05)
        raise TimeoutError("运动超时")

    def move_linear(self, pose):
        """直线运动到指定位姿"""
        r, ec = self.robot, self.ec
        # 先停止当前运动
        try:
            r.stop(ec)
        except:
            pass
        time.sleep(0.1)  # 等待停止完成
        r.moveReset(ec)

        # 创建运动命令
        cart = xCoreSDK.CartesianPosition(list(pose))
        cmd = xCoreSDK.MoveLCommand(cart, self.cfg.speed, self.cfg.zone)
        cmd_id = xCoreSDK.PyString()

        # 添加并执行新命令
        r.moveAppend([cmd], cmd_id, ec)
        r.moveStart(ec)

        # 等待运动完成
        try:
            self.wait_idle()
        except TimeoutError:
            print(f"  警告: 运动超时，机械臂可能未到达目标")
            raise

        # 更新当前位姿
        self.current_pose = np.array(pose)

    def move_joint(self, joint_angles, speed=None):
        """关节空间运动"""
        r, ec = self.robot, self.ec
        r.stop(ec)
        r.moveReset(ec)
        if speed is None:
            speed = self.cfg.speed
        cmd = xCoreSDK.MoveJCommand(list(joint_angles), speed, self.cfg.zone)
        cmd_id = xCoreSDK.PyString()
        r.moveAppend([cmd], cmd_id, ec)
        r.moveStart(ec)
        self.wait_idle()

    def update_current_pose(self):
        """更新当前位姿（从机器人读取）"""
        r, ec = self.robot, self.ec
        try:
            # 获取当前笛卡尔位姿
            pose_data = r.getCartesianPosition(ec)
            if pose_data and hasattr(pose_data, 'vector'):
                self.current_pose = np.array(pose_data.vector)
        except:
            pass

    def get_pose_matrix(self):
        """获取当前位姿的4x4矩阵"""
        self.update_current_pose()
        return pose_to_matrix(self.current_pose[:3], self.current_pose[3:6])

    def shutdown(self):
        try:
            self.robot.stop(self.ec)
        except:
            pass


class ChessboardDetector:
    """4x4棋盘格检测器"""
    def __init__(self, cfg: Config, intrinsics: np.ndarray):
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.dist = np.zeros(5)
        self.obj_pts = np.zeros((cfg.board_rows * cfg.board_cols, 3), np.float32)
        self.obj_pts[:,:2] = np.mgrid[0:cfg.board_cols, 0:cfg.board_rows].T.reshape(-1,2)
        self.obj_pts *= cfg.square_size

    def detect(self, img):
        """检测棋盘格角点"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # 更强的对比度增强
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)

        # 尝试多种检测参数
        flags_list = [
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
            cv2.CALIB_CB_ADAPTIVE_THRESH,
            cv2.CALIB_CB_NORMALIZE_IMAGE,
            0
        ]

        found, corners = False, None
        for flags in flags_list:
            found, corners = cv2.findChessboardCorners(gray, self.cfg.board_shape, None, flags)
            if found:
                break

        if not found:
            return False, None, None

        # 亚像素级角点优化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)

        # PnP求解
        ok, rvec, tvec = cv2.solvePnP(self.obj_pts, corners, self.intrinsics, self.dist)
        if not ok:
            return False, corners, None

        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4)
        T[:3,:3] = R
        T[:3,3] = tvec.flatten()
        return True, corners, T

    def draw(self, img, corners, found):
        vis = img.copy()
        if corners is not None:
            cv2.drawChessboardCorners(vis, self.cfg.board_shape, corners, found)
        return vis


def generate_poses(center, num, pos_range=0.05, rot_range=0.20):
    """生成围绕中心的标定位姿（小幅度运动）"""
    poses = [center.copy()]
    np.random.seed(42)
    for i in range(num - 1):
        p = center.copy()
        # 小幅度位置变化
        p[0] += np.random.uniform(-pos_range, pos_range)
        p[1] += np.random.uniform(-pos_range, pos_range)
        p[2] += np.random.uniform(-pos_range/2, pos_range/2)
        # 小幅度角度变化
        p[3] += np.random.uniform(-rot_range, rot_range)
        p[4] += np.random.uniform(-rot_range, rot_range)
        p[5] += np.random.uniform(-rot_range/2, rot_range/2)
        poses.append(p)
    return poses


def calibrate(data: CalibData, method=cv2.CALIB_HAND_EYE_TSAI):
    """执行Eye-in-Hand手眼标定"""
    R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
    for rp, cp in zip(data.robot_poses, data.camera_poses):
        R_g2b.append(rp[:3,:3])
        t_g2b.append(rp[:3,3].reshape(3,1))
        R_t2c.append(cp[:3,:3])
        t_t2c.append(cp[:3,3].reshape(3,1))

    R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
    T = np.eye(4)
    T[:3,:3] = R
    T[:3,3] = t.flatten()
    return T


def validate(data: CalibData, T_c2g):
    """验证标定结果"""
    if len(data) < 2:
        return float('inf')
    T_t2b = data.robot_poses[0] @ T_c2g @ data.camera_poses[0]
    errs = []
    for rp, cp in zip(data.robot_poses, data.camera_poses):
        T_c2b = rp @ T_c2g
        T_pred = np.linalg.inv(T_c2b) @ T_t2b
        errs.append(np.linalg.norm(T_pred[:3,3] - cp[:3,3]))
    return np.mean(errs)


def draw_status(img, text, pos, color=(0,255,0)):
    """在图像上绘制状态文本"""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def draw_result_panel(img, T_c2g, error):
    """绘制标定结果面板"""
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (w-350, 10), (w-10, 280), (30,30,30), -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)

    pos, euler = matrix_to_pose(T_c2g)
    x0, y = w - 340, 40
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(img, "=== Calibration Result ===", (x0, y), font, 0.6, (0,255,255), 2)
    y += 35
    cv2.putText(img, "Camera -> Gripper:", (x0, y), font, 0.5, (200,200,200), 1)
    y += 28
    cv2.putText(img, f"X: {pos[0]*1000:+.1f} mm", (x0, y), font, 0.55, (100,200,255), 1)
    y += 24
    cv2.putText(img, f"Y: {pos[1]*1000:+.1f} mm", (x0, y), font, 0.55, (100,255,100), 1)
    y += 24
    cv2.putText(img, f"Z: {pos[2]*1000:+.1f} mm", (x0, y), font, 0.55, (255,100,100), 1)
    y += 30
    cv2.putText(img, f"Rx: {np.degrees(euler[0]):+.1f} deg", (x0, y), font, 0.5, (180,180,255), 1)
    y += 22
    cv2.putText(img, f"Ry: {np.degrees(euler[1]):+.1f} deg", (x0, y), font, 0.5, (180,255,180), 1)
    y += 22
    cv2.putText(img, f"Rz: {np.degrees(euler[2]):+.1f} deg", (x0, y), font, 0.5, (255,180,180), 1)
    y += 30
    cv2.putText(img, f"Error: {error*1000:.2f} mm", (x0, y), font, 0.6, (0,255,0), 2)


def save_pose_to_file(pose, filename="current_pose.txt"):
    """保存当前位姿到文件"""
    with open(filename, 'w') as f:
        f.write(f"{pose[0]:.6f} {pose[1]:.6f} {pose[2]:.6f} ")
        f.write(f"{pose[3]:.6f} {pose[4]:.6f} {pose[5]:.6f}")
    print(f"位姿已保存到: {filename}")


def load_pose_from_file(filename="current_pose.txt"):
    """从文件加载位姿"""
    try:
        with open(filename, 'r') as f:
            vals = list(map(float, f.read().split()))
            if len(vals) == 6:
                return np.array(vals)
    except:
        pass
    return None


def preview_mode(camera, detector, robot, output_dir):
    """预览模式：手动调整机械臂，检测棋盘格"""
    print("\n" + "="*50)
    print("预览模式 - 手动调整机械臂")
    print("="*50)
    print("按键说明:")
    print("  [S] 保存当前位姿为中心点")
    print("  [L] 加载保存的位姿")
    print("  [C] 开始自动标定")
    print("  [ESC] 退出")
    print("="*50 + "\n")

    center_pose = None
    saved_pose = load_pose_from_file(str(output_dir / "calibration_center.txt"))

    if saved_pose is not None:
        print(f"找到保存的中心位姿: {saved_pose}")

    cv2.namedWindow("Preview Mode", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Preview Mode", 960, 540)

    while True:
        color_img, _ = camera.get_data()
        if color_img is None:
            print("无法获取相机图像")
            time.sleep(0.1)
            continue

        found, corners, board_pose = detector.detect(color_img)
        vis = detector.draw(color_img, corners, found)

        # 更新当前位姿
        robot.update_current_pose()
        current_pose = robot.current_pose

        # 绘制状态信息
        y = 30
        draw_status(vis, "[S] Save pose as center", (20, y), (0, 200, 255))
        y += 30
        draw_status(vis, f"[L] Load center (exists: {saved_pose is not None})", (20, y), (0, 200, 255))
        y += 30
        draw_status(vis, "[C] Start auto calibration", (20, y), (0, 255, 200))
        y += 30
        draw_status(vis, "[ESC] Exit", (20, y), (200, 200, 200))

        # 检测状态
        status_color = (0, 255, 0) if found else (0, 0, 255)
        status_text = "BOARD DETECTED" if found else "BOARD NOT FOUND"
        draw_status(vis, status_text, (20, y + 30), status_color)

        # 当前位姿
        y = 200
        draw_status(vis, f"X: {current_pose[0]:.4f} Y: {current_pose[1]:.4f} Z: {current_pose[2]:.4f}", (20, y), (150, 150, 150))
        y += 30
        draw_status(vis, f"Rx: {current_pose[3]:.3f} Ry: {current_pose[4]:.3f} Rz: {current_pose[5]:.3f}", (20, y), (150, 150, 150))

        # 如果检测到棋盘格，显示距离
        if found and board_pose is not None:
            dist = np.linalg.norm(board_pose[:3,3])
            draw_status(vis, f"Distance: {dist*100:.1f} cm", (20, y + 30), (255, 255, 0))

        cv2.imshow("Preview Mode", vis)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            print("退出预览模式")
            cv2.destroyWindow("Preview Mode")
            return None

        elif key == ord('s') or key == ord('S'):
            center_pose = current_pose.copy()
            save_pose_to_file(center_pose, str(output_dir / "calibration_center.txt"))
            saved_pose = center_pose
            print(f"已保存中心位姿: {center_pose}")
            time.sleep(0.5)

        elif key == ord('l') or key == ord('L'):
            if saved_pose is not None:
                print(f"加载中心位姿: {saved_pose}")
                try:
                    robot.move_linear(saved_pose)
                    center_pose = saved_pose
                except Exception as e:
                    print(f"运动失败: {e}")
            else:
                print("没有保存的位姿")
            time.sleep(0.5)

        elif key == ord('c') or key == ord('C'):
            if not found:
                print("警告: 当前未检测到棋盘格，可能无法正常标定")
                response = input("是否继续? (y/n): ")
                if response.lower() != 'y':
                    continue

            if center_pose is None:
                center_pose = current_pose.copy()
                print(f"使用当前位姿作为中心: {center_pose}")

            cv2.destroyWindow("Preview Mode")
            return center_pose


def main():
    parser = argparse.ArgumentParser(description="Eye-in-Hand 手眼标定 - 4x4棋盘格版本")
    parser.add_argument("--ip", required=True, help="机器人IP")
    parser.add_argument("--local-ip", help="本地IP")
    parser.add_argument("--square-size", type=float, default=0.015,
                        help="棋盘格方格尺寸(米)，默认15mm")
    parser.add_argument("--num-poses", type=int, default=12,
                        help="标定位姿数量")
    parser.add_argument("--speed", type=float, default=50.0,
                        help="运动速度，默认50")
    parser.add_argument("--output", default="calibration_results_4x4",
                        help="输出目录")
    parser.add_argument("--preview", action="store_true",
                        help="启动预览模式，手动调整后开始标定")
    args = parser.parse_args()

    cfg = Config(
        board_cols=4,
        board_rows=4,
        square_size=args.square_size,
        num_poses=args.num_poses,
        speed=args.speed,
        output_dir=args.output
    )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*50)
    print("Eye-in-Hand 手眼标定 - 4x4棋盘格版本")
    print("="*50)
    print(f"棋盘格: {cfg.board_cols}x{cfg.board_rows} ({cfg.square_size*1000:.1f}mm 方格)")
    print(f"标定位姿数: {cfg.num_poses}")
    print(f"运动速度: {cfg.speed}")
    print(f"输出目录: {output_dir}")
    print("="*50)

    print("\n初始化机器人...")
    robot = RokaeRobot(args.ip, args.local_ip, cfg)

    print("初始化相机...")
    camera = Camera()
    detector = ChessboardDetector(cfg, camera.intrinsics)

    # 预览模式
    if args.preview:
        center_pose = preview_mode(camera, detector, robot, output_dir)
        if center_pose is None:
            print("预览模式退出")
            robot.shutdown()
            camera.stop()
            cv2.destroyAllWindows()
            return
    else:
        # 使用默认中心位姿
        center_pose = np.array([0.4, 0.0, 0.35, math.pi, 0, 0])
        print("\n使用默认中心位姿")
        print("提示: 使用 --preview 参数可以先手动调整")

    data = CalibData()
    poses = generate_poses(center_pose, cfg.num_poses)

    print(f"\n开始自动标定，共 {len(poses)} 个位姿")
    print("按 ESC 可随时退出\n")

    cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibration", 960, 540)

    try:
        # === 阶段1：数据采集 ===
        for i, target in enumerate(poses):
            # 显示当前状态
            color_img, _ = camera.get_data()
            found, corners, _ = detector.detect(color_img)
            vis = detector.draw(color_img, corners, found)
            draw_status(vis, f"Moving to pose {i+1}/{len(poses)}...", (20, 40), (255,255,0))
            draw_status(vis, f"Captured: {len(data)}", (20, 80), (0,255,0))
            cv2.imshow("Calibration", vis)
            if cv2.waitKey(1) == 27:
                print("用户中断")
                break

            # 移动机械臂
            print(f"[{i+1}/{len(poses)}] 移动中...")
            try:
                robot.move_linear(target)
            except Exception as e:
                print(f"  运动失败: {e}")
                continue

            time.sleep(cfg.settle_time)

            # 采集并显示
            for attempt in range(5):  # 增加尝试次数
                color_img, _ = camera.get_data()
                found, corners, board_pose = detector.detect(color_img)
                vis = detector.draw(color_img, corners, found)

                status = "DETECTED" if found else "NOT FOUND"
                color = (0,255,0) if found else (0,0,255)
                draw_status(vis, f"Pose {i+1}/{len(poses)}: {status}", (20, 40), color)
                draw_status(vis, f"Captured: {len(data)}", (20, 80), (0,255,0))

                if found and board_pose is not None:
                    dist = np.linalg.norm(board_pose[:3,3])
                    draw_status(vis, f"Distance: {dist*100:.1f} cm", (20, 120), (255,255,0))

                cv2.imshow("Calibration", vis)
                key = cv2.waitKey(200 if not found else 50)
                if key == 27:
                    break

                if found and board_pose is not None:
                    data.robot_poses.append(robot.get_pose_matrix())
                    data.camera_poses.append(board_pose)
                    data.images.append(color_img.copy())
                    cv2.imwrite(str(output_dir / f"capture_{len(data):03d}.png"), vis)
                    print(f"  ✓ 采集成功 (共 {len(data)} 帧)")
                    break
                else:
                    print(f"  尝试 {attempt+1}/5 未检测到")
                    time.sleep(0.2)

        print(f"\n数据采集完成: {len(data)} 帧")

        # === 阶段2：标定 ===
        if len(data) < 3:
            print("数据不足，无法标定")
            return

        print("\n执行标定...")
        methods = [
            (cv2.CALIB_HAND_EYE_TSAI, "Tsai"),
            (cv2.CALIB_HAND_EYE_PARK, "Park"),
            (cv2.CALIB_HAND_EYE_HORAUD, "Horaud"),
        ]

        best_T, best_err, best_name = None, float('inf'), ""
        for method, name in methods:
            try:
                T = calibrate(data, method)
                err = validate(data, T)
                print(f"  {name}: {err*1000:.2f} mm")
                if err < best_err:
                    best_T, best_err, best_name = T, err, name
            except Exception as e:
                print(f"  {name}: 失败 ({e})")

        if best_T is None:
            print("标定失败")
            return

        # 保存结果
        np.savetxt(output_dir / "T_cam2gripper.txt", best_T, fmt="%.8f")
        pos, euler = matrix_to_pose(best_T)
        with open(output_dir / "result.txt", 'w') as f:
            f.write(f"=== Eye-in-Hand 标定结果 (4x4棋盘格) ===\n\n")
            f.write(f"Method: {best_name}\n")
            f.write(f"Error: {best_err*1000:.2f} mm\n")
            f.write(f"Frames: {len(data)}\n")
            f.write(f"Chessboard: 4x4 ({cfg.square_size*1000:.1f}mm square)\n")
            f.write(f"Center pose: {center_pose}\n\n")
            f.write(f"Position (mm): {pos[0]*1000:.2f}, {pos[1]*1000:.2f}, {pos[2]*1000:.2f}\n")
            f.write(f"Rotation (deg): {np.degrees(euler[0]):.2f}, {np.degrees(euler[1]):.2f}, {np.degrees(euler[2]):.2f}\n")

        print(f"\n{'='*50}")
        print(f"标定成功! 方法: {best_name}, 误差: {best_err*1000:.2f} mm")
        print(f"结果保存至: {output_dir}")
        print(f"{'='*50}")

        # === 阶段3：可视化结果 ===
        print("\n显示标定结果（按任意键退出）...")
        while True:
            color_img, _ = camera.get_data()
            found, corners, board_pose = detector.detect(color_img)
            vis = detector.draw(color_img, corners, found)

            # 绘制结果面板
            draw_result_panel(vis, best_T, best_err)

            if found and board_pose is not None:
                T_c2g = best_T
                T_g2b = robot.get_pose_matrix()
                T_t2b = T_g2b @ T_c2g @ board_pose
                board_in_base = T_t2b[:3, 3]

                draw_status(vis, "Board in Robot Base:", (20, 40), (255,255,0))
                draw_status(vis, f"X: {board_in_base[0]*1000:.1f} mm", (20, 75), (100,200,255))
                draw_status(vis, f"Y: {board_in_base[1]*1000:.1f} mm", (20, 105), (100,255,100))
                draw_status(vis, f"Z: {board_in_base[2]*1000:.1f} mm", (20, 135), (255,100,100))
            else:
                draw_status(vis, "Move camera to see board", (20, 40), (0,0,255))

            cv2.imshow("Calibration", vis)
            if cv2.waitKey(30) != -1:
                break

    finally:
        robot.shutdown()
        camera.stop()
        cv2.destroyAllWindows()
        print("程序结束")


if __name__ == "__main__":
    main()
