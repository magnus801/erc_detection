#!/usr/bin/env python3
# ──────────────────────────────────────────────────────────────────────
import rclpy
import cv2, time, json, datetime, numpy as np
from pathlib import Path
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseWithCovarianceStamped
from cv_bridge import CvBridge
from ultralytics import YOLO
import os, re
# ──────────────────────────────────────────────────────────────────────
# CONFIGURATION
MODEL_PATH = os.path.expanduser("~/Yolo_models/final_left_right_new.engine")
SNAP_DIR   = Path(os.path.expanduser("~/dhristi_errors/ERC_right_snaps"))
SNAP_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESHOLD    = 0.95
LOG_FILE          = SNAP_DIR / "erc_right_log.json"
LOG_HEADER        = "Erc Clip Detection(ERC)"
LOG_MAX_ENTRIES   = 1000        # max number of OBJECT rows to keep (header not counted)

SNAP_SIZE         = (640, 640)  # saved crop size (w,h)
TOLERANCE_PX      = 120         # centre-box tolerance
COOLDOWN_FRAMES   = 30          # frames to skip after a snap
CENTRE_OFFSET_XY  = (-150, 0)   # px offset of trigger centre

# Heartbeat logging from images even if no pose messages (0 = disabled)
HEARTBEAT_EVERY_N_IMAGES = 0
# ──────────────────────────────────────────────────────────────────────


class CameraWithLogging(Node):
    def __init__(self):
        super().__init__("camera_with_logging")

        # image subscription
        self.create_subscription(
            Image,
            "/dart_camera_front_right/pylon_ros2_camera_node_right/image/image_raw",
            self.image_cb,
            10)

        # annotated image publisher
        self.publisher = self.create_publisher(Image, "/dart_camera_front_right/annotated", 10)

        # distance subscription (from CloudToPose)
        self.create_subscription(PoseWithCovarianceStamped, "pose_cov", self.pose_cb, 10)

        # helpers / state
        self.bridge      = CvBridge()
        self.model       = YOLO(MODEL_PATH, task="segment")

        self.frame_center = None
        self.cooldown     = 0
        self.frame_times  = []
        self.frame_count  = 0
        self.start_time   = time.time()
        self.shutdown     = False

        self._y0_mm       = None
        self.y_mm         = None
        self.erc_status   = "fit"
        self.frame_seq    = 0

        # Ensure a valid JSON file exists with header preserved
        self._ensure_log_initialized()

        self.get_logger().info(f"Logging JSON to: {LOG_FILE}")
        self.get_logger().info("Camera-with-logging node initialised")

    # ────────────────────────────── JSON HELPERS ──────────────────────────────
    def _ensure_log_initialized(self):
        """Create/repair the JSON array with header as first element."""
        try:
            if LOG_FILE.exists():
                data = self._load_json_array_best_effort(LOG_FILE)
                # Rebuild if header missing or structure wrong
                if not (isinstance(data, list) and data and isinstance(data[0], str) and LOG_HEADER in data[0]):
                    objects = [x for x in (data or []) if isinstance(x, dict)]
                    self._write_json_atomic(LOG_FILE, [LOG_HEADER] + objects[-LOG_MAX_ENTRIES:])
            else:
                self._write_json_atomic(LOG_FILE, [LOG_HEADER])
        except Exception as e:
            self.get_logger().warn(f"Reinitializing log due to error: {e}")
            self._write_json_atomic(LOG_FILE, [LOG_HEADER])

    def _load_json_array_best_effort(self, path: Path):
        """Load JSON as array; tolerate trailing commas; return [] on failure."""
        try:
            txt = path.read_text(encoding="utf-8", errors="ignore").replace("\ufeff", "")
            # Remove trailing comma before closing bracket
            txt = re.sub(r',\s*\]\s*$', ']\n', txt, flags=re.S)
            data = json.loads(txt)
            if isinstance(data, list):
                return data
        except Exception:
            pass
        # Last resort: collect any objects found
        rows = []
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'\{.*?\}', raw, flags=re.S):
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    rows.append(obj)
        except Exception:
            pass
        return rows

    @staticmethod
    def _write_json_atomic(path: Path, data):
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp, path)

    # ────────────────────────────── ROS CALLBACKS ─────────────────────────────
    def pose_cb(self, msg: PoseWithCovarianceStamped):
        """Update relative distance and write a log line (heartbeat)."""
        raw_mm = msg.pose.pose.position.x  # mm (or meters, as per your publisher)
        # If you need relative distance:
        # if self._y0_mm is None:
        #     self._y0_mm = raw_mm
        # self.y_mm = raw_mm - self._y0_mm
        self.y_mm = raw_mm

        # This guarantees logging even with no snapshots
        self.log_event()

    def image_cb(self, msg: Image):
        try:
            tic = time.perf_counter()
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

            if self.frame_center is None:
                h, w = frame.shape[:2]
                dx, dy = CENTRE_OFFSET_XY
                self.frame_center = (w // 2 + dx, h // 2 + dy)
                self.get_logger().info(f"Trigger centre set to {self.frame_center}")

            results   = self.model(frame, conf=CONF_THRESHOLD)
            annotated = frame.copy()

            for r in results:
                if not (r.boxes and len(r.boxes)):
                    continue
                annotated = r.plot()

                for b in r.boxes:
                    cls_name = self.model.names[int(b.cls[0])]
                    if cls_name == "erc_fit":
                        continue

                    x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
                    bx, by = (x1 + x2) / 2, (y1 + y2) / 2

                    if (self.cooldown == 0 and
                        np.hypot(bx - self.frame_center[0],
                                 by - self.frame_center[1]) < TOLERANCE_PX):

                        # change global status, take snapshot, reset cooldown
                        self.erc_status = cls_name       # over / under
                        self.take_snapshot(
                            frame,
                            (int(x1), int(y1), int(x2), int(y2)),
                            cls_name)
                        self.cooldown = COOLDOWN_FRAMES
                        break  # only one snapshot per frame

            # Optional heartbeat from images (enable by setting HEARTBEAT_EVERY_N_IMAGES>0)
            if HEARTBEAT_EVERY_N_IMAGES and (self.frame_count % HEARTBEAT_EVERY_N_IMAGES == 0):
                self.log_event()

            # draw trigger box for preview
            cx, cy = self.frame_center
            cv2.rectangle(annotated, (cx-25, cy-25), (cx+25, cy+25), (0, 255, 0), 2)

            # preview
            cv2.imshow("Live", annotated)

            # publish annotated image
            ros_img = self.bridge.cv2_to_imgmsg(annotated, "bgr8")
            ros_img.header.stamp    = msg.header.stamp
            ros_img.header.frame_id = msg.header.frame_id
            self.publisher.publish(ros_img)

            # performance bookkeeping
            self.frame_times.append(time.perf_counter() - tic)
            self.frame_count += 1
            self.cooldown = max(0, self.cooldown - 1)

            # keyboard quit
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                self.shutdown = True

        except Exception as e:
            self.get_logger().error(f"image_cb error: {e}")

    # ────────────────────────────── SNAPSHOT + EVENT LOGGING ─────────────────
    def take_snapshot(self, frame, box_px, cls_name):
        """Save PNG and log a snapshot record."""
        x1, y1, x2, y2 = box_px
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = frame[y1:y2, x1:x2]
        crop = cv2.resize(crop, SNAP_SIZE)

        ts = time.strftime('%Y%m%d_%H%M%S')
        fname = SNAP_DIR / f"{ts}_{cls_name}.png"
        cv2.imwrite(str(fname), crop)
        self.get_logger().info(f"Snapshot saved: {fname}")

        # log with snapshot field
        self.log_event(image_name=fname.name, snapshot=True)
        self.erc_status = "fit"

    def log_event(self, *, image_name=None, snapshot=False):
        """Append one JSON object to the array (header kept), atomically."""
        now = time.time()
        ts_date = datetime.date.fromtimestamp(now).isoformat()
        ts_12   = datetime.datetime.fromtimestamp(now).strftime("%I:%M:%S %p")  # e.g., "12:33:13 PM"

        status_flag = "not ok" if self.erc_status in ("erc_over", "erc_under") else "ok"

        record = {
            "date":       ts_date,
            "timestamp":  ts_12,
            "y_mm":       self.y_mm,
            "erc_status": self.erc_status,
            "status":     status_flag,
        }
        if snapshot and image_name:
            record["snapshot"] = image_name

        # Load → append → trim → atomic write
        data = self._load_json_array_best_effort(LOG_FILE)
        if not (isinstance(data, list) and data and isinstance(data[0], str) and LOG_HEADER in data[0]):
            data = [LOG_HEADER]

        # Keep objects only after header
        header  = data[0]
        objects = [x for x in data[1:] if isinstance(x, dict)]
        objects.append(record)

        if len(objects) > LOG_MAX_ENTRIES:
            objects = objects[-LOG_MAX_ENTRIES:]

        self._write_json_atomic(LOG_FILE, [header] + objects)
        self.frame_seq += 1

    # ────────────────────────────── LIFECYCLE ────────────────────────────────
    def spin_until_shutdown(self):
        while not self.shutdown:
            rclpy.spin_once(self, timeout_sec=0.1)

    def destroy_node(self):
        super().destroy_node()
        self.get_logger().info(f"Node shut down, log at: {LOG_FILE}")


# ────────────────────────────── MAIN ──────────────────────────────
def main(args=None):
    rclpy.init(args=args)
    node = CameraWithLogging()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Keyboard interrupt received")
    except Exception as e:
        node.get_logger().error(f"Unexpected error: {e}")
    finally:
        # Ensure proper cleanup
        try:
            node.destroy_node()
        except:
            pass
        try:
            rclpy.shutdown()
        except:
            pass

if __name__ == "__main__":
    main()
