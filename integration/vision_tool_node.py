"""On-demand vision node for the UR3e exchange selector.

This node NEVER publishes /ur3e/tool_request. Only the selector sends robot
requests after validating the correlated detection. Live use requires taught
inventory positions and a validated detector. ROI checking is optional;
without it, the physical inventory positions must be independently verified.

Detectors (--detector), all from the presence/ package:
    color   colour crosses with the shape and disk tests (presence/colour.py)
    yolo    YOLO; .pt weights with Ultralytics, .onnx with OpenCV DNN (presence/yolo.py)
    fusion  both must agree in the same place (presence/fusion.py); only PRESENT counts
Tool IDs and sticker colours: presence/tools.py (1 forceps red, 2 scissors green,
3 hemostat blue).
"""
import argparse
import json
import math
import time
from pathlib import Path

from presence.tools import ROBOT_TOOLS

TOOL_IDS = {t.name: t.id for t in ROBOT_TOOLS}  # {"forceps": 1, "scissors": 2, "hemostat": 3}
NAMES = {v: k for k, v in TOOL_IDS.items()}
FRAMES_REQUIRED = 10
DETECTION_TIMEOUT = 12.0  # shorter than the selector's 15 s timeout
STATUS_TIMEOUT = 2.0
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROIS = ROOT / "config" / "inventory_rois.json"
DEFAULT_WEIGHTS = ROOT / "runs" / "yolo" / "LAB4" / "weights" / "best.onnx"


def valid_id(n):
    return type(n) is int and n in NAMES


def parse_request(raw):
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    key, n = data.get("request_id"), data.get("tool_id")
    if not isinstance(key, str) or not key or len(key) > 128 or not valid_id(n):
        return None
    return key, n


def validate_rois(data):
    """Validate a manually measured fixed-camera ROI calibration."""
    if not isinstance(data, dict):
        raise ValueError("ROI config must be an object")
    size, zones = data.get("frame_size"), data.get("rois")
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("frame_size must be [width, height]")
    if not isinstance(zones, dict) or set(zones) != set(TOOL_IDS):
        raise ValueError("ROIs must include all three names exactly")
    w, h = size
    for name, rect in zones.items():
        if not isinstance(rect, list) or len(rect) != 4 or any(type(v) is not int for v in rect):
            raise ValueError(f"{name}: ROI must be [x1,y1,x2,y2]")
        x1,y1,x2,y2 = rect
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"{name}: ROI outside calibrated frame")
    items=list(zones.items())
    for i,(a,ra) in enumerate(items):
        for b,rb in items[i+1:]:
            if max(ra[0],rb[0]) < min(ra[2],rb[2]) and max(ra[1],rb[1]) < min(ra[3],rb[3]):
                raise ValueError(f"Overlapping ROIs: {a}, {b}")
    return tuple(size), zones


def inside(center, roi):
    x,y=center
    return math.isfinite(x) and math.isfinite(y) and roi[0] <= x < roi[2] and roi[1] <= y < roi[3]


class VisionGate:
    """Fresh, consecutive observations of one requested tool; no retained marker."""
    def __init__(self, min_conf=0.5, rois=None, frame_size=None, frames=FRAMES_REQUIRED):
        self.min_conf=min_conf
        self.rois=rois
        self.frame_size=frame_size
        self.frames=frames
        self.pending=None
        self.hits=0
        self.started=0.0
        self.last_ids=set()

    def request(self, key, n, now):
        if self.pending is not None or not valid_id(n) or key in self.last_ids:
            return False
        self.pending=(key,n)
        self.last_ids.add(key)
        self.hits=0
        self.started=now
        return True

    def expired(self, now):
        return self.pending is not None and now-self.started >= DETECTION_TIMEOUT

    def finish(self, present, detection=None):
        if self.pending is None:
            return None
        key,n=self.pending
        response={"request_id":key,"tool_id":n,"present":bool(present)}
        if detection is not None:
            response.update({"class":detection.name,"confidence":float(detection.conf),
                             "center":[float(v) for v in detection.center]})
        self.pending=None
        self.hits=0
        return response

    def update(self, detections, frame_size, now):
        if self.pending is None:
            return None
        if self.expired(now):
            return self.finish(False)
        _,n=self.pending
        name=NAMES[n]
        if self.rois is not None and tuple(frame_size)!=self.frame_size:
            return self.finish(False)
        candidates=[d for d in detections
                    if math.isfinite(float(d.conf)) and self.min_conf <= d.conf <= 1.0]
        if self.rois is not None:
            # One confident target, in its taught inventory zone, and no
            # competing confident class in the same zone.
            in_zone=[d for d in candidates if inside(d.center,self.rois[name])]
            targets=[d for d in in_zone if d.name==name]
            good=len(targets)==1 and len(in_zone)==1
        else:
            targets=[d for d in candidates if d.name==name
                     and all(math.isfinite(v) for v in d.center)]
            good=len(targets)==1
        self.hits=self.hits+1 if good else 0
        if self.hits>=self.frames:
            return self.finish(True,targets[0])
        return None


class ROSLink:
    def __init__(self, mode, gate):
        import rclpy
        from std_msgs.msg import Int32, String
        self.rclpy,self.String=rclpy,String
        rclpy.init()
        self.node=rclpy.create_node("ur3e_vision_exchange_detector")
        self.mode,self.gate=mode,gate
        self.status,self.stamp="OFFLINE",None
        self.counter=0
        if mode=="live":
            self.pub=self.node.create_publisher(String,"/ur3e/tool_detection",10)
            self.sub=self.node.create_subscription(String,"/ur3e/vision_request_v2",10,self.on_live)
            self.status_sub=self.node.create_subscription(String,"/ur3e/status",10,self.on_status)
        else:
            self.pub=self.node.create_publisher(String,"/ur3e/tool_name",10)
            self.sub=self.node.create_subscription(Int32,"/ur3e/vision_request",10,self.on_preview)

    def ready(self):
        return self.status=="READY" and self.stamp is not None and time.monotonic()-self.stamp<STATUS_TIMEOUT

    def on_status(self,msg):
        self.status,self.stamp=msg.data,time.monotonic()

    def on_live(self,msg):
        parsed=parse_request(msg.data)
        if parsed is None or not self.ready():
            return
        if self.gate.request(*parsed,time.monotonic()):
            self.node.get_logger().info(f"Request {parsed[0]}: {NAMES[parsed[1]]}")

    def on_preview(self,msg):
        if valid_id(msg.data):
            self.counter+=1
            self.gate.request(f"preview-{self.counter}",msg.data,time.monotonic())

    def poll(self):
        self.rclpy.spin_once(self.node,timeout_sec=0.0)
        if self.mode=="live" and self.gate.pending and not self.ready():
            self.send(self.gate.finish(False))

    def send(self,result):
        if result is None:
            return
        if self.mode=="live":
            # Never report presence if robot READY became stale during inference.
            if result["present"] and not self.ready():
                result={**result,"present":False}
            self.pub.publish(self.String(data=json.dumps(result)))
        elif result["present"]:
            self.pub.publish(self.String(data=NAMES[result["tool_id"]]))
        self.node.get_logger().info(str(result))

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def calibrate(cap, path, cv2):
    # The operator must first place the camera at CAMERA_DETECT.
    ok,frame=cap.read()
    if not ok:
        raise RuntimeError("Cannot read camera frame")
    h,w=frame.shape[:2]
    rois={}
    for name in NAMES.values():
        view=frame.copy()
        cv2.putText(view,f"Select inventory ROI: {name}",(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
        x,y,rw,rh=map(int,cv2.selectROI("Inventory calibration",view,False,False))
        if rw<=0 or rh<=0:
            raise RuntimeError("ROI calibration canceled; no file saved")
        rois[name]=[x,y,x+rw,y+rh]
    data={"frame_size":[w,h],"rois":rois}
    validate_rois(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+"\n")
    print(f"Saved calibrated ROIs: {path}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera",default="0",help="Camera index or stable /dev/v4l/by-id path")
    parser.add_argument("--detector",choices=("color","yolo","fusion"),default="color")
    parser.add_argument("--fusion-policy",choices=("strict","colour_led"),default="strict",
                        help="fusion: strict = colour AND YOLO; colour_led = colour decides, YOLO can veto")
    parser.add_argument("--weights",type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument("--confidence",type=float,default=0.5)
    parser.add_argument("--roi-config",type=Path,default=None,
                        help="Optional ROI JSON; without this option, detection uses the full frame")
    parser.add_argument("--confirm-fixed-inventory",action="store_true",
                        help="Acknowledge independently verified fixed inventory positions for live use without ROIs")
    parser.add_argument("--no-window",action="store_true",help="ROS modes only")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run",action="store_true",help="Camera + keys 1–3, no ROS")
    group.add_argument("--ros-preview",action="store_true",help="Preview selector, no robot commands (default)")
    group.add_argument("--live",action="store_true",help="Correlated detection; optional ROI check or independently verified fixed inventory")
    group.add_argument("--calibrate",action="store_true",help="Measure ROIs at CAMERA_DETECT; no ROS")
    args=parser.parse_args()
    if not (0 < args.confidence <= 1):
        parser.error("--confidence must be in (0,1]")
    if args.no_window and (args.dry_run or args.calibrate):
        parser.error("--no-window is not valid for manual modes")
    zones=size=None
    if args.calibrate:
        args.roi_config=args.roi_config or DEFAULT_ROIS
    elif args.roi_config is not None:
        try:
            size,zones=validate_rois(json.loads(args.roi_config.read_text()))
        except (ValueError,OSError) as exc:
            parser.error(f"Invalid ROI file: {exc}")
    if args.live and zones is None:
        if not args.confirm_fixed_inventory:
            parser.error("Without ROIs, live requires --confirm-fixed-inventory after independent verification of physical pickup positions.")
        print("WARNING: Full-frame detection cannot verify tool placement. "
              "Use only with independently verified fixed inventory and supervised, validated robot setup.", flush=True)
    if not args.calibrate and args.detector in ("yolo","fusion") and not args.weights.is_file():
        parser.error(f"YOLO weights missing: {args.weights}")
    import cv2
    from presence import colour as C
    from presence import fusion as F
    from presence import yolo as Y
    from presence.cli import open_camera
    gate=VisionGate(args.confidence,zones,size)
    detector=ranges=None
    if args.detector in ("yolo","fusion") and not args.calibrate:
        detector=Y.YoloPresence(args.weights,conf=args.confidence)
        if args.live and not set(TOOL_IDS).issubset(detector.names):
            parser.error("Live YOLO model must contain the three configured instrument classes; retrain and validate first")
    if args.detector in ("color","fusion") and not args.calibrate:
        ranges=C.load_ranges()

    def detect_tools(frame):
        """Detections (name, conf, center) of the robot tools, and the annotated view."""
        if args.detector=="color":
            res,_=C.check(frame,ranges,ROBOT_TOOLS)
            dets=[Y.Box(n,r.confidence,r.marker.center,(0,0,0,0)) for n,r in res.items()
                  if r.present and r.candidates==1]
            return dets,C.draw(frame,res)
        boxes=detector.detect(frame)
        if args.detector=="yolo":
            return boxes,Y.draw(frame,boxes,detector.conf)
        cres,_=C.check(frame,ranges,ROBOT_TOOLS)
        fused=F.check(cres,detector.check(frame,ROBOT_TOOLS,boxes),boxes,detector.conf,policy=args.fusion_policy)
        dets=[Y.Box(n,r.score,r.center,(0,0,0,0)) for n,r in fused.items() if r.confirmed]
        return dets,C.draw(Y.draw(frame,boxes,detector.conf),cres)

    cap=open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    link=None
    try:
        if args.calibrate:
            calibrate(cap,args.roi_config,cv2)
            return
        mode="dry" if args.dry_run else "live" if args.live else "preview"
        if mode!="dry":
            link=ROSLink(mode,gate)
        counter=0
        last="Waiting for request"
        while link is None or link.rclpy.ok():
            # Read continuously to discard old frames; inference only on demand.
            if link:
                link.poll()
            ok,frame=cap.read()
            if not ok:
                if link and gate.pending is not None:
                    link.send(gate.finish(False))
                break
            now=time.monotonic()
            view=frame.copy()
            if gate.pending is not None:
                if gate.expired(now):
                    result=gate.finish(False)
                else:
                    _,n=gate.pending
                    t0=time.perf_counter()
                    detections,view=detect_tools(frame)
                    cv2.putText(view,f"Request {n}: {NAMES[n]}  ({args.detector}, {(time.perf_counter()-t0)*1000:.0f} ms)",
                                (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,255,255),2)
                    result=gate.update(detections,(frame.shape[1],frame.shape[0]),time.monotonic())
                if result is not None:
                    if link:
                        link.send(result)
                    else:
                        print("[dry run]",result)
                    last=f"{NAMES[result['tool_id']]}: "+("FOUND" if result["present"] else "NOT CONFIRMED")
            if zones:
                for name,(x1,y1,x2,y2) in zones.items():
                    cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,255),1)
                    cv2.putText(view,name,(x1,max(15,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
            if not args.no_window:
                label=(f"Detecting {NAMES[gate.pending[1]]} | {gate.hits}/{gate.frames} frames"
                       if gate.pending else last)
                cv2.putText(view,label,(10,55),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,255),2)
                cv2.imshow("UR3e on-demand vision",view)
                key=cv2.waitKey(1)&0xFF
                if key==ord("q"):
                    break
                if mode=="dry" and ord("1")<=key<=ord("3"):
                    counter+=1
                    gate.request(f"dry-{counter}",key-ord("0"),time.monotonic())
    finally:
        if link:
            link.close()
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__=="__main__":
    main()
