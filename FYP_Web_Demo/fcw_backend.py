import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from ensemble_boxes import nms
from collections import deque
import time
import datetime
import os
import csv
import multiprocessing as mp
import joblib
import threading
from paddleocr import PaddleOCR
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db
import warnings
import queue

# Silence the scikit-learn feature name warnings
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'video_codec;avc1'
os.environ["OPENCV_OPENH264_AUTOMATED_DOWNLOAD"] = "1" 

# --- 1. GLOBAL FIREBASE INIT ---
try:
    if not firebase_admin._apps:
        cred = credentials.Certificate("serviceAccountKey.json")
        firebase_admin.initialize_app(cred, {
            'databaseURL': "https://fyp-collision-system-default-rtdb.asia-southeast1.firebasedatabase.app"
        })
        print("[SYSTEM] Firebase Global Init Success!")
except Exception as e:
    print(f"[FIREBASE INIT ERROR] {e}")

# --- LIVE DASHBOARD MEMORY ---
# Use deque for rolling histories (automatically pushes old data out)
dashboard_data = {
    "fps_history": deque([30.0] * 10, maxlen=10), 
    "ttc_history": deque([9.9] * 10, maxlen=10),  
    "spatial_counts": {"Center": 0, "Left": 0, "Right": 0},
    "confidences": {"Car": [], "Bus": [], "Motorcycle": [], "Truck": []}
}

# --- GLOBAL VARIABLES FOR WEB STREAMING ---
output_frame = None
lock = threading.Lock()
system_state = "IDLE" 

# --- DYNAMIC SOURCE CONTROL ---
# Default is None (Idle)
current_source = None 
trigger_reset = False 

# Control Flags for Demo Features
use_fisheye = False
active_model = "ensemble" # Options: 'ensemble', 'yolo', 'rtdetr'
show_roi = False
show_metadata = False

# --- CONFIGURATION ---
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

PATH_SAFETY_BRAIN = 'safety_logic_model_v2.pkl'
OUTPUT_FOLDER = 'fcw_events'
CSV_LOG_FILE = os.path.join(OUTPUT_FOLDER, 'incident_log.csv')

# TUNING
PRE_CRASH_SECONDS = 15   
POST_CRASH_SECONDS = 15
FRAME_SKIP = 3
MIN_BOX_WIDTH = 40 

# ROI
ROI_POLY_REL = np.array([
    [0.00, 0.85], 
    [0.20, 0.45], 
    [0.80, 0.45], 
    [1.00, 0.85] 
])

# MODEL PATHS
PATH_CUSTOM_YOLO = '../runTests/runs/detect/yolov8n_specialist/weights/best.pt'
PATH_RTDETR = '../runTests/runs/detect/rtdetr_specialist/weights/best.pt'
PATH_SEG_MODEL = 'yolov8n-seg.pt'

# FISHEYE MATRIX
DIM = (1280, 720)
K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
D = np.array([-0.06, 0.04, -0.04, 0.02])

# --- WORKER FUNCTIONS ---
def worker_yolo_group(path_custom, path_seg, input_q, output_q):
    if mp.current_process().name == 'MainProcess': return
    try:
        print(f"[WORKER] Loading YOLO: {path_custom}")
        model_custom = YOLO(path_custom)
        model_seg = YOLO(path_seg)
        print("[WORKER] YOLO Loaded Successfully.")
    except Exception as e: 
        print(f"[WORKER CRASH] YOLO Failed: {e}")
        return
    while True:
        try:
            packet = input_q.get()
            if packet is None: break
            frame_idx, frame = packet
            
            res_c = model_custom(frame, verbose=False, conf=0.10)[0]
            boxes_c = np.clip(res_c.boxes.xyxyn.cpu().numpy(), 0, 1).tolist() if res_c.boxes else []
            scores_c = res_c.boxes.conf.cpu().numpy().tolist() if res_c.boxes else []
            labels_c = res_c.boxes.cls.cpu().numpy().tolist() if res_c.boxes else []

            res_s = model_seg(frame, verbose=False, conf=0.10, retina_masks=True)[0]
            seg_boxes = res_s.boxes.xyxy.cpu().numpy().tolist() if res_s.boxes else []
            seg_masks = res_s.masks.xy if res_s.masks else []
            
            output_q.put((frame_idx, boxes_c, scores_c, labels_c, seg_boxes, seg_masks))
        except: output_q.put((0, [], [], [], [], []))

def worker_rtdetr(path_rtdetr, input_q, output_q):
    if mp.current_process().name == 'MainProcess': return
    try: 
        print(f"[WORKER] Loading RT-DETR: {path_rtdetr}")
        model = YOLO(path_rtdetr)
        print("[WORKER] RT-DETR Loaded Successfully.")
    except Exception as e:
        print(f"[WORKER CRASH] RT-DETR Failed: {e}")
        return
    while True:
        try:
            packet = input_q.get()
            if packet is None: break
            frame_idx, frame = packet
            results = model(frame, verbose=False, conf=0.30)[0]
            boxes = np.clip(results.boxes.xyxyn.cpu().numpy(), 0, 1).tolist() if results.boxes else []
            scores = results.boxes.conf.cpu().numpy().tolist() if results.boxes else []
            labels = results.boxes.cls.cpu().numpy().tolist() if results.boxes else []
            output_q.put((frame_idx, boxes, scores, labels))
        except: output_q.put((0, [], [], []))

def worker_plate_recognition(input_q, output_q):
    print("\n[WORKER] === THREAD STARTING UP ===")
    
    # Pre-flight environment check
    os.environ['PADDLE_USE_GPU'] = 'False'
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    os.environ["FLAGS_enable_pir_api"] = "0"

    try:
        from paddleocr import PaddleOCR
        print("[WORKER] Loading PaddleOCR (this might take 10-20 seconds)...")
        # lang='en' is the only safe arg for now
        ocr_engine = PaddleOCR(lang='en', enable_mkldnn=False) 
        print("[WORKER] ✅ AI Brain Ready and listening for crops!")
    except Exception as e:
        print(f"[WORKER FATAL] AI Initialization failed: {e}")
        return

    last_heartbeat = time.time()

    while True:
        try:
            # Short timeout so we can print heartbeats
            packet = input_q.get(timeout=2) 
            
            if packet is None: 
                print("[WORKER] Received shutdown signal.")
                break
            
            track_id, car_crop = packet
            print(f"[WORKER] 📥 RECEIVED crop for ID {track_id}. Shape: {car_crop.shape if car_crop is not None else 'EMPTY'}")

            if car_crop is None or car_crop.size == 0:
                continue
                
            # Resize
            h, w = car_crop.shape[:2]
            upscaled = cv2.resize(car_crop, (w*2, h*2), interpolation=cv2.INTER_LINEAR)
            
            # RUN OCR (Zero-argument call)
            print(f"[WORKER] 🔍 SCANNING ID {track_id}...")
            result = ocr_engine.ocr(upscaled)
            
            if result and result[0]:
                first_result = result[0]
                
                # 1. Handle Dictionary Format (Your current output)
                if isinstance(first_result, dict) and 'rec_texts' in first_result:
                    texts = first_result.get('rec_texts', [])
                    scores = first_result.get('rec_scores', [])
                    if not texts:
                        print(f"   ❌ [AI SILENT] No text found for ID {track_id}")
                    else:
                    
                        for text, score in zip(texts, scores):
                            clean_text = "".join(x for x in str(text) if x.isalnum()).upper()
                            print(f"   ✨ [AI SAW] ID {track_id}: '{clean_text}' ({float(score):.2f})")
                        
                            if float(score) > 0.30 and len(clean_text) > 3:
                                print(f"   ✅ [OCR MATCH] Sending to backend: {clean_text}")
                                output_q.put((track_id, clean_text))
                
                # 2. Handle Standard List Format (Traditional PaddleOCR output)
                elif isinstance(first_result, list):
                    for line in first_result:
                        if isinstance(line, list) and len(line) > 1 and isinstance(line[1], (list, tuple)) and len(line[1]) >= 2:
                            text, score = line[1][0], line[1][1]
                            clean_text = "".join(x for x in str(text) if x.isalnum()).upper()
                            print(f"   ✨ [AI SAW] ID {track_id}: '{clean_text}' ({float(score):.2f})")
                            
                            if float(score) > 0.30 and len(clean_text) > 3:
                                print(f"   ✅ [OCR MATCH] Sending to backend: {clean_text}")
                                output_q.put((track_id, clean_text))
                        else:
                            print(f"   ⚠️ [DEBUG] Malformed list line: {line}")
                else:
                    print(f"   ⚠️ [DEBUG] Unrecognized result structure type: {type(first_result)}")
            else:
                print(f"   ❌ [AI SILENT] No text found for ID {track_id}")

        except queue.Empty:
            # This is the heartbeat
            if time.time() - last_heartbeat > 5:
                print(f"[WORKER] Still alive... Queue size: {input_q.qsize() if hasattr(input_q, 'qsize') else 'unknown'}")
                last_heartbeat = time.time()
            continue 
        except Exception as e:
            print(f"[WORKER ERROR] Crash during loop: {e}")

def get_best_mask(target_box, seg_boxes, seg_masks, w, h):
    tgt_x1, tgt_y1, tgt_x2, tgt_y2 = target_box
    tgt_area = (tgt_x2 - tgt_x1) * (tgt_y2 - tgt_y1)
    best_iou = 0; best_mask = None
    for i, s_box in enumerate(seg_boxes):
        sx1, sy1, sx2, sy2 = s_box[0]/w, s_box[1]/h, s_box[2]/w, s_box[3]/h
        xx1 = max(tgt_x1, sx1); yy1 = max(tgt_y1, sy1)
        xx2 = min(tgt_x2, sx2); yy2 = min(tgt_y2, sy2)
        inter_area = max(0, xx2 - xx1) * max(0, yy2 - yy1)
        union_area = tgt_area + ((sx2-sx1)*(sy2-sy1)) - inter_area
        iou = inter_area / (union_area + 1e-6)
        if iou > 0.5 and iou > best_iou:
            best_iou = iou; best_mask = seg_masks[i]
    return best_mask

def log_event(filename, t_id, ttc, plate_text="Unknown"):
    now = datetime.datetime.now()
    
    # 1. Human-readable time for the dashboard (e.g., "2026-02-25 17:30:45")
    readable_time = now.strftime("%Y-%m-%d %H:%M:%S")
    
    # 2. File-system timestamp for the ID (e.g., "20260225_173045")
    incident_id = filename.replace('.mp4', '')

    file_exists = os.path.isfile(CSV_LOG_FILE)

    with open(CSV_LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Timestamp", "Video_File", "Tracker_ID", "TTC", "Plate"])
        writer.writerow([readable_time, filename, t_id, f"{ttc:.2f}", plate_text])
    try:
        ref = db.reference('incidents')

        ref.child(incident_id).set({
            'timestamp': readable_time,
            'tracker_id': int(t_id),
            'ttc': float(f"{ttc:.2f}"),
            'video_filename': filename, # Syncs perfectly with your video saver!
            'plate_number': plate_text,
        })
        print(f"[CLOUD] Uploaded incident to Firebase! ID: {incident_id}")
    except Exception as e: 
        print(f"[CLOUD ERROR] Could not upload: {e}")

# --- HELPER: DRAW STATUS SCREEN ---
def draw_status_screen(message, subtext=""):
    screen = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    # Draw Background (Dark Grey)
    screen[:] = (30, 30, 30)
    
    # Draw Main Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(message, font, 1.5, 3)[0]
    text_x = (FRAME_WIDTH - text_size[0]) // 2
    text_y = (FRAME_HEIGHT // 2) - 20
    cv2.putText(screen, message, (text_x, text_y), font, 1.5, (255, 255, 255), 3)

    # Draw Subtext
    if subtext:
        sub_size = cv2.getTextSize(subtext, font, 0.8, 2)[0]
        sub_x = (FRAME_WIDTH - sub_size[0]) // 2
        cv2.putText(screen, subtext, (sub_x, text_y + 60), font, 0.8, (200, 200, 200), 2)
        
    return screen


def set_source(source):
    global current_source, trigger_reset, system_state
    
    # Reset the global variables back to HTML defaults! ---
    global use_fisheye, show_roi, show_metadata, active_model
    use_fisheye = True         
    show_roi = False           
    show_metadata = False      
    active_model = "ensemble"
    
    # --- DASHBOARD MEMORY WIPE ---
    global dashboard_data
    dashboard_data["fps_history"].clear()
    dashboard_data["fps_history"].extend([30.0] * 10)
    dashboard_data["ttc_history"].clear()
    dashboard_data["ttc_history"].extend([9.9] * 10)
    dashboard_data["spatial_counts"] = {"Center": 0, "Left": 0, "Right": 0}
    dashboard_data["confidences"] = {"Car": [], "Bus": [], "Motorcycle": [], "Truck": []}
    # ------------------------------------------------------------------

    current_source = source
    trigger_reset = True
    system_state = "IDLE"
    print(f"[BACKEND] Source switched to: {source}. Controls and memory reset to default.")

# --- MAIN SYSTEM ---
def start_detection_system():
    global output_frame, system_state, current_source, trigger_reset
    global use_fisheye, active_model, show_roi, show_metadata
    
    if not os.path.exists(OUTPUT_FOLDER): os.makedirs(OUTPUT_FOLDER)

    print("[BACKEND] Loading AI Models...")
    try: clf_model = joblib.load(PATH_SAFETY_BRAIN)
    except: print(f"[CRITICAL] Brain not found."); return

    # Queues
    q_yolo_in = mp.Queue(maxsize=2); q_yolo_out = mp.Queue()
    q_rt_in = mp.Queue(maxsize=2); q_rt_out = mp.Queue()
    q_plate_in = mp.Queue(maxsize=30); q_plate_out = mp.Queue(maxsize=30)
    detected_plates = mp.Manager().dict()

    # Start the worker thread
    t_ocr = threading.Thread(target=worker_plate_recognition, args=(q_plate_in, q_plate_out), daemon=True)
    t_ocr.start()
    print("[SYSTEM] OCR Worker Thread has been started.")

    p1 = mp.Process(target=worker_yolo_group, args=(PATH_CUSTOM_YOLO, PATH_SEG_MODEL, q_yolo_in, q_yolo_out))
    p2 = mp.Process(target=worker_rtdetr, args=(PATH_RTDETR, q_rt_in, q_rt_out))
    p3 = threading.Thread(target=worker_plate_recognition, args=(q_plate_in, q_plate_out))

    p1.daemon = True
    p2.daemon = True
    p3.daemon = True
    
    p1.start(); p2.start(); p3.start()

    # Create a memory of the last 15 frames
    ttc_history = deque(maxlen=15)
    lat_vel_history = deque(maxlen=15)

    # --- OUTER LOOP ---
    while True:
        # IDLE STATE: No source selected
        if current_source is None:
            with lock:
                output_frame = draw_status_screen("Waiting for Input...", "Select 'Live Camera' or 'Upload Video'")
                system_state = "IDLE"
            time.sleep(0.1)
            continue
            
        print(f"[BACKEND] Opening Source: {current_source}")
        
        # MODIFICATION 1: Use DirectShow API (cv2.CAP_DSHOW) for live cameras 
        # to bypass the buggy Windows MSMF backend entirely.
        if isinstance(current_source, int):
            cap = cv2.VideoCapture(current_source, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(current_source)
        
        trigger_reset = False

        if not cap.isOpened():
            print("[BACKEND] Error opening video.")
            current_source = None
            continue
        
        if isinstance(current_source, int):
            # MODIFICATION 2: Let the webcam pick its native resolution! 
            # Forcing 1280x720 here is what caused the black screen freeze.
            # Your dynamic width/height variables below will handle the rest.
            fps = 30.0
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0 or fps != fps: fps = 30.0

        time.sleep(0.5) 
        width = int(cap.get(3))
        height = int(cap.get(4))
        
        try:
            K_scaled = K.copy()
            K_scaled[0, 0] *= width / 1280.0; K_scaled[1, 1] *= height / 720.0
            K_scaled[0, 2] *= width / 1280.0; K_scaled[1, 2] *= height / 720.0
            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K_scaled, D, (width, height), np.eye(3), balance=1)
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(K_scaled, D, np.eye(3), new_K, (width, height), cv2.CV_16SC2)
        except: map1 = None

        roi_poly_px = (ROI_POLY_REL * [width, height]).astype(np.int32)
        tracker = sv.ByteTrack()
        track_history = {} 
        last_detections = sv.Detections.empty()
        last_masks = []
        detected_plates = {}
        
        actual_playback_fps = fps / FRAME_SKIP
        frame_buffer = deque(maxlen=int(PRE_CRASH_SECONDS * actual_playback_fps))
        is_recording = False
        recording_frames_left = 0
        video_writer = None
        frame_count = 0
        trigger_reset = False

        print(f"[BACKEND] Processing started.")

        active_threats = {}
        logged_threats = set()
        threat_memory = {}  
        LINGER_TIME = 5.0

        # Initialize the timer right before the loop <---
        prev_frame_time = time.time()

        continuous_writer = None

        # --- INNER LOOP ---
        while not trigger_reset:
            ret, raw_frame = cap.read()
            
            # --- VIDEO END LOGIC ---
            if not ret: 
                if isinstance(current_source, str):
                    print("[BACKEND] Video Finished. Proceeding to cleanup...")
                    break  # Break immediately so it can go to the Firebase upload!
                else:
                    print("[WARN] Camera disconnected.")
                    break
            
            if continuous_writer is None and isinstance(current_source, int):
                # Grab the EXACT dimensions of the real frame
                actual_h, actual_w = raw_frame.shape[:2]
                
                # MODIFICATION 1: Change .mp4 to .avi
                demo_fname = f"DEMO_FULL_SESSION_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
                demo_fpath = os.path.join(OUTPUT_FOLDER, demo_fname)
                
                # MODIFICATION 2: Use the highly-compatible XVID codec
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                continuous_writer = cv2.VideoWriter(demo_fpath, fourcc, 15.0, (actual_w, actual_h))
                    
                print(f"[DEMO RECORD] Started recording at EXACT resolution: {actual_w}x{actual_h} as AVI")

            frame_count += 1
            current_time = time.time()

            # Calculate the FPS
            time_diff = current_time - prev_frame_time
            if time_diff > 0:
                fps_display = 1 / time_diff
            else:
                fps_display = 0.0
            prev_frame_time = current_time

            # --- DASHBOARD UPDATE: FPS ---
            dashboard_data["fps_history"].append(round(fps_display, 1))

            # FEATURE 1: Toggle Fisheye Correction
            if use_fisheye and map1 is not None:
                frame = cv2.remap(raw_frame, map1, map2, interpolation=cv2.INTER_LINEAR)
            else:
                frame = raw_frame.copy()

            # Draw the yellow FPS counter on the frame
            cv2.putText(frame, f"FPS: {fps_display:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            blackout_y = int(height * 0.85)
            cv2.rectangle(frame, (0, blackout_y), (width, height), (0, 0, 0), -1)

            # FEATURE 2: Show ROI Visualization
            if show_roi:
                cv2.polylines(frame, [roi_poly_px], True, (0, 255, 255), 2)

            # DETECTION
            should_run_ai = (frame_count % FRAME_SKIP == 0) or (len(last_detections.xyxy) == 0)

            if should_run_ai:
                if not q_yolo_in.full():
                    q_yolo_in.put((frame_count, frame))
                    q_rt_in.put((frame_count, frame))
                    try:
                        _, b_c, s_c, l_c, seg_boxes, seg_masks = q_yolo_out.get(timeout=0.5)
                        _, b_r, s_r, l_r = q_rt_out.get(timeout=0.5)

                        # FEATURE 3: Model Selection Logic
                        if active_model == "yolo":
                            final_boxes, final_scores, final_labels = b_c, s_c, l_c
                        elif active_model == "rtdetr":
                            final_boxes, final_scores, final_labels = b_r, s_r, l_r
                        else: # Ensemble (Weighted Boxes Fusion)
                            boxes_list = []
                        scores_list = []
                        labels_list = []
                        
                        # 1. Add Custom YOLO (if detections exist)
                        if len(b_c) > 0:
                            boxes_list.append(b_c)
                            scores_list.append(s_c)
                            labels_list.append(l_c)
                        
                        # 2. Add RT-DETR (if detections exist)
                        if len(b_r) > 0:
                            boxes_list.append(b_r)
                            scores_list.append(s_r)
                            labels_list.append(l_r)
                        
                        # 3. Apply Non-Maximum Suppression (NMS)
                        if len(boxes_list) > 0:
                            dynamic_weights = [1] * len(boxes_list)

                            final_boxes, final_scores, final_labels = nms(
                                boxes_list, 
                                scores_list, 
                                labels_list, 
                                weights=dynamic_weights, 
                                iou_thr=0.35
                            )
                        else: 
                            final_boxes, final_scores, final_labels = [], [], []

                        filtered_boxes = []; filtered_scores = []; filtered_labels = []; filtered_masks = []
                        for i, box in enumerate(final_boxes):
                            cx = (box[0] + box[2]) / 2 * width; cy = (box[1] + box[3]) / 2 * height
                            is_in_roi = cv2.pointPolygonTest(roi_poly_px, (cx, cy), False) >= 0

                            box_width_norm = box[2] - box[0]
                            # Keep it if it's >30% wide (close car), but REJECT if it's >85% wide (dashboard)
                            is_huge_car = (box_width_norm > 0.3) and (box_width_norm < 0.85)

                            if is_in_roi or is_huge_car:
                                filtered_boxes.append(box)
                                filtered_scores.append(final_scores[i])
                                filtered_labels.append(final_labels[i])
                                filtered_masks.append(get_best_mask(box, seg_boxes, seg_masks, width, height))

                            # --- DASHBOARD UPDATE: AI CONFIDENCE ---
                                class_names = {0: "Car", 1: "Bus", 2: "Motorcycle", 3: "Truck"}
                                cls_id = int(final_labels[i])
                                if cls_id in class_names:
                                    name = class_names[cls_id]
                                    dashboard_data["confidences"][name].append(float(final_scores[i]) * 100)

                        px_boxes = [[b[0]*width, b[1]*height, b[2]*width, b[3]*height] for b in filtered_boxes]
                        if len(px_boxes) > 0:
                            last_detections = sv.Detections(
                                xyxy=np.array(px_boxes), 
                                confidence=np.array(filtered_scores), 
                                class_id=np.array(filtered_labels).astype(int)
                            )
                            last_masks = filtered_masks
                        else: last_detections = sv.Detections.empty(); last_masks = []
                    except: pass 

            tracked_dets = tracker.update_with_detections(last_detections)
            mask_layer = frame.copy()
            trigger_alert = False
            primary_plate = "Unknown"

            while not q_plate_out.empty():
                try:
                    p_id, p_text = q_plate_out.get_nowait()
                    detected_plates[p_id] = p_text
                except: pass

            system_state = "MONITORING" 

            if tracked_dets.tracker_id is not None:
                for i, (x1, y1, x2, y2) in enumerate(tracked_dets.xyxy):
                    # 1. CALCULATE DIMENSIONS
                    w = x2 - x1
                    h = y2 - y1
                    cx = (x1 + x2) / 2
                    
                    # 2. HALLUCINATION FILTERS
                    box_area = w * h
                    screen_area = width * height
                    
                    if (box_area / screen_area) > 0.50: continue 
                    if y1 < (height * 0.15): continue
                    if w < MIN_BOX_WIDTH: continue

                    # 3. ASSIGN ID SAFELY
                    t_id = tracked_dets.tracker_id[i]
                    if t_id is None: 
                        continue # Skip tracking if ID is missing!

                    # 4. TRACKING MEMORY (This is where your crash happened!)
                    if t_id not in track_history: 
                        track_history[t_id] = deque(maxlen=10)
                    track_history[t_id].append((frame_count, cx, w)) 

                    # 5. PHYSICS MATH
                    ttc = 99.9; lat_vel = 0.0
                    if len(track_history[t_id]) >= 5:
                        pt, pcx, pw = track_history[t_id][0]
                        ct, ccx, cw = track_history[t_id][-1]
                        
                        dt = (ct - pt) / fps
                        if dt > 0:
                            lat_vel = abs(ccx - pcx) / dt
                            exp = (cw - pw) / dt
                            if exp > 0.1: ttc = cw / exp

                    # 6. DASHBOARD UPDATES
                    if cx < (width * 0.33):
                        dashboard_data["spatial_counts"]["Left"] += 1
                    elif cx > (width * 0.66):
                        dashboard_data["spatial_counts"]["Right"] += 1
                    else:
                        dashboard_data["spatial_counts"]["Center"] += 1
                    
                    if ttc < 90.0: 
                        dashboard_data["ttc_history"].append(round(ttc, 2))

                    risk = lat_vel / (ttc + 1e-5)
                    # Add the current frame's physics to the memory queue
                    ttc_history.append(ttc)
                    lat_vel_history.append(lat_vel)

                    # Calculate the 10 advanced physics features for the XGBoost model
                    min_ttc = np.percentile(ttc_history, 5) if len(ttc_history) >= 2 else ttc
                    max_ttc = np.percentile(ttc_history, 95) if len(ttc_history) >= 2 else ttc
                    mean_ttc = np.mean(ttc_history)
                    std_ttc = np.std(ttc_history) if len(ttc_history) > 1 else 0.0

                    max_lat_vel = np.percentile(lat_vel_history, 95) if len(lat_vel_history) >= 2 else lat_vel
                    min_lat_vel = np.percentile(lat_vel_history, 5) if len(lat_vel_history) >= 2 else lat_vel
                    mean_lat_vel = np.mean(lat_vel_history)
                    std_lat_vel = np.std(lat_vel_history) if len(lat_vel_history) > 1 else 0.0

                    num_objects_max = len(tracked_dets) 
                    math_risk_index = max_lat_vel / (min_ttc + 1e-5)
                    ttc_drop = max_ttc - min_ttc
                    vel_spike = max_lat_vel - min_lat_vel

                    # Feed all 10 features to the Optuna Brain
                    pred = clf_model.predict([[min_ttc, mean_ttc, std_ttc, max_lat_vel, mean_lat_vel, std_lat_vel, num_objects_max, math_risk_index, ttc_drop, vel_spike]])[0]
                
                    # LABELING
                    label = f"ID:{t_id}"
                    if t_id in detected_plates:
                        label += f" [{detected_plates[t_id]}]"
                
                    # FEATURE 4: Dynamic Metadata Display
                    if show_metadata:
                        conf = tracked_dets.confidence[i]
                        label += f" | {conf:.2f} | TTC:{ttc:.1f}s | LV:{lat_vel:.2f}"

                    is_danger = False
                    alert_metadata = None
                
                    is_centered = (width * 0.20) < cx < (width * 0.80)

                    # 1. INITIALIZE THE THREAT ONCE
                    if pred == 1 and ttc < 2.5 and is_centered: 
                        if t_id not in active_threats and t_id not in logged_threats:
                            # Create unique ID and filename immediately
                            timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            incident_fn = f"incident_{timestamp_str}_{t_id}.mp4"
                        
                            active_threats[t_id] = {
                                'timer': 60, 
                                'filename': incident_fn,
                                'ttc': ttc,
                                'logged': False # Track if we have uploaded this yet
                            }
                        
                            # Initial OCR attempt
                            c_y1 = int(y1 + (y2 - y1) * 0.4) 
                            car_crop = frame[c_y1:int(y2), int(x1):int(x2)]
                            if car_crop.size > 0: q_plate_in.put((t_id, car_crop))

                    # 2. CHECK BACKGROUND QUEUE FOR PLATES CONSTANTLY
                    while not q_plate_out.empty():
                        try:
                            out_id, out_plate = q_plate_out.get_nowait()
                            detected_plates[out_id] = out_plate
                            print(f"\n✅ [LPR SUCCESS] Found Plate: {out_plate}")
                        except: pass

                    # 3. COUNTDOWN & ALERT LOGIC
                    if t_id in active_threats:
                        is_danger = True
                        active_threats[t_id]['timer'] -= 1
                        trigger_alert = True
                        current_incident_metadata = active_threats[t_id] # For the recorder

                        # OCR retry every 15 frames
                        if active_threats[t_id]['timer'] % 10 == 0 and t_id not in detected_plates:
                            c_y1 = int(y1 + (y2 - y1) * 0.4) 
                            car_crop = frame[c_y1:int(y2), int(x1):int(x2)]
                            if car_crop.size > 0: 
                                print(f"[DEBUG] Sending crop for ID {t_id} to OCR Queue")
                                q_plate_in.put((t_id, car_crop))
                        
                    is_currently_dangerous = False

                    # 1. Did XGBoost flag it as dangerous THIS frame?
                    if pred == 1 and ttc < 2.5:
                        is_currently_dangerous = True
                        threat_memory[t_id] = time.time()  # Reset the 5-second stopwatch!
                    
                    # 2. If not dangerous now, is it still in its memory window?
                    elif t_id in threat_memory:
                        time_since_danger = time.time() - threat_memory[t_id]
                        if time_since_danger < LINGER_TIME:
                            is_currently_dangerous = True
                        else:
                            del threat_memory[t_id] # Time expired, remove from memory

                    # 3. Apply the mask color based on memory!
                    if is_currently_dangerous:
                        color = (0, 0, 255) # RED
                    else:
                        color = (0, 255, 0) # GREEN

                    if i < len(last_masks) and last_masks[i] is not None:
                        try:
                            poly = last_masks[i].astype(int)
                            cv2.fillPoly(mask_layer, [poly], color)
                            cv2.polylines(frame, [poly], True, color, 2)
                        except: cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    else:
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    
                    cv2.putText(frame, label, (int(x1), int(y1)-10), 0, 0.6, color, 2)

            if trigger_alert and not is_recording:
                actual_playback_fps = fps / FRAME_SKIP 
                is_recording = True
                recording_frames_left = int(POST_CRASH_SECONDS * actual_playback_fps)

                #timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                #incident_filename = f"incident_{timestamp_str}.mp4"
                fname = f"incident_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                fpath = os.path.join(OUTPUT_FOLDER, fname) 
                print(f"[SYSTEM] Saving incident video to: {fpath}")
                # log_event(fname, t_id, ttc, primary_plate)
                
                
                
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
                video_writer = cv2.VideoWriter(fpath, fourcc, actual_playback_fps, (width, height))
                
                if not video_writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*'avc1')
                    video_writer = cv2.VideoWriter(fpath, fourcc, actual_playback_fps, (width, height))

                for pf in frame_buffer: 
                    video_writer.write(pf)
            
            if is_recording:
                video_writer.write(frame)
                recording_frames_left -= 1
                cv2.circle(frame, (50, 50), 20, (0, 0, 255), -1)
                system_state = "RECORDING"

                if recording_frames_left <= 0:
                    is_recording = False
                    video_writer.release()
                    print("[REC] Saved Incident.")

                    for threat_id, data in active_threats.items():
                        if not data.get('logged', False):
                            plate = detected_plates.get(threat_id, "Unknown")
                            print(f"[SYSTEM] Uploading incident for ID {threat_id} to Firebase...")
                            
                            # Notice we use 'fname' here so the database perfectly matches the hard drive!
                            log_event(fname, threat_id, data['ttc'], plate)
                            
                            data['logged'] = True
                            logged_threats.add(threat_id)

            frame_buffer.append(frame.copy())
            cv2.addWeighted(mask_layer, 0.4, frame, 0.6, 0, frame)

            if continuous_writer is not None:
                continuous_writer.write(frame)
            
            with lock:
                output_frame = frame.copy()
        
        cap.release()

        if 'continuous_writer' in locals() and continuous_writer is not None:
            continuous_writer.release()
            print("[DEMO RECORD] Successfully saved full live camera session!")

        # 1. First, save the video if the file ended while we were still recording!
        if 'is_recording' in locals() and is_recording and video_writer:
            video_writer.release()
            print("[SYSTEM] Force-closed active recording due to video end.")

        # 2. Wait for the OCR thread to finish reading any last-second crashes
        print("[SYSTEM] Video ended. Waiting 3 seconds for final AI scans...")
        time.sleep(3)
        
        # 3. Catch those late plates and put them in our dictionary
        while not q_plate_out.empty():
            track_id, plate_text = q_plate_out.get()
            detected_plates[track_id] = plate_text
            print(f"[SYSTEM] Caught late plate {plate_text} for ID {track_id} just in time!")

        # 4. NOW do your cleanup loop. 
        # (NOTE: Make sure 'active_threats' is actually a dictionary of dictionaries, 
        # otherwise change this to loop through whatever dictionary holds your 'filename' and 'ttc' data!)
        for t_id, data in active_threats.items():
            if isinstance(data, dict) and not data.get('logged', False):
                plate = detected_plates.get(t_id, "Unknown")
                print(f"[CLEANUP] Video ended early. Uploading incident for ID {t_id}")
                log_event(data['filename'], t_id, data['ttc'], plate)
                data['logged'] = True

        # 5. NEW: SHOW THE "FINISHED" SCREEN HERE, AFTER EVERYTHING UPLOADS!
        if isinstance(current_source, str) and not trigger_reset:
            print("[BACKEND] Video Finished. Waiting for user interaction.")
            while not trigger_reset:
                with lock:
                    output_frame = draw_status_screen("Detection Complete", "Select another source to continue")
                    system_state = "FINISHED"
                time.sleep(0.1)

        if not trigger_reset:
            current_source = None

# --- FLASK GENERATOR ---
def generate_mjpeg():
    global output_frame
    while True:
        with lock:
            if output_frame is None: continue
            (flag, encodedImage) = cv2.imencode(".jpg", output_frame)
            if not flag: continue
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encodedImage) + b'\r\n')

def get_system_state():
    return system_state