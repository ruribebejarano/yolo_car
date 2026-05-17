import numpy as np
from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import *
from metrics import PerformanceMonitor


# --- Config ---

BATCH_SIZE = 1
VIDEO_PATH = "cars.mp4"
MODEL_PATH = "../Yolo-Weights/yolov8n.pt"

INFERENCE_WIDTH = 640

VEHICLE_CLASSES = {"car", "truck", "bus", "motorbike"}
CONF_THRESHOLD = 0.3

cap = cv2.VideoCapture(VIDEO_PATH)

model = YOLO(MODEL_PATH)

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]


mask = cv2.imread("mask-950x480.png")

if mask is None:
    raise FileNotFoundError("mask-950x480.png not found")

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
mask = cv2.resize(mask, (frame_w, frame_h))


tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

limits = [400, 297, 673, 297]

totalCount = []



monitor = PerformanceMonitor(log_path="metrics/session.csv")
imgGraphics = cv2.imread("graphics.png", cv2.IMREAD_UNCHANGED)
frame_idx = 0
quit_requested = False


def resize_for_inference(img):
    """Downscale for YOLO; returns (image, scale_x, scale_y) to map boxes back."""
    if INFERENCE_WIDTH is None or img.shape[1] <= INFERENCE_WIDTH:
        return img, 1.0, 1.0
    scale = INFERENCE_WIDTH / img.shape[1]
    new_w = INFERENCE_WIDTH
    new_h = int(img.shape[0] * scale)
    return cv2.resize(img, (new_w, new_h)), scale, scale


def scale_detections_to_full(detections, scale_x, scale_y):
    if detections.size == 0:
        return detections
    scaled = detections.copy()
    scaled[:, [0, 2]] /= scale_x
    scaled[:, [1, 3]] /= scale_y
    return scaled


def detections_from_result(result):
    detections = np.empty((0, 5))
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        conf = math.ceil((box.conf[0] * 100)) / 100
        cls = int(box.cls[0])
        currentClass = classNames[cls]
        if currentClass in VEHICLE_CLASSES and conf > CONF_THRESHOLD:
            currentArray = np.array([x1, y1, x2, y2, conf])
            detections = np.vstack((detections, currentArray))
    return detections


def process_frame(img, detections, batch_size):

    global frame_idx, quit_requested



    monitor.start_frame()

    resultsTracker = tracker.update(detections)



    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)

    for result in resultsTracker:

        x1, y1, x2, y2, id = result

        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        w, h = x2 - x1, y2 - y1

        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))

        cvzone.putTextRect(img, f' {int(id)}', (max(0, x1), max(35, y1)),

                           scale=2, thickness=3, offset=10)



        cx, cy = x1 + w // 2, y1 + h // 2

        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)



        if limits[0] < cx < limits[2] and limits[1] - 15 < cy < limits[1] + 15:

            if totalCount.count(id) == 0:

                totalCount.append(id)

                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5)



    cv2.putText(img, str(len(totalCount)), (255, 100), cv2.FONT_HERSHEY_PLAIN, 5, (50, 50, 255), 8)



    sample = monitor.end_frame(frame_idx, count=len(totalCount), batch_size=batch_size)

    monitor.draw_overlay(img, sample)

    frame_idx += 1



    cv2.imshow("Image", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):

        quit_requested = True





def process_batch(batch):

    """Run YOLO on a group of frames, then tracking/display per frame."""

    global quit_requested

    if not batch:
        return


    infer_inputs = []
    scales = []
    for item in batch:
        small, sx, sy = resize_for_inference(item["region"])
        infer_inputs.append(small)
        scales.append((sx, sy))

    monitor.start_inference()
    imgsz = INFERENCE_WIDTH if INFERENCE_WIDTH else frame_w
    results = model(infer_inputs, imgsz=imgsz, verbose=False)
    monitor.end_batch_inference(len(batch))

    for item, result, (sx, sy) in zip(batch, results, scales):
        if quit_requested:
            break
        detections = detections_from_result(result)
        detections = scale_detections_to_full(detections, sx, sy)
        process_frame(item["img"], detections, batch_size=len(batch))


# --- Main loop: accumulate frames, process in batches ---

frame_buffer = []

while not quit_requested:

    success, img = cap.read()
    if not success:
        process_batch(frame_buffer)
        break
    imgRegion = cv2.bitwise_and(img, mask)
    
    if imgGraphics is not None:
        img = cvzone.overlayPNG(img, imgGraphics, (0, 0))
    frame_buffer.append({"img": img, "region": imgRegion})

    if len(frame_buffer) >= BATCH_SIZE:
        process_batch(frame_buffer)
        frame_buffer = []

cap.release()

cv2.destroyAllWindows()

monitor.save_report()


