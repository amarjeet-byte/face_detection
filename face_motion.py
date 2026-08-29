import cv2
import numpy as np
from ultralytics import YOLO
import math
import os
import time




NIGHT_GAMMA = 1.4
CLAHE_CLIP = 1.5
CLAHE_GRID = (8, 8)

def enhance_night(frame):

    # Gamma correction
    gamma = NIGHT_GAMMA

    table = np.array(
        [
            ((i / 255.0) ** (1.0 / gamma)) * 255
            for i in range(256)
        ],
        dtype=np.uint8
    )

    enhanced = cv2.LUT(frame, table)

    # CLAHE
    lab = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP,
        tileGridSize=CLAHE_GRID
    )

    l = clahe.apply(l)

    enhanced = cv2.merge(
        (l, a, b)
    )

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    return enhanced


# ============================================================
# CONFIGURATION
# ============================================================

# IMPORTANT:
# Change this if your model is somewhere else.
MODEL_PATH = r"C:\Python\face_detection\yolo_project\yolo_face\yolo-face\yolov11n-face.pt"

CAMERA_INDEX = 0

CONFIDENCE_THRESHOLD = 0.40

# Minimum movement in pixels to consider a face moving
MOTION_THRESHOLD = 12

# Optional image degradation
APPLY_BLUR = False
APPLY_NOISE = False
APPLY_NIGHT_MODE = False

# Blur strength
BLUR_KERNEL = 5

# Noise strength
NOISE_STD = 15

# Camera resolution
FRAME_WIDTH = 2160
FRAME_HEIGHT = 1080
FPS = 60


# ============================================================
# CHECK MODEL
# ============================================================

print("Loading face detection model...")

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model file not found!")
    print("Expected model:")
    print(MODEL_PATH)
    print("\nPlease check MODEL_PATH.")
    exit()

model = YOLO(MODEL_PATH)
print("YOLO device:", model.device)

print("Model loaded successfully!")


# ============================================================
# CAMERA
# ============================================================

print("\nStarting camera...")

# Windows DirectShow backend
cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_MSMF
)

if not cap.isOpened():

    print("ERROR: Could not open camera.")
    print("Trying default Windows camera backend...")

    cap.release()

    cap = cv2.VideoCapture(CAMERA_INDEX)


if not cap.isOpened():

    print("\nERROR: Camera could not be opened.")
    print("Check Windows camera permissions.")
    exit()


# ============================================================
# CAMERA SETTINGS
# ============================================================

# Request MJPEG format
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

cap.set(
    cv2.CAP_PROP_FPS,
    FPS
)


print("Camera opened successfully!")

print(
    "Resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

print(
    "FPS:",
    cap.get(cv2.CAP_PROP_FPS)
)


# ============================================================
# FACE TRACKING DATA
# ============================================================

previous_faces = {}

next_face_id = 0


# ============================================================
# ADD GAUSSIAN NOISE
# ============================================================

def add_noise(image, std=15):

    noise = np.random.normal(
        0,
        std,
        image.shape
    )

    noisy_image = (
        image.astype(np.float32)
        + noise
    )

    noisy_image = np.clip(
        noisy_image,
        0,
        255
    )

    return noisy_image.astype(np.uint8)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_frame(frame):

    processed = frame.copy()

    # --------------------------------------------------------
    # BLUR
    # --------------------------------------------------------

    if APPLY_BLUR:

        processed = cv2.GaussianBlur(
            processed,
            (
                BLUR_KERNEL,
                BLUR_KERNEL
            ),
            0
        )

    # --------------------------------------------------------
    # NOISE
    # --------------------------------------------------------

    if APPLY_NOISE:

        processed = add_noise(
            processed,
            NOISE_STD
        )


    ##### Night Mode #####
    if APPLY_NIGHT_MODE:
        processed = enhance_night(frame)

    return processed



# ============================================================
# DISTANCE BETWEEN TWO POINTS
# ============================================================

def calculate_distance(point1, point2):

    x1, y1 = point1
    x2, y2 = point2

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


# ============================================================
# FIND EXISTING FACE
# ============================================================

def find_matching_face(
    center,
    previous_faces
):

    best_id = None
    best_distance = float("inf")

    for face_id, data in previous_faces.items():

        previous_center = data["center"]

        distance = calculate_distance(
            center,
            previous_center
        )

        if distance < best_distance:

            best_distance = distance
            best_id = face_id

    # Only match if reasonably close
    if best_distance < 100:

        return best_id, best_distance

    return None, None


# ============================================================
# MAIN LOOP
# ============================================================

print("\n--------------------------------")
print("Face Detection + Motion")
print("--------------------------------")
print("Press Q = Quit")
print("Press B = Toggle Blur")
print("Press N = Toggle Noise")
print("--------------------------------\n")

prev_time = time.time()
fps = 0

while True:

    # ========================================================
    # READ FRAME
    # ========================================================

    ret, frame = cap.read()

    if not ret:

        print("ERROR: Could not read frame.")

        break


    # ========================================================
    # PREPROCESS
    # ========================================================

    processed_frame = preprocess_frame(
        frame
    )


    # ========================================================
    # YOLO FACE DETECTION
    # ========================================================

    results = model.predict(
        source=processed_frame,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=320,
        verbose=False
    )

    result = results[0]


    # Current frame faces
    current_faces = {}


    # ========================================================
    # PROCESS DETECTIONS
    # ========================================================

    for box in result.boxes:

        # ----------------------------------------------------
        # BOUNDING BOX
        # ----------------------------------------------------

        x1, y1, x2, y2 = box.xyxy[0]

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence = float(
            box.conf[0]
        )


        # ----------------------------------------------------
        # FACE CENTER
        # ----------------------------------------------------

        center_x = int(
            (x1 + x2) / 2
        )

        center_y = int(
            (y1 + y2) / 2
        )

        center = (
            center_x,
            center_y
        )


        # ====================================================
        # MATCH FACE WITH PREVIOUS FRAME
        # ====================================================

        face_id, distance = find_matching_face(
            center,
            previous_faces
        )


        # ====================================================
        # NEW FACE
        # ====================================================

        if face_id is None:

            face_id = next_face_id

            next_face_id += 1

            distance = 0


        # ====================================================
        # MOTION
        # ====================================================

        if distance > MOTION_THRESHOLD:

            motion = True

        else:

            motion = False


        # ====================================================
        # SAVE CURRENT FACE
        # ====================================================

        current_faces[face_id] = {

            "center": center,

            "box": (
                x1,
                y1,
                x2,
                y2
            ),

            "confidence": confidence,

            "motion": motion
        }


        # ====================================================
        # DRAW BOUNDING BOX
        # ====================================================

        cv2.rectangle(
            processed_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # ====================================================
        # DRAW CENTER
        # ====================================================

        cv2.circle(
            processed_frame,
            center,
            5,
            (0, 0, 255),
            -1
        )


        # ====================================================
        # MOTION TEXT
        # ====================================================

        if motion:

            motion_text = "MOVING"

        else:

            motion_text = "STATIONARY"


        # ====================================================
        # LABEL
        # ====================================================

        label = (
            f"Face {face_id} | "
            f"{confidence * 100:.1f}% | "
            f"{motion_text}"
        )


        # ====================================================
        # TEXT BACKGROUND
        # ====================================================

        (
            text_width,
            text_height
        ), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )


        # Prevent rectangle from going outside frame
        label_y1 = max(
            0,
            y1 - text_height - 10
        )

        label_y2 = max(
            text_height + 10,
            y1
        )

        cv2.rectangle(
            processed_frame,
            (x1, label_y1),
            (
                x1 + text_width + 5,
                label_y2
            ),
            (0, 255, 0),
            -1
        )


        # ====================================================
        # DRAW TEXT
        # ====================================================

        text_y = max(
            text_height + 5,
            y1 - 5
        )

        cv2.putText(
            processed_frame,
            label,
            (x1 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )


        # ====================================================
        # MOVEMENT DISTANCE
        # ====================================================

        if distance is not None:

            distance_text = (
                f"Movement: "
                f"{distance:.1f} px"
            )

            cv2.putText(
                processed_frame,
                distance_text,
                (
                    x1,
                    min(
                        y2 + 25,
                        FRAME_HEIGHT - 10
                    )
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )


    # ========================================================
    # UPDATE TRACKING
    # ========================================================

    previous_faces = current_faces


    # ========================================================
    # STATUS
    # ========================================================

    face_count = len(
        current_faces
    )

    status = (
        f"Faces detected: "
        f"{face_count}"
    )


    cv2.putText(
        processed_frame,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )


    # ========================================================
    # SETTINGS DISPLAY
    # ========================================================

    blur_status = (
        "ON" if APPLY_BLUR else "OFF"
    )

    noise_status = (
        "ON" if APPLY_NOISE else "OFF"
    )

    night_mode_status = (
        "ON" if APPLY_NIGHT_MODE else "OFF"
    )


    cv2.putText(
        processed_frame,
        f"Blur(b): {blur_status}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    cv2.putText(
        processed_frame,
        f"Noise(n): {noise_status}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        processed_frame,
        f"Night_Mode(N): {night_mode_status}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(
        processed_frame,
        f"FPS: {fps:.1f}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        processed_frame,
        "Quit(q)",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "Face Detection + Motion",
        processed_frame
    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # Quit
    if key == ord("q"):

        break


    # Toggle blur
    elif key == ord("b"):

        APPLY_BLUR = not APPLY_BLUR

        print(
            "Blur:",
            APPLY_BLUR
        )


    # Toggle noise
    elif key == ord("n"):

        APPLY_NOISE = not APPLY_NOISE

        print(
            "Noise:",
            APPLY_NOISE
        )
    elif key == ord("N"):
        APPLY_NIGHT_MODE = not APPLY_NIGHT_MODE
        print(
            "Night Mode:",
            APPLY_NIGHT_MODE
        )





# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print("\nCamera stopped.")