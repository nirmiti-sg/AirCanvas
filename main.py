
import cv2
import mediapipe as mp
import time
import numpy as np

# -----------------------------
# 1. MEDIAPIPE SETUP
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

# -----------------------------
# 2. CAMERA SETUP
# -----------------------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Camera could not be opened!")
    detector.close()
    exit()

print("Camera opened successfully!")

canvas = None
previous_point = None

# Default drawing colour: Green
draw_color = (0, 255, 0)

# Eraser radius
eraser_size = 25

# Available colours (BGR format)
colors = [
    (0, 255, 0),      # Green
    (255, 0, 0),      # Blue
    (0, 0, 255),      # Red
    (0, 255, 255),    # Yellow
    (255, 255, 255)   # White
]

erase_was_active = False

# -----------------------------
# 3. FINGER DETECTION
# -----------------------------

def detect_fingers(hand):

    index_up = hand[8].y < hand[6].y
    middle_up = hand[12].y < hand[10].y
    ring_up = hand[16].y < hand[14].y
    little_up = hand[20].y < hand[18].y

    return index_up, middle_up, ring_up, little_up


# -----------------------------
# 4. MAIN PROGRAM
# -----------------------------

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("ERROR: Could not read camera frame!")
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        if canvas is None:
            canvas = np.zeros(
                (height, width, 3),
                dtype=np.uint8
            )

        # -----------------------------
        # 5. DISPLAY COLOUR PALETTE
        # -----------------------------

        for i, color in enumerate(colors):

            x = 50 + i * 100

            cv2.rectangle(
                frame,
                (x, 10),
                (x + 60, 70),
                color,
                cv2.FILLED
            )

            if color == draw_color:

                cv2.rectangle(
                    frame,
                    (x - 3, 7),
                    (x + 63, 73),
                    (255, 255, 255),
                    2
                )

        # -----------------------------
        # 6. MEDIAPIPE HAND DETECTION
        # -----------------------------

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = time.monotonic_ns() // 1_000_000

        result = detector.detect_for_video(
            mp_image, timestamp
        )

        # -----------------------------
        # 7. HAND TRACKING
        # -----------------------------

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            index_up, middle_up, ring_up, little_up = detect_fingers(hand)

            tip_x = int(hand[8].x * width)
            tip_y = int(hand[8].y * height)

            # Index fingertip is used for drawing,
            # colour selection and clearing.

            little_x = int(hand[20].x * width)
            little_y = int(hand[20].y * height)

            # Draw hand landmarks
            for point in hand:

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    cv2.FILLED
                )

            # -----------------------------
            # 8. CLEAR ENTIRE CANVAS
            # -----------------------------

            if index_up and middle_up and ring_up and not little_up:

                previous_point = None

                if not erase_was_active:
                    canvas[:] = 0

                erase_was_active = True

                cv2.putText(
                    frame,
                    "CANVAS CLEARED",
                    (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # -----------------------------
            # 9. COLOUR SELECTION
            # -----------------------------

            elif index_up and middle_up and not ring_up and not little_up:

                previous_point = None
                erase_was_active = False

                cv2.putText(
                    frame,
                    "SELECT COLOUR",
                    (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                for i, color in enumerate(colors):

                    x = 50 + i * 100

                    if (
                        x <= tip_x <= x + 60
                        and 10 <= tip_y <= 70
                    ):

                        draw_color = color

            # -----------------------------
            # 10. PRECISION ERASER
            # -----------------------------

            elif little_up and not any(
                [index_up, middle_up, ring_up]
            ):

                previous_point = None
                erase_was_active = False

                cv2.circle(
                    canvas,
                    (little_x, little_y),
                    eraser_size,
                    (0, 0, 0),
                    cv2.FILLED
                )

                # Display eraser position
                cv2.circle(
                    frame,
                    (little_x, little_y),
                    eraser_size,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "ERASER",
                    (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

            # -----------------------------
            # 11. DRAWING LOGIC
            # -----------------------------

            elif index_up and not any(
                [middle_up, ring_up, little_up]
            ):

                erase_was_active = False

                current_point = (tip_x, tip_y)

                if previous_point is not None:

                    cv2.line(
                        canvas,
                        previous_point,
                        current_point,
                        draw_color,
                        8
                    )

                previous_point = current_point

                cv2.putText(
                    frame,
                    "DRAWING",
                    (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    draw_color,
                    2
                )

            else:

                previous_point = None
                erase_was_active = False

        else:

            previous_point = None
            erase_was_active = False

        # -----------------------------
        # 12. COMBINE CAMERA AND CANVAS
        # -----------------------------

        output = cv2.addWeighted(
            frame, 1,
            canvas, 1, 0
        )

        cv2.imshow("AIR CANVAS", output)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    # -----------------------------
    # 13. CLEANUP
    # -----------------------------

    camera.release()
    detector.close()
    cv2.destroyAllWindows()
