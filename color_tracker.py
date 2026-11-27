"""Track one brightly coloured object using a tunable HSV colour range."""
import time

import cv2
import numpy as np

FRAME_SIZE = (640, 480)
MIN_CONTOUR_AREA = 300

# A useful starting range for a bright green object. Tune it in the Controls window.
DEFAULT_LOWER = (35, 80, 60)
DEFAULT_UPPER = (85, 255, 255)


def track_frame(frame, lower, upper):
    """Return the annotated frame, cleaned mask, and whether an object was found."""
    frame = cv2.resize(frame, FRAME_SIZE)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))

    # Opening removes small specks; closing fills small gaps in the detected object.
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    annotated = frame.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [contour for contour in contours if cv2.contourArea(contour) >= MIN_CONTOUR_AREA]

    found = bool(contours)
    if found:
        contour = max(contours, key=cv2.contourArea)
        x, y, width, height = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if moments["m00"]:
            center = (int(moments["m10"] / moments["m00"]),
                      int(moments["m01"] / moments["m00"]))
            cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 255, 0), 2)
            cv2.circle(annotated, center, 6, (0, 0, 255), -1)
        else:
            found = False

    if not found:
        cv2.putText(annotated, "Object lost", (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)
    return annotated, mask, found


def read_hsv_range():
    """Read the six live slider values from the Controls window."""
    lower = tuple(cv2.getTrackbarPos(name, "Controls") for name in ("H lower", "S lower", "V lower"))
    upper = tuple(cv2.getTrackbarPos(name, "Controls") for name in ("H upper", "S upper", "V upper"))
    return lower, upper


def on_frame_click(event, x, y, flags, data):
    """Set a narrow HSV range around the clicked pixel in the current frame."""
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    hsv = data["hsv"]
    hue, saturation, value = (int(channel) for channel in hsv[y, x])
    lower = (max(0, hue - 10), max(0, saturation - 70), max(0, value - 70))
    upper = (min(179, hue + 10), min(255, saturation + 70), min(255, value + 70))
    for name, amount in zip(("H lower", "S lower", "V lower"), lower):
        cv2.setTrackbarPos(name, "Controls", amount)
    for name, amount in zip(("H upper", "S upper", "V upper"), upper):
        cv2.setTrackbarPos(name, "Controls", amount)
    print(f"HSV range: lower={lower}, upper={upper}")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Could not open the webcam (camera index 0). Check the connection or close apps using it.")

    cv2.namedWindow("Controls")
    for name, maximum, initial in (
        ("H lower", 179, DEFAULT_LOWER[0]), ("H upper", 179, DEFAULT_UPPER[0]),
        ("S lower", 255, DEFAULT_LOWER[1]), ("S upper", 255, DEFAULT_UPPER[1]),
        ("V lower", 255, DEFAULT_LOWER[2]), ("V upper", 255, DEFAULT_UPPER[2]),
    ):
        cv2.createTrackbar(name, "Controls", initial, maximum, lambda value: None)

    cv2.namedWindow("Color tracker")
    click_data = {"hsv": None}
    cv2.setMouseCallback("Color tracker", on_frame_click, click_data)

    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    fps_total = 0.0
    frame_count = 0
    lost_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read a frame from the webcam; stopping.")
                break

            frame = cv2.resize(frame, FRAME_SIZE)
            click_data["hsv"] = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower, upper = read_hsv_range()
            annotated, mask, found = track_frame(frame, lower, upper)
            if not found:
                lost_frames += 1

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            smoothed_fps = instant_fps if smoothed_fps == 0.0 else 0.9 * smoothed_fps + 0.1 * instant_fps
            fps_total += instant_fps
            frame_count += 1
            cv2.putText(annotated, f"FPS: {smoothed_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Color tracker", annotated)
            cv2.imshow("Mask", mask)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                print(f"HSV range: lower={lower}, upper={upper}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        average_fps = fps_total / frame_count if frame_count else 0.0
        print(f"Average FPS: {average_fps:.1f}")
        print(f"Frames where object was lost: {lost_frames}")


if __name__ == "__main__":
    main()
