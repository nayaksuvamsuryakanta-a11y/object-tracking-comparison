

"""Day 1: webcam capture, resize, colour-space views and a live FPS overlay.

Keys:  c = colour   g = gray   h = HSV   q = quit
"""
import time

import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open the webcam. Try VideoCapture(1) or close other apps using it.")

mode = "c"
prev = time.time()
fps = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.resize(frame, (640, 480))

    if mode == "g":
        view = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif mode == "h":
        view = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    else:
        view = frame

    now = time.time()
    instant = 1.0 / max(now - prev, 1e-6)
    prev = now
    fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant  # smoothed

    cv2.putText(view, f"FPS: {fps:.1f}  mode: {mode}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("FPS counter", view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key in (ord("c"), ord("g"), ord("h")):
        mode = chr(key)

cap.release()
cv2.destroyAllWindows()
