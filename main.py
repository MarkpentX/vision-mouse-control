import cv2
import autopy
import mediapipe as mp

cap = cv2.VideoCapture(0)

width, height = autopy.screen.size()

hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
min_tracking_confidence=0.5,
min_detection_confidence=0.5)

mpDraw = mp.solutions.drawing_utils

while True:
    _, img = cap.read()
    result = hands.process(img)
    print(result)
    if result.multi_hand_landmarks:
        for id, ln in enumerate(result.multi_hand_landmarks[0].landmark):
            h, w, _ =img.shape
            cx, cy = int(ln.x * w), int(ln.y * h)
            cv2.circle(img, (int(cx), int(cy)), 5, (255, 0, 0), -1)
            print(ln)
            if id == 8:
                cv2.circle(img, (int(cx), int(cy)), 20, (255, 0, 0), cv2.FILLED)
                autopy.mouse.move(cx * width / w, cy * height / h)
        mpDraw.draw_landmarks(img, result.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS)
    cv2.imshow("Hand tracking", img)
    cv2.waitKey(1)