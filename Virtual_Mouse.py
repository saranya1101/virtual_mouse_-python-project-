import cv2
import numpy as np
import pyautogui
import time
from hand_detector import HandDetector


CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FRAME_REDUCTION = 100          
SMOOTHENING = 7                

CLICK_DISTANCE = 35            
DOUBLE_CLICK_DISTANCE = 30     
RIGHT_CLICK_DISTANCE = 35      
SCROLL_SENSITIVITY = 20        
DOUBLE_CLICK_TIMEOUT = 0.4     


SCREEN_W, SCREEN_H = pyautogui.size()


pyautogui.FAILSAFE = True       
pyautogui.PAUSE = 0.0           



class VirtualMouse:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, CAMERA_WIDTH)
        self.cap.set(4, CAMERA_HEIGHT)

        self.detector = HandDetector(max_hands=1, detection_con=0.85, track_con=0.85)

        # Smooth cursor tracking
        self.prev_x, self.prev_y = 0, 0
        self.curr_x, self.curr_y = 0, 0

        self.click_timer = 0
        self.last_click_time = 0
        self.click_triggered = False
        self.double_click_triggered = False
        self.right_click_triggered = False
        self.scroll_triggered = False

        self.prev_time = 0

        self.gesture_label = "Move"
        self.gesture_color = (0, 255, 0)

    def map_to_screen(self, x, y):
        """Map camera coordinates (within reduced frame) to full screen size."""
        screen_x = np.interp(
            x,
            [FRAME_REDUCTION, CAMERA_WIDTH - FRAME_REDUCTION],
            [0, SCREEN_W],
        )
        screen_y = np.interp(
            y,
            [FRAME_REDUCTION, CAMERA_HEIGHT - FRAME_REDUCTION],
            [0, SCREEN_H],
        )
        return int(screen_x), int(screen_y)

    def smooth_cursor(self, target_x, target_y):
        """Apply exponential smoothing to reduce jitter."""
        self.curr_x = self.prev_x + (target_x - self.prev_x) / SMOOTHENING
        self.curr_y = self.prev_y + (target_y - self.prev_y) / SMOOTHENING
        self.prev_x, self.prev_y = self.curr_x, self.curr_y
        return int(self.curr_x), int(self.curr_y)

    def draw_ui(self, img, lm_list, fps):
        """Draw boundary box, FPS counter, and gesture label on frame."""
        h, w = img.shape[:2]

        cv2.rectangle(
            img,
            (FRAME_REDUCTION, FRAME_REDUCTION),
            (w - FRAME_REDUCTION, h - FRAME_REDUCTION),
            (0, 200, 255),
            2,
        )

        cv2.putText(
            img,
            f"FPS: {fps}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            img,
            f"Gesture: {self.gesture_label}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            self.gesture_color,
            2,
        )

        if lm_list:
            ix, iy = lm_list[8][1], lm_list[8][2]
            cv2.circle(img, (ix, iy), 12, (0, 255, 255), cv2.FILLED)

        return img

    def process_gestures(self, img, lm_list, fingers):
        """
        Gesture → Action Mapping
        ─────────────────────────────────────────────────────
        Index up only          → Move cursor
        Index + Middle up      → Prepare click / Left click
        Index + Middle close   → Left click
        Index + Thumb close    → Double click
        Middle + Thumb close   → Right click
        All fingers up         → Scroll mode (move hand up/down)
        Fist (all down)        → Drag (hold left button)
        """
        current_time = time.time()

        if fingers and fingers[1] and not fingers[2]:
            ix, iy = lm_list[8][1], lm_list[8][2]
            sx, sy = self.map_to_screen(ix, iy)
            cx, cy = self.smooth_cursor(sx, sy)
            pyautogui.moveTo(cx, cy)
            self.gesture_label = "Move"
            self.gesture_color = (0, 255, 0)
            self.click_triggered = False
            self.right_click_triggered = False
            self.scroll_triggered = False

        elif fingers and fingers[1] and fingers[2] and not fingers[3]:
            dist, img, _ = self.detector.find_distance(8, 12, img)
            self.gesture_label = "Ready to Click"
            self.gesture_color = (255, 165, 0)

            if dist < CLICK_DISTANCE and not self.click_triggered:
                pyautogui.click()
                self.click_triggered = True
                self.last_click_time = current_time
                self.gesture_label = "Left Click ✓"
                self.gesture_color = (0, 0, 255)
            elif dist >= CLICK_DISTANCE:
                self.click_triggered = False

        elif fingers and fingers[0] and fingers[1] and not fingers[2]:
            dist, img, _ = self.detector.find_distance(4, 8, img)
            self.gesture_label = "Ready to Double Click"
            self.gesture_color = (255, 165, 0)

            if dist < DOUBLE_CLICK_DISTANCE and not self.double_click_triggered:
                pyautogui.doubleClick()
                self.double_click_triggered = True
                self.gesture_label = "Double Click ✓"
                self.gesture_color = (0, 100, 255)
            elif dist >= DOUBLE_CLICK_DISTANCE:
                self.double_click_triggered = False

        elif fingers and fingers[0] and not fingers[1] and fingers[2]:
            dist, img, _ = self.detector.find_distance(4, 12, img)
            self.gesture_label = "Ready to Right Click"
            self.gesture_color = (200, 100, 0)

            if dist < RIGHT_CLICK_DISTANCE and not self.right_click_triggered:
                pyautogui.rightClick()
                self.right_click_triggered = True
                self.gesture_label = "Right Click ✓"
                self.gesture_color = (0, 0, 200)
            elif dist >= RIGHT_CLICK_DISTANCE:
                self.right_click_triggered = False

        elif fingers and all(fingers):
            iy = lm_list[8][2]
            mid_y = CAMERA_HEIGHT // 2

            if iy < mid_y - SCROLL_SENSITIVITY:
                pyautogui.scroll(3)
                self.gesture_label = "Scroll Up ↑"
                self.gesture_color = (255, 255, 0)
            elif iy > mid_y + SCROLL_SENSITIVITY:
                pyautogui.scroll(-3)
                self.gesture_label = "Scroll Down ↓"
                self.gesture_color = (255, 255, 0)
            else:
                self.gesture_label = "Scroll Ready"
                self.gesture_color = (200, 200, 0)

        elif fingers and not any(fingers):
            pyautogui.mouseDown()
            self.gesture_label = "Drag (Hold)"
            self.gesture_color = (128, 0, 128)
        else:
            # Release drag if fist is released
            pyautogui.mouseUp()
            self.gesture_label = "Idle"
            self.gesture_color = (150, 150, 150)

        return img

    def run(self):
        print("=" * 50)
        print("   Virtual Mouse — Hand Gesture Control")
        print("=" * 50)
        print("\nGestures:")
        print("  ☝️  Index only        → Move cursor")
        print("  ✌️  Index + Middle    → Left click (pinch)")
        print("  👌  Index + Thumb     → Double click (pinch)")
        print("  🤏  Middle + Thumb    → Right click (pinch)")
        print("  🖐️  All fingers up    → Scroll (move up/down)")
        print("  ✊  Fist              → Drag")
        print("\nPress 'Q' to quit\n")

        while True:
            success, img = self.cap.read()
            if not success:
                print("Camera error. Check connection.")
                break

            # Mirror image for natural interaction
            img = cv2.flip(img, 1)

            # Detect hand
            img = self.detector.find_hands(img, draw=True)
            lm_list = self.detector.find_position(img, draw=False)

            # FPS calculation
            curr_time = time.time()
            fps = int(1 / (curr_time - self.prev_time + 1e-9))
            self.prev_time = curr_time

            if lm_list:
                fingers = self.detector.fingers_up()
                img = self.process_gestures(img, lm_list, fingers)
            else:
                self.gesture_label = "No Hand Detected"
                self.gesture_color = (100, 100, 100)
                pyautogui.mouseUp()  # Safety: release any held button

            # Draw UI overlays
            img = self.draw_ui(img, lm_list, fps)

            cv2.imshow("Virtual Mouse — Hand Gesture Control", img)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()
        pyautogui.mouseUp()
        print("\nVirtual Mouse stopped.")



if __name__ == "__main__":
    vm = VirtualMouse()
    vm.run()