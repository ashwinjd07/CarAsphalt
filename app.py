import threading
import time
import cv2
import mediapipe as mp
import numpy as np
import pydirectinput

# gesture → PyDirectInput arrow key
KEY = {
    'up':    'up',
    'down':  'down',
    'left':  'left',
    'right': 'right'
}

class KeyRepeater(threading.Thread):
    def __init__(self, arrow_name: str):  # <-- use __init__ not _init_
        super().__init__(group=None, daemon=True)
        self.key = KEY[arrow_name]
        self._stop_event = threading.Event()


    def run(self):
        pydirectinput.keyDown(self.key)
        while not self._stop_event.is_set():
            time.sleep(0.02)
        pydirectinput.keyUp(self.key)

    def stop(self):
        self._stop_event.set()



def main():
    # ——— MediaPipe setup ———
    mp_hands = mp.solutions.hands
    hands    = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    mp_draw   = mp.solutions.drawing_utils
    cap       = cv2.VideoCapture(0)
    repeaters = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = hands.process(rgb)

            # default states
            w = s = a = d = False

            if res.multi_hand_landmarks and res.multi_handedness:
                for lm_obj, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    if hd.classification[0].label == 'Right':
                        lm = np.array([(p.x, p.y, p.z) for p in lm_obj.landmark])
                        mp_draw.draw_landmarks(frame, lm_obj, mp_hands.HAND_CONNECTIONS)

                        tips = [8, 12, 16, 20]
                        pips = [6, 10, 14, 18]
                        up_states = [(lm[t][1] < lm[p][1]) for t, p in zip(tips, pips)]
                        iU, mU, rU, pU = up_states

                        w = all(up_states)
                        s = not any(up_states)
                        a = (not iU) and mU and rU and pU
                        d = ((not rU) and iU and mU and pU) or ((not pU) and iU and mU and rU)
                        break

            # manage hold threads
            state = {'up': w, 'down': s, 'left': a, 'right': d}
            for arrow, active in state.items():
                if active and arrow not in repeaters:
                    rpt = KeyRepeater(arrow)
                    rpt.start()
                    repeaters[arrow] = rpt
                elif not active and arrow in repeaters:
                    repeaters[arrow].stop()
                    repeaters[arrow].join()
                    del repeaters[arrow]

            # prepare action label
            actions = []
            if w: actions.append("Accelerate")
            if s: actions.append("Brake")
            if a: actions.append("Left")
            if d: actions.append("Right")
            label = " + ".join(actions) if actions else "Neutral"

            # overlay label
            cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("Hand→Car Control", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass

    finally:
        for rpt in repeaters.values():
            rpt.stop()
            rpt.join()
        cap.release()
        cv2.destroyAllWindows()


main()