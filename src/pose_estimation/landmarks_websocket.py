import cv2
import mediapipe as mp
import time
from src.utils.logs import Logger

logger = Logger("landmarks_class")

class TicTacToeHand:
    def __init__(self, board_path, who_starts):
        self.board_img = cv2.imread(board_path, cv2.IMREAD_UNCHANGED)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(min_detection_confidence=0.5)
        self.board_state = [[None]*3 for _ in range(3)]
        self.finger_timers = {}
        self.board_pos = None

        self.user_symbol = 'X' if who_starts == 'user' else 'O'
        self.ai_symbol = 'O' if who_starts == 'user' else 'X'

    def _overlay_transparent(self, background, overlay, x, y, w=None, h=None):
        if overlay is None:
            return background
        if w and h:
            overlay = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA)
        bh, bw = background.shape[:2]
        h, w = overlay.shape[:2]
        if x >= bw or y >= bh:
            return background
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, bw), min(y + h, bh)
        overlay = overlay[(y1 - y):(y2 - y), (x1 - x):(x2 - x)]
        if len(overlay.shape) < 3 or overlay.shape[2] < 4:
            return background
        overlay_img = overlay[:, :, :3]
        mask = overlay[:, :, 3:] / 255.0
        background[y1:y2, x1:x2] = (1.0 - mask) * background[y1:y2, x1:x2] + mask * overlay_img
        return background

    def _get_cell_from_zone(self, fx, fy, board_x, board_y, board_w, board_h):
        if not (board_x <= fx <= board_x + board_w and board_y <= fy <= board_y + board_h):
            return None
        cell_w, cell_h = board_w // 3, board_h // 3
        col = int((fx - board_x) // cell_w)
        row = int((fy - board_y) // cell_h)
        return row, col

    def overlay_symbols(self, frame, x_img=None, o_img=None):
        if self.board_pos is None:
            return frame
        board_x, board_y, board_size, _ = self.board_pos
        frame = self._overlay_transparent(frame, self.board_img, board_x, board_y, board_size, board_size)
        cell_w, cell_h = board_size // 3, board_size // 3

        symbol_size = int(min(cell_w, cell_h) * 0.8)

        offset = (cell_w - symbol_size) // 2
        for r in range(3):
            for c in range(3):
                symbol = self.board_state[r][c]
                if symbol == 'O' and o_img is not None:
                    frame = self._overlay_transparent(frame, o_img, board_x + c*cell_w + offset, board_y + r*cell_h + offset, symbol_size, symbol_size)
                elif symbol == 'X' and x_img is not None:
                    frame = self._overlay_transparent(frame, x_img, board_x + c*cell_w + offset, board_y + r*cell_h + offset, symbol_size, symbol_size)
        return frame

    def detect_user_move(self, frame, finger_hold_time=1.5, user_symbol_img=None):
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        board_size = min(h, w) // 2
        board_x = w // 2 - board_size // 2
        board_y = h // 2 - board_size // 2
        face_results = self.face_detection.process(rgb)
        if face_results.detections:
            detection = face_results.detections[0]
            bbox = detection.location_data.relative_bounding_box
            face_width = int(bbox.width * w)
            face_height = int(bbox.height * h)
            face_x = int(bbox.xmin * w)
            face_y = int(bbox.ymin * h)
            board_size = face_width * 2
            board_size = min(board_size, min(h, w) - 20)
            board_x = face_x + face_width // 2 - board_size // 2
            board_y = face_y + face_height // 2 - board_size // 2
            board_x = max(0, min(board_x, w - board_size))
            board_y = max(0, min(board_y, h - board_size))
        self.board_pos = (board_x, board_y, board_size, board_size)
        hand_results = self.hands.process(rgb)
        current_zone = None
        if hand_results.multi_hand_landmarks and len(hand_results.multi_hand_landmarks) > 0:
            hand_landmarks = hand_results.multi_hand_landmarks[0]
            fx = int(hand_landmarks.landmark[8].x * w)
            fy = int(hand_landmarks.landmark[8].y * h)
            cv2.circle(frame, (fx, fy), 8, (0, 0, 255), -1)
            zone = self._get_cell_from_zone(fx, fy, board_x, board_y, board_size, board_size)
            if zone:
                r, c = zone
                if self.board_state[r][c] is None:
                    key = (r, c)
                    if key not in self.finger_timers:
                        self.finger_timers[key] = time.time()
                        logger.debug(f"Started finger timer for cell {r*3+c+1}")
                    elif time.time() - self.finger_timers[key] >= finger_hold_time:
                        self.board_state[r][c] = self.user_symbol
                        self.finger_timers.pop(key, None)
                        logger.info(f"User placed {self.user_symbol} at position ({r}, {c})")
                        return (r, c)
            current_zone = zone

        keys_to_reset = [k for k in self.finger_timers if k != current_zone and k is not None]
        for k in keys_to_reset:
            self.finger_timers.pop(k, None)
        frame = self.overlay_symbols(frame, x_img=None, o_img=user_symbol_img if self.user_symbol == 'O' else None)
        return None

    def ai_move(self, area_number, ai_symbol_img=None):
        if area_number < 1 or area_number > 9:
            logger.warning(f"Invalid AI move area: {area_number}")
            return False
        r = (area_number - 1) // 3
        c = (area_number - 1) % 3
        if self.board_state[r][c] is None:
            self.board_state[r][c] = self.ai_symbol
            logger.info(f"AI placed {self.ai_symbol} at cell {area_number}")
            return True
        logger.warning(f"AI move failed, cell {area_number} already occupied")
        return False

    def render_frame(self, frame, x_img=None, o_img=None):

        if self.board_pos is None:

            h, w, _ = frame.shape

            board_size = min(h, w) // 2
            board_x = w // 2 - board_size // 2
            board_y = h // 2 - board_size // 2
            self.board_pos = (board_x, board_y, board_size, board_size)
        return self.overlay_symbols(frame, x_img, o_img)

    def sync_board_state(self, ai_board):
        """Synchronize board_state with TicTacToeAI's board."""
        for i in range(3):
            for j in range(3):
                if ai_board[i][j] == 'X':
                    self.board_state[i][j] = 'X'
                elif ai_board[i][j] == 'O':
                    self.board_state[i][j] = 'O'
                else:
                    self.board_state[i][j] = None