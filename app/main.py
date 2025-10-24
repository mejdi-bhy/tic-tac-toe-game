import asyncio
import os
import json
import cv2
import base64
import numpy as np
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.websockets import WebSocketDisconnect

from src.utils.logs import Logger
from src.pose_estimation.landmarks_websocket import TicTacToeHand
from src.ai_player.minmax import TicTacToeAI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
static_dir = os.path.join(base_dir, "static")
templates_dir = os.path.join(base_dir, "templates")
images_dir = os.path.join(base_dir, "images")

app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

logger = Logger("main_apis")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    settings = None
    board_path = os.path.join(images_dir, "map.png")
    o_img_path = os.path.join(images_dir, "o.png")
    x_img_path = os.path.join(images_dir, "x.png")

    game = None
    o_img = cv2.imread(o_img_path, cv2.IMREAD_UNCHANGED)
    x_img = cv2.imread(x_img_path, cv2.IMREAD_UNCHANGED)

    if o_img is None:
        logger.error(f"Failed to load O image from {o_img_path}")
    if x_img is None:
        logger.error(f"Failed to load X image from {x_img_path}")

    ai_game = None
    is_user_turn = None
    user_symbol = None
    ai_symbol = None

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("channel") == "init-settings":
                settings = msg.get("data")
                session_id = settings.get("session_id")
                is_user_turn = settings["who_starts"] == "user"
                user_symbol = 'X' if settings["who_starts"] == "user" else 'O'
                ai_symbol = 'O' if settings["who_starts"] == "user" else 'X'

                game = TicTacToeHand(board_path=board_path, who_starts=settings["who_starts"])
                ai_game = TicTacToeAI(
                    first_player=settings["who_starts"],
                    max_wins=settings["rounds_to_play"],
                    level=settings["difficulty"]
                )

                if settings["who_starts"] == "ai" and ai_game.first_ai_move:
                    ai_i, ai_j = ai_game.first_ai_move
                    game.ai_move(ai_i * 3 + ai_j + 1, ai_symbol_img=x_img if ai_symbol == 'X' else o_img)
                    ai_game.board[ai_i][ai_j] = ai_game.AI
                    ai_game.first_ai_move = None
                    is_user_turn = True

                    await websocket.send_text(json.dumps({
                        "channel": "ai-response",
                        "data": {
                            "ai_move": {"row": ai_i, "col": ai_j},
                            "scores": ai_game.get_scores(),
                            "game_count": ai_game.game_count,
                            "winner": None
                        }
                    }))

                await websocket.send_text(json.dumps({"channel": "init-ok"}))
                continue

            if msg.get("channel") == "reset-match":
                ai_game.scores = {'AI': 0, 'draws': 0}
                ai_game.game_count = 0
                ai_game._reset_board()
                ai_game.first_ai_move = ai_game._find_best_move() if settings["who_starts"] == "ai" else None

                game.board_state = [[None]*3 for _ in range(3)]
                game.finger_timers = {}
                game.board_pos = None
                is_user_turn = settings["who_starts"] == "user"

                if settings["who_starts"] == "ai" and ai_game.first_ai_move:
                    ai_i, ai_j = ai_game.first_ai_move
                    game.ai_move(ai_i * 3 + ai_j + 1, ai_symbol_img=x_img if ai_symbol == 'X' else o_img)
                    ai_game.board[ai_i][ai_j] = ai_game.AI
                    ai_game.first_ai_move = None
                    is_user_turn = True

                await websocket.send_text(json.dumps({
                    "channel": "reset-ok",
                    "data": {
                        "scores": ai_game.get_scores(),
                        "game_count": ai_game.game_count,
                        "board_state": game.board_state
                    }
                }))
                continue

            if msg.get("channel") == "game-frames":
                nparr = np.frombuffer(base64.b64decode(msg["data"]), np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                user_move = None
                if is_user_turn:
                    user_symbol_img = x_img if user_symbol == 'X' else o_img
                    user_move = game.detect_user_move(frame, finger_hold_time=1.5, user_symbol_img=user_symbol_img)

                    if user_move:
                        i, j = user_move
                        try:
                            prev_game_count = ai_game.game_count
                            ai_i, ai_j, scores, game_count = ai_game.make_player_move(session_id, i, j)
                            winner = None
                            if scores.get(session_id, 0) >= settings["rounds_to_play"]:
                                winner = "You"
                            elif scores.get("AI", 0) >= settings["rounds_to_play"]:
                                winner = "AI"

                            if ai_i != -1:
                                game.ai_move(ai_i * 3 + ai_j + 1, ai_symbol_img=x_img if ai_symbol == 'X' else o_img)

                            await websocket.send_text(json.dumps({
                                "channel": "ai-response",
                                "data": {
                                    "ai_move": {"row": ai_i, "col": ai_j} if ai_i != -1 else None,
                                    "scores": scores,
                                    "game_count": game_count,
                                    "winner": winner,
                                    "board_state": game.board_state
                                }
                            }))

                            if winner:
                                ai_game._maybe_reset_match()
                                ai_game._reset_board()
                                game.board_state = [[None]*3 for _ in range(3)]
                                game.finger_timers = {}
                                game.board_pos = None
                                is_user_turn = settings["who_starts"] == "user" if winner == "You" else False

                                await websocket.send_text(json.dumps({
                                    "channel": "game-over",
                                    "data": {
                                        "winner": winner,
                                        "scores": ai_game.get_scores(),
                                        "game_count": ai_game.game_count,
                                        "board_state": game.board_state
                                    }
                                }))
                            elif game_count > prev_game_count:

                                game.board_state = [[None]*3 for _ in range(3)]
                                if settings["who_starts"] == "ai":
                                    ai_game.first_ai_move = ai_game._find_best_move()
                                    if ai_game.first_ai_move:
                                        ai_i, ai_j = ai_game.first_ai_move
                                        game.ai_move(ai_i * 3 + ai_j + 1, ai_symbol_img=x_img if ai_symbol == 'X' else o_img)
                                        ai_game.board[ai_i][ai_j] = ai_game.AI
                                        ai_game.first_ai_move = None

                            is_user_turn = True if not winner else False

                        except ValueError as e:
                            user_move = None

                frame = game.render_frame(frame, x_img=x_img, o_img=o_img)
                frame = cv2.flip(frame, 1)
                _, buffer = cv2.imencode('.jpg', frame)
                processed_b64 = base64.b64encode(buffer).decode('utf-8')

                await websocket.send_text(json.dumps({
                    "channel": "game-frames-display",
                    "data": processed_b64
                }))

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
        await websocket.send_text(json.dumps({"channel": "error", "data": str(e)}))
