
# Hand Gesture-Controlled Tic-Tac-Toe

Play Tic-Tac-Toe **using only your webcam** — no mouse or keyboard required! This browser-based game combines **computer vision, real-time AI, and interactive gameplay** for a fun and futuristic experience.

---

## Features

- **Gesture-Based Gameplay**: Point your index finger to select a cell and hold for ~1.5 seconds to place X or O.  
- **Face-Aware Board Positioning**: The game board automatically aligns based on your face.  
- **AI Opponent with 3 Difficulty Levels**:
  - Easy: Random moves for casual play.  
  - Medium: Blocks your winning moves and seizes opportunities.  
  - Hard: Unbeatable AI using **Minimax + Alpha-Beta pruning**.  
- **Real-Time Gameplay**: Smooth updates via WebSocket.  
- **Automatic Score Tracking**: Tracks until a match is won.  

---

## Tech Stack

- **Backend**: FastAPI + WebSocket  
- **Computer Vision**: MediaPipe, YOLOv8 pose model, OpenCV  
- **AI**: Python-based Minimax algorithm with heuristics  
- **Frontend**: HTML, CSS, and live video feed overlay  

---

## Project Structure

```

.
├── app/                   # FastAPI application
│   └── main.py            # Main FastAPI entry point
├── src/
│   ├── ai_player/         # AI logic (Minimax)
│   ├── pose_estimation/   # Hand and face detection via WebSocket
│   └── utils/             # Logging and helper utilities
├── templates/             # HTML templates
│   └── index.html
├── static/                # Static assets (images, logo, Swagger)
├── images/                # Game images (X, O, board, etc.)
├── run.py                 # Run script
├── requirements.txt       # Python dependencies
├── Dockerfile             # Docker setup
├── docker-compose.yml
├── hand_landmarker.task   # MediaPipe task file
└── yolov8n-pose.pt        # YOLOv8 pose model

````

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/tiktaktoe.git
   cd tiktaktoe
````

2. Create a virtual environment and activate it:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   .venv\Scripts\activate      # Windows
   ```
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Run the application:

   ```bash
   python run.py
   ```
5. Open your browser and navigate to `http://localhost:8000` to start playing!

---

## Docker Setup (Optional)

1. Build and run with Docker Compose:

   ```bash
   docker-compose up --build
   ```
2. Access the game at `http://localhost:5070`.

---

## Usage

* Point your index finger at a cell and hold for ~1.5 seconds to place your mark.
* Watch the AI respond instantly.
* Play until one player wins; the board resets automatically after each round.

---

## Demo

Check out the [video demo](#) to see the game in action!

---

## Contributing

Contributions, suggestions, and bug reports are welcome! Please submit issues or pull requests.

---

## License

This project is licensed under the MIT License.

---

## Tags

#Python #ComputerVision #AI #GameDev #MediaPipe #FastAPI #OpenCV #YOLOv8 #GestureControl

```


