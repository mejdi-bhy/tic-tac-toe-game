import os
import uvicorn

print("🚀 Starting WebSocket server...")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
uvicorn.run("app.main:app", host="0.0.0.0", port=5070, reload=False)