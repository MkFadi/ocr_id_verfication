# backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

# Robust import: works when run as `uvicorn main:app` (cwd=backend) or `uvicorn backend.main:app` (cwd=project root)
try:
    from web_socket.handlers import AppHandlers  # running inside backend/
except ModuleNotFoundError:
    from backend.web_socket.handlers import AppHandlers  # running from project root


app = FastAPI(title="OCR Verification Tool", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

handlers = AppHandlers()        # nur Initialisierung


app.include_router(handlers.router)   # REST registrieren
handlers.register_ws(app)             # WebSocket registrieren

FRONTEND_DIR = (Path(__file__).resolve().parent.parent / "frontend")

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")



    
