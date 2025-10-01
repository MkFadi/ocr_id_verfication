from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from web_socket.handlers import AppHandlers

app = FastAPI(title="OCR Verification Tool", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

handlers = AppHandlers()        # nur Initialisierung
app.include_router(handlers.router)   # REST registrieren
handlers.register_ws(app)             # WebSocket registrieren



# Am Ende der main.py hinzufügen:
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)