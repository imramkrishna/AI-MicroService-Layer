from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from routes.v1.chat import router as chat_router
from routes.v1.rag import router as rag_router
from routes.v1.process_file import router as process_file_router
from routes.v1.local_rag import router as local_rag_router
from lib.error_utils import setup_logging, create_error_response, AppError
import logging
import os
from dotenv import load_dotenv
from datetime import datetime
from zoneinfo import ZoneInfo
load_dotenv()


# Configure logging
log_level = os.getenv("LOG_LEVEL")
log_file = os.getenv("LOG_FILE")
setup_logging(level=log_level, log_file=log_file)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Microservice", version="1.0.0")

app.include_router(chat_router, prefix="/api/v1", tags=["chat"])
app.include_router(rag_router, prefix="/api/v1", tags=["rag"])
app.include_router(process_file_router, prefix="/api/v1", tags=["file-processing"])
app.include_router(local_rag_router, prefix="/api/v1", tags=["local-rag"])

@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    """Handle custom AppError exceptions"""
    exc.log_error()
    return JSONResponse(
        status_code=400,
        content=exc.to_error_response()
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions"""
    logger.exception(f"Unexpected error: {exc}")
    return JSONResponse(
        status_code=500,
        content=create_error_response(
            "InternalError",
            "An unexpected error occurred",
            details=str(exc) if os.getenv("DEBUG") == "true" else None
        )
    )

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests and responses"""
    logger.info(f"Request: {request.method} {request.url.path}")
    try:
        response = await call_next(request)
        logger.info(f"Response: {response.status_code}")
        return response
    except Exception as e:
        logger.error(f"Request failed: {e}")
        raise


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": app.version,
        "timestamp": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)