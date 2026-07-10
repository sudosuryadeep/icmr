import os
import duckdb
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from dotenv import load_dotenv
import logging
from typing import Optional
import uvicorn

# ========== LOGGING SETUP ==========
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========== LOAD ENV ==========
load_dotenv()

# ========== CONFIG CLASS ==========
class Config:
    API_KEY = os.getenv("API_KEY", "@Aerivue")
    DATASET_URL = os.getenv("DATASET_URL", "https://huggingface.co/datasets/learnonix/icmr/resolve/main/icmr.parquet")
    DEPLOYMENT_DATE = datetime.strptime(os.getenv("DEPLOYMENT_DATE", "2026-06-27"), "%Y-%m-%d")
    EXPIRY_DAYS = int(os.getenv("EXPIRY_DAYS", 21))
    MEMORY_LIMIT = os.getenv("MEMORY_LIMIT", "800MB")
    THREADS = int(os.getenv("THREADS", 2))
    ENABLE_CACHE = os.getenv("ENABLE_CACHE", "true").lower() == "true"
    PRESERVE_ORDER = os.getenv("PRESERVE_ORDER", "false").lower() == "true"
    
    @classmethod
    def is_api_valid(cls):
        return datetime.now() < cls.DEPLOYMENT_DATE + timedelta(days=cls.EXPIRY_DAYS)
    
    @classmethod
    def get_expiry_date(cls):
        return cls.DEPLOYMENT_DATE + timedelta(days=cls.EXPIRY_DAYS)

config = Config()

# ========== GLOBAL DUCKDB CONNECTION ==========
con = None

# ========== LIFESPAN MANAGER ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    global con
    logger.info("🟢 Initializing DuckDB...")
    
    try:
        con = duckdb.connect()
        con.execute(f"PRAGMA memory_limit='{config.MEMORY_LIMIT}'")
        con.execute(f"PRAGMA threads={config.THREADS}")
        con.execute(f"SET enable_object_cache={str(config.ENABLE_CACHE).lower()}")
        con.execute(f"SET preserve_insertion_order={str(config.PRESERVE_ORDER).lower()}")
        con.execute("INSTALL httpfs; LOAD httpfs;")
        
        # Test Dataset Connection
        test_query = f"SELECT 1 FROM read_parquet('{config.DATASET_URL}') LIMIT 1"
        con.execute(test_query).fetchone()
        logger.info("🟢 Dataset connection verified!")
        
    except Exception as e:
        logger.error(f"🔴 Database initialization failed: {e}")
        raise
    
    logger.info("🟢 DuckDB ready!")
    
    yield
    
    logger.info("🟡 Closing DuckDB connection...")
    con.close()

# ========== FASTAPI APP ==========
app = FastAPI(
    title="ICMR Data Search API",
    description="Search ICMR dataset by phone, aadhar, or generic query",
    version="2.0.0",
    lifespan=lifespan
)

# ========== MIDDLEWARE ==========
@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info(f"{request.method} {request.url.path}")
    response = await call_next(request)
    return response

# ========== EXCEPTION HANDLERS ==========
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "message": exc.detail,
            "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error. Check logs.",
            "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
        }
    )

# ========== HELPER FUNCTIONS ==========
def validate_request(key: str):
    """Validate API key and expiry"""
    if key != config.API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    
    if not config.is_api_valid():
        raise HTTPException(
            status_code=403,
            detail=f"API expired on {config.get_expiry_date().strftime('%Y-%m-%d')}. Valid for 3 weeks only."
        )

def search_dataset(search_term: str):
    """Execute search query"""
    query = f"""
        SELECT name, fathersName, phoneNumber, aadharNumber, address, 
               district, pincode, state, town 
        FROM read_parquet('{config.DATASET_URL}')
        WHERE phoneNumber = ? OR aadharNumber = ?
        LIMIT 1
    """
    result = con.execute(query, [search_term, search_term]).fetchall()
    
    if not result:
        return None
    
    columns = [desc[0] for desc in con.description]
    return dict(zip(columns, result[0]))

# ========== ROUTES ==========
@app.get("/")
async def home(key: str = Query(..., description="API Key required")):
    """Health check endpoint"""
    validate_request(key)
    return {
        "status": "success",
        "message": "API Live!",
        "endpoints": ["/search", "/stats"],
        "expires_on": config.get_expiry_date().strftime("%Y-%m-%d"),
        "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
    }

@app.get("/search")
async def search_data(
    key: str = Query(..., description="API Key required"),
    number: Optional[str] = Query(None, description="Search by Phone Number"),
    aadhar: Optional[str] = Query(None, description="Search by Aadhar Number"),
    q: Optional[str] = Query(None, description="Generic search")
):
    """Search ICMR dataset by phone, aadhar, or generic term"""
    validate_request(key)
    
    if not number and not aadhar and not q:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one: number, aadhar, or q parameter"
        )
    
    search_term = q or number or aadhar
    logger.info(f"🔍 Searching for: {search_term}")
    
    try:
        data = search_dataset(search_term)
        
        if not data:
            return {
                "status": "error",
                "message": f"'{search_term}' not found in database.",
                "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
            }
        
        return {
            "status": "success",
            "data": data,
            "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
        }
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        return {
            "status": "error",
            "message": f"Database query failed: {str(e)}",
            "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
        }

@app.get("/stats")
async def stats(key: str = Query(..., description="API Key required")):
    """Get API statistics and system info"""
    validate_request(key)
    return {
        "status": "success",
        "stats": {
            "deployment_date": config.DEPLOYMENT_DATE.strftime("%Y-%m-%d"),
            "expiry_date": config.get_expiry_date().strftime("%Y-%m-%d"),
            "days_remaining": (config.get_expiry_date() - datetime.now()).days,
            "is_valid": config.is_api_valid(),
            "memory_limit": config.MEMORY_LIMIT,
            "threads": config.THREADS
        },
        "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
    }

# ========== RUN COMMAND ==========
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=os.getenv("RELOAD", "false").lower() == "true"
    )
