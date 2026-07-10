import os
import sys
import logging
import duckdb
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from dotenv import load_dotenv
from typing import Optional
import uvicorn

# ========== LOGGING SETUP ==========
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logger.info(f"🐍 Python version: {sys.version}")
logger.info(f"📂 Current directory: {os.getcwd()}")

# ========== LOAD ENV ==========
load_dotenv()

# ========== CONFIG CLASS ==========
class Config:
    API_KEY = os.getenv("API_KEY", "@Aerivue")
    DATASET_URL = os.getenv("DATASET_URL", "https://huggingface.co/datasets/learnonix/icmr/resolve/main/icmr.parquet")
    DEPLOYMENT_DATE = datetime.strptime(os.getenv("DEPLOYMENT_DATE", "2026-06-27"), "%Y-%m-%d")
    EXPIRY_DAYS = int(os.getenv("EXPIRY_DAYS", 21))
    MEMORY_LIMIT = os.getenv("MEMORY_LIMIT", "400MB")  # Render free tier safe
    THREADS = int(os.getenv("THREADS", 2))
    PORT = int(os.getenv("PORT", 10000))
    
    @classmethod
    def is_api_valid(cls):
        return datetime.now() < cls.DEPLOYMENT_DATE + timedelta(days=cls.EXPIRY_DAYS)
    
    @classmethod
    def get_expiry_date(cls):
        return cls.DEPLOYMENT_DATE + timedelta(days=cls.EXPIRY_DAYS)

config = Config()

# ========== GLOBAL VARIABLES ==========
con = None
TABLE_EXISTS = False
TABLE_LOADING = False

# ========== LIFESPAN MANAGER ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    global con, TABLE_EXISTS, TABLE_LOADING
    
    logger.info("🟢 Initializing DuckDB...")
    
    try:
        con = duckdb.connect()
        con.execute(f"PRAGMA memory_limit='{config.MEMORY_LIMIT}'")
        con.execute(f"PRAGMA threads={config.THREADS}")
        con.execute("SET enable_object_cache=true")
        con.execute("SET preserve_insertion_order=false")
        con.execute("INSTALL httpfs; LOAD httpfs;")
        logger.info("✅ DuckDB initialized successfully!")
        
        # Load dataset in background (non-blocking)
        TABLE_LOADING = True
        logger.info("📥 Loading dataset in background (this may take 30-60 seconds)...")
        
        try:
            # Create table from parquet
            con.execute(f"""
                CREATE OR REPLACE TABLE icmr_data AS 
                SELECT * FROM read_parquet('{config.DATASET_URL}')
            """)
            
            # Create indexes for fast search
            con.execute("CREATE INDEX IF NOT EXISTS idx_phone ON icmr_data(phoneNumber)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_aadhar ON icmr_data(aadharNumber)")
            
            # Get row count
            count = con.execute("SELECT COUNT(*) FROM icmr_data").fetchone()[0]
            TABLE_EXISTS = True
            logger.info(f"✅ Dataset loaded successfully! Total rows: {count:,}")
            
        except Exception as e:
            logger.error(f"❌ Dataset load failed: {e}")
            TABLE_EXISTS = False
        
        finally:
            TABLE_LOADING = False
            
    except Exception as e:
        logger.error(f"❌ DuckDB initialization failed: {e}")
        con = None
    
    yield
    
    logger.info("🟡 Closing DuckDB connection...")
    if con:
        con.close()

# ========== FASTAPI APP ==========
app = FastAPI(
    title="ICMR Data Search API",
    description="Search ICMR dataset by phone, aadhar, or generic query",
    version="3.0.0",
    lifespan=lifespan
)

# ========== MIDDLEWARE ==========
@app.middleware("http")
async def log_performance(request, call_next):
    start = datetime.now()
    response = await call_next(request)
    duration = (datetime.now() - start).total_seconds()
    logger.info(f"⏱️ {request.method} {request.url.path} took {duration:.2f}s")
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
    global TABLE_EXISTS, TABLE_LOADING
    
    if TABLE_LOADING:
        raise HTTPException(status_code=503, detail="Dataset is still loading. Please wait 30-60 seconds.")
    
    if not TABLE_EXISTS:
        raise HTTPException(status_code=503, detail="Dataset not available. Check logs.")
    
    query = """
        SELECT name, fathersName, phoneNumber, aadharNumber, 
               address, district, pincode, state, town 
        FROM icmr_data
        WHERE phoneNumber = ? 
           OR aadharNumber = ?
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
        "data_loaded": TABLE_EXISTS,
        "data_loading": TABLE_LOADING,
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
        
    except HTTPException:
        raise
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
    
    row_count = 0
    if TABLE_EXISTS:
        row_count = con.execute("SELECT COUNT(*) FROM icmr_data").fetchone()[0]
    
    return {
        "status": "success",
        "stats": {
            "deployment_date": config.DEPLOYMENT_DATE.strftime("%Y-%m-%d"),
            "expiry_date": config.get_expiry_date().strftime("%Y-%m-%d"),
            "days_remaining": max(0, (config.get_expiry_date() - datetime.now()).days),
            "is_valid": config.is_api_valid(),
            "memory_limit": config.MEMORY_LIMIT,
            "threads": config.THREADS,
            "data_loaded": TABLE_EXISTS,
            "data_loading": TABLE_LOADING,
            "total_rows": row_count
        },
        "developer": {"name": "@Aerivue", "team": "TEAM DARK KNIGHT APIs"}
    }

@app.get("/ping")
async def ping():
    """Simple ping endpoint for health checks"""
    return {"ping": "pong", "timestamp": datetime.now().isoformat()}

@app.get("/health")
async def health():
    """Detailed health check"""
    return {
        "status": "healthy",
        "data_loaded": TABLE_EXISTS,
        "data_loading": TABLE_LOADING,
        "database_connected": con is not None
    }

# ========== RUN COMMAND ==========
if __name__ == "__main__":
    logger.info(f"🚀 Starting server on port {config.PORT}")
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=config.PORT,
        log_level="info",
        reload=False  # IMPORTANT: Keep False in production
    )
