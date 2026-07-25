import logging
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import httpx
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Optional: GDAL/OSMnx (for geospatial features)
try:
    import osmnx as ox
    OSMNX_AVAILABLE = True
except ImportError:
    OSMNX_AVAILABLE = False

# Optional: TensorFlow (for LSTM model)
try:
    import tensorflow as tf
    from tensorflow.keras.losses import MeanSquaredError
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# ==============================
# Konfigurasi & Logging
# ==============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
# Set ENABLE_DOCS=true hanya di environment development/staging
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "false").lower() == "true"
PREDICTION_MIN_SEQ = int(os.getenv("PREDICTION_MIN_SEQ", "24"))

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY tidak ditemukan di environment.")
if not OPENWEATHER_API_KEY:
    raise RuntimeError("OPENWEATHER_API_KEY tidak ditemukan di environment.")

GOOGLE_AUTOCOMPLETE_URL = "https://maps.googleapis.com/maps/api/place/autocomplete/json"
GOOGLE_PLACE_DETAILS_URL = "https://maps.googleapis.com/maps/api/place/details/json"
GOOGLE_DIRECTIONS_URL = "https://maps.googleapis.com/maps/api/directions/json"
OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

# HTTPX clients (reusable)
_async_client: Optional[httpx.AsyncClient] = None
_sync_client: Optional[httpx.Client] = None

# OSMNX graph & edges
G = None
EDGES_GDF = None

# ML Models (will be loaded on startup)
lstm_model = None
scaler = None
rf_model = None

# ML Model Configuration
LSTM_FEATURES = ['suhu_celsius', 'featureX', 'featureY']
WINDOW_SIZE = 5

# Rate Limiter
limiter = Limiter(key_func=get_remote_address, default_limits=["200/minute"])

# ==============================
# Lifespan (menggantikan deprecated on_event)
# ==============================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Mengelola startup dan shutdown aplikasi."""
    global _async_client, _sync_client, G, EDGES_GDF
    global lstm_model, scaler, rf_model

    logger.info("📥 Loading Floovia Backend...")

    # HTTPX clients
    _async_client = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
    _sync_client = httpx.Client(timeout=httpx.Timeout(5.0))

    # OSMNX Graph (Optional)
    if OSMNX_AVAILABLE:
        logger.info("📍 Loading road graph...")
        graph_path = "medan_drive_graph.graphml"
        if os.path.exists(graph_path):
            try:
                G = ox.load_graphml(graph_path)
                EDGES_GDF = ox.graph_to_gdfs(G, nodes=False, edges=True)
                logger.info("  ✅ Road graph loaded")
            except Exception as e:
                logger.error("  ⚠️  Failed to load road graph: %s", e)
        else:
            logger.warning("  ⚠️  Road graph file not found, geospatial features disabled")
    else:
        logger.warning("  ⚠️  OSMnx not available, geospatial features disabled")

    # Load ML Models
    logger.info("🤖 Loading ML models...")
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # LSTM Model
    if TENSORFLOW_AVAILABLE:
        try:
            model_path = os.path.join(base_dir, "lstm_model.h5")
            scaler_path = os.path.join(base_dir, "scaler.pkl")
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                custom_objects = {'mse': MeanSquaredError()}
                lstm_model = load_model(model_path, custom_objects=custom_objects)
                scaler = joblib.load(scaler_path)
                logger.info("  ✅ LSTM model & scaler loaded")
            else:
                logger.warning("  ⚠️  LSTM model or scaler not found")
        except Exception as e:
            logger.error("  ⚠️  Failed to load LSTM model: %s", e)
    else:
        logger.warning("  ⚠️  TensorFlow not available, LSTM prediction disabled")

    # Random Forest Model
    if SKLEARN_AVAILABLE:
        try:
            rf_model_path = os.path.join(base_dir, "rf_flood_classifier.pkl")
            if os.path.exists(rf_model_path):
                rf_model = joblib.load(rf_model_path)
                logger.info("  ✅ Random Forest model loaded")
            else:
                logger.warning("  ⚠️  Random Forest model not found")
        except Exception as e:
            logger.error("  ⚠️  Failed to load Random Forest model: %s", e)
    else:
        logger.warning("  ⚠️  Scikit-learn not available, RF prediction disabled")

    logger.info("✅ Backend ready!")
    yield

    # --- Shutdown ---
    logger.info("🛑 Shutting down Floovia Backend...")
    if _async_client:
        await _async_client.aclose()
    if _sync_client:
        _sync_client.close()


# ==============================
# App & Middleware
# ==============================
app = FastAPI(
    title="Floovia Backend",
    version="1.0.0",
    lifespan=lifespan,
    # Swagger/ReDoc hanya aktif jika ENABLE_DOCS=true di environment
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Tambahkan security headers ke setiap response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cache-Control"] = "no-store"
    return response


# ==============================
# Model / Schema
# ==============================
class Location(BaseModel):
    lat: float = Field(..., ge=-90, le=90, description="Latitude")
    lng: float = Field(..., ge=-180, le=180, description="Longitude")


class Segment(BaseModel):
    segment_id: str
    road_name: str
    highway: str
    length_m: Optional[float]
    geometry_wkt: str


class WeatherPayload(BaseModel):
    pressure_hpa: Optional[float] = None
    temperature_c: Optional[float] = None
    humidity_percent: Optional[float] = None
    weather_condition: Optional[str] = None
    rainfall_mm: Optional[float] = None


class WeatherResponse(BaseModel):
    code: str
    weather: Optional[WeatherPayload] = None
    message: Optional[str] = None


class RoutesResponse(BaseModel):
    code: str
    routes: List[Dict[str, Any]]


class PlaceSuggestion(BaseModel):
    status: str
    predictions: List[Dict[str, Any]]


class PlaceLocation(BaseModel):
    lat: float
    lng: float


class NearestSegmentsResponse(BaseModel):
    code: str
    segments: List[Segment]


class Observation(BaseModel):
    ketinggian_air_cm: float
    curah_hujan_mm: float


class FloodPredictIn(BaseModel):
    recent: List[Observation] = Field(..., min_length=PREDICTION_MIN_SEQ)
    horizon: int = Field(12, ge=1, le=168, description="Langkah prediksi ke depan")


# ML Prediction Models
class DataPoint(BaseModel):
    suhu_celsius: float
    featureX: float
    featureY: float


class LSTMPredictRequest(BaseModel):
    data: List[DataPoint] = Field(
        ..., min_length=WINDOW_SIZE, description=f"Minimal {WINDOW_SIZE} data points"
    )


class LSTMPredictResponse(BaseModel):
    success: bool
    prediksi_waktu_surut_jam: Optional[float] = None
    error: Optional[str] = None


class FloodRiskRequest(BaseModel):
    # Sesuaikan dengan fitur yang digunakan RF model Anda saat training
    ketinggian_air_cm: float
    curah_hujan_mm: float
    # Tambahkan fitur lain sesuai model RF Anda (jika ada)


class FloodRiskResponse(BaseModel):
    success: bool
    flood_prediction: Optional[int] = None
    is_flood: Optional[bool] = None
    probability_no_flood: Optional[float] = None
    probability_flood: Optional[float] = None
    error: Optional[str] = None


# ==============================
# Helper & Caching
# ==============================

# Cache Cuaca dengan TTL sederhana (1 menit)
_WEATHER_CACHE: Dict[Tuple[float, float], Tuple[float, WeatherPayload]] = {}
_WEATHER_TTL_SECONDS = 60


def _read_weather_cache(lat_rounded: float, lng_rounded: float) -> Optional[WeatherPayload]:
    key = (lat_rounded, lng_rounded)
    item = _WEATHER_CACHE.get(key)
    if not item:
        return None
    ts, payload = item
    if time.time() - ts > _WEATHER_TTL_SECONDS:
        _WEATHER_CACHE.pop(key, None)
        return None
    return payload


def _write_weather_cache(lat_rounded: float, lng_rounded: float, payload: WeatherPayload) -> None:
    _WEATHER_CACHE[(lat_rounded, lng_rounded)] = (time.time(), payload)


def _ensure_clients_ready():
    if _async_client is None or _sync_client is None:
        raise HTTPException(status_code=503, detail="HTTP client belum siap.")


def _ensure_graph_ready():
    if G is None or EDGES_GDF is None:
        raise HTTPException(status_code=503, detail="Graph jalan belum siap.")


def _ensure_ml_models_ready():
    if lstm_model is None or scaler is None:
        raise HTTPException(status_code=503, detail="ML models belum siap.")


def _ensure_rf_model_ready():
    if rf_model is None:
        raise HTTPException(status_code=503, detail="Random Forest model belum siap.")


@lru_cache(maxsize=20000)
def _get_edge_from_point(lng: float, lat: float) -> Segment:
    """Cari segmen jalan terdekat untuk satu titik."""
    u, v, key = ox.distance.nearest_edges(G, X=lng, Y=lat)
    try:
        edge_data = EDGES_GDF.loc[(u, v, key)].to_dict()
    except KeyError:
        edge_data = EDGES_GDF.loc[(u, v, 0)].to_dict()
    return Segment(
        segment_id=f"seg_{u}_{v}",
        road_name=edge_data.get("name", "Unnamed") or "Unnamed",
        highway=edge_data.get("highway", "Unknown") or "Unknown",
        length_m=edge_data.get("length", None),
        geometry_wkt=edge_data["geometry"].wkt,
    )


# ==============================
# ML Prediction Functions
# ==============================

def prepare_lstm_input(data: pd.DataFrame) -> np.ndarray:
    """Mempersiapkan data input untuk prediksi LSTM."""
    if not all(feature in data.columns for feature in LSTM_FEATURES):
        missing_cols = [f for f in LSTM_FEATURES if f not in data.columns]
        raise ValueError(f"Missing required columns: {missing_cols}")

    data_filtered = data[LSTM_FEATURES]
    scaled = scaler.transform(data_filtered)

    if len(scaled) < WINDOW_SIZE:
        raise ValueError(f"Need at least {WINDOW_SIZE} rows of data, got {len(scaled)}")

    X_input = scaled[-WINDOW_SIZE:]
    X_input = np.expand_dims(X_input, axis=0)
    return X_input


def predict_waktu_surut(data: pd.DataFrame) -> float:
    """Prediksi waktu surut menggunakan LSTM."""
    X_input = prepare_lstm_input(data)
    y_pred = lstm_model.predict(X_input, verbose=0)
    return float(y_pred[0][0])


def predict_flood_risk(data: pd.DataFrame) -> dict:
    """Prediksi risiko banjir menggunakan Random Forest."""
    prediction_result = rf_model.predict(data)

    # Konversi output string dari model ke format numerik
    prediction_str = str(prediction_result[0])

    # Asumsikan 'Bahaya' berarti banjir (1), dan lainnya tidak (0)
    # Sesuaikan logika ini jika ada kategori lain seperti 'Waspada'
    numeric_prediction = 1 if prediction_str.lower() == 'bahaya' else 0

    try:
        probabilities = rf_model.predict_proba(data)
        prob_no_flood = float(probabilities[0][0])
        prob_flood = float(probabilities[0][1])
    except AttributeError:
        prob_no_flood = 1.0 if numeric_prediction == 0 else 0.0
        prob_flood = 1.0 if numeric_prediction == 1 else 0.0

    return {
        "prediction": numeric_prediction,
        "is_flood": bool(numeric_prediction),
        "probability_no_flood": prob_no_flood,
        "probability_flood": prob_flood,
    }


# ==============================
# Endpoints - Core Services
# ==============================

@app.get("/", summary="Health check")
def root():
    """Root endpoint untuk health check."""
    return {
        "status": "ok",
        "service": "Floovia Backend",
        "version": "1.0.0",
        "ml_models": {
            "lstm": lstm_model is not None,
            "scaler": scaler is not None,
            "random_forest": rf_model is not None,
        },
    }


@app.post(
    "/nearest_segment",
    response_model=NearestSegmentsResponse,
    summary="Batch nearest road segments",
)
@limiter.limit("10/minute")
def nearest_segments(
    request: Request,
    locs: List[Location] = Body(..., description="Daftar titik (lat, lng), maksimal 50"),
):
    """
    Kembalikan daftar segmen jalan terdekat dari tiap titik input.
    Duplicate segmen akan dihilangkan. Maksimal 50 titik per request.
    """
    _ensure_graph_ready()

    if len(locs) > 50:
        raise HTTPException(status_code=400, detail="Maksimal 50 titik per request.")

    try:
        X = [loc.lng for loc in locs]
        Y = [loc.lat for loc in locs]
        results = ox.distance.nearest_edges(G, X=X, Y=Y)

        segments: List[Segment] = []
        seen = set()
        for (u, v, key) in results:
            seg_id = f"seg_{u}_{v}"
            if seg_id in seen:
                continue
            seen.add(seg_id)
            try:
                edge = EDGES_GDF.loc[(u, v, key)].to_dict()
            except KeyError:
                edge = EDGES_GDF.loc[(u, v, 0)].to_dict()
            segments.append(
                Segment(
                    segment_id=seg_id,
                    road_name=edge.get("name", "Unnamed") or "Unnamed",
                    highway=edge.get("highway", "Unknown") or "Unknown",
                    length_m=edge.get("length", None),
                    geometry_wkt=edge["geometry"].wkt,
                )
            )

        return NearestSegmentsResponse(code="Ok", segments=segments)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Nearest segment error: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500, detail="Terjadi kesalahan saat memproses segmen jalan."
        )


@app.get("/weather", response_model=WeatherResponse, summary="Cuaca di koordinat")
@limiter.limit("60/minute")
def get_weather(
    request: Request,
    lat: float = Query(..., ge=-90, le=90, description="Latitude"),
    lng: float = Query(..., ge=-180, le=180, description="Longitude"),
):
    """
    Ambil cuaca dari OpenWeather berdasarkan koordinat (dibulatkan 2 desimal).
    Data dicache selama 1 menit untuk koordinat yang sama.
    """
    _ensure_clients_ready()

    lat_r = round(lat, 2)
    lng_r = round(lng, 2)

    cached = _read_weather_cache(lat_r, lng_r)
    if cached:
        return WeatherResponse(code="Ok", weather=cached)

    try:
        params = {
            "lat": lat_r,
            "lon": lng_r,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric",
        }
        resp = _sync_client.get(OPENWEATHER_BASE_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

        payload = WeatherPayload(
            pressure_hpa=(data.get("main") or {}).get("pressure"),
            temperature_c=(data.get("main") or {}).get("temp"),
            humidity_percent=(data.get("main") or {}).get("humidity"),
            weather_condition=((data.get("weather") or [{}])[0]).get("main"),
            rainfall_mm=(data.get("rain") or {}).get("1h") or 0.0,
        )

        _write_weather_cache(lat_r, lng_r, payload)
        return WeatherResponse(code="Ok", weather=payload)

    except httpx.HTTPStatusError as http_error:
        logger.error("OpenWeather HTTP error: %s", http_error)
        raise HTTPException(
            status_code=502, detail="Gagal mengambil data cuaca dari upstream service."
        )
    except Exception as e:
        logger.error("Weather endpoint error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal server.")


@app.get("/routes", response_model=RoutesResponse, summary="Ambil rute via Google Directions")
@limiter.limit("30/minute")
async def get_routes(
    request: Request,
    origin_lat: float = Query(..., ge=-90, le=90),
    origin_lng: float = Query(..., ge=-180, le=180),
    dest_lat: float = Query(..., ge=-90, le=90),
    dest_lng: float = Query(..., ge=-180, le=180),
):
    """
    Panggil Google Directions (mode=driving, alternatives=true) dan kembalikan rute-rutenya.
    """
    _ensure_clients_ready()
    try:
        params = {
            "origin": f"{origin_lat},{origin_lng}",
            "destination": f"{dest_lat},{dest_lng}",
            "alternatives": "true",
            "mode": "driving",
            "key": GOOGLE_API_KEY,
        }
        response = await _async_client.get(GOOGLE_DIRECTIONS_URL, params=params)
        response.raise_for_status()
        data = response.json()

        status = data.get("status")
        if status != "OK":
            detail = data.get("error_message", status)
            raise HTTPException(status_code=400, detail=f"Google Directions error: {detail}")

        return RoutesResponse(code="Ok", routes=data.get("routes", []))

    except HTTPException:
        raise
    except httpx.HTTPStatusError as http_error:
        logger.error("Google Directions HTTP error: %s", http_error)
        raise HTTPException(
            status_code=502, detail="Gagal mengambil rute dari upstream service."
        )
    except Exception as e:
        logger.error("Routes endpoint error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal server.")


@app.get("/place_suggestions", response_model=PlaceSuggestion, summary="Auto-complete tempat")
@limiter.limit("30/minute")
async def get_place_suggestions(
    request: Request,
    input: str = Query(..., min_length=1, max_length=100, description="Kata kunci pencarian tempat"),
    country: str = Query("ID", min_length=2, max_length=2, description="Kode negara ISO 3166-1 alpha-2 (uppercase)"),
):
    """
    Ambil saran tempat (autocomplete) dari Google Places. Hanya kembalikan 3 teratas.
    """
    _ensure_clients_ready()
    try:
        params = {
            "input": input,
            "key": GOOGLE_API_KEY,
            "components": f"country:{country}",
        }
        response = await _async_client.get(GOOGLE_AUTOCOMPLETE_URL, params=params)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "OK":
            detail = data.get("error_message", data.get("status"))
            raise HTTPException(status_code=400, detail=f"Google Places error: {detail}")

        predictions = (data.get("predictions") or [])[:3]
        return PlaceSuggestion(status="OK", predictions=predictions)

    except HTTPException:
        raise
    except httpx.HTTPStatusError as http_error:
        logger.error("Google Places HTTP error: %s", http_error)
        raise HTTPException(
            status_code=502, detail="Gagal mengambil saran tempat dari upstream service."
        )
    except Exception as e:
        logger.error("Place suggestions error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal server.")


@app.get("/convert_id", response_model=PlaceLocation, summary="Konversi place_id → koordinat")
@limiter.limit("30/minute")
async def convert_id(
    request: Request,
    place_id: str = Query(..., max_length=300, description="Google Place ID"),
):
    """
    Konversi Google place_id menjadi koordinat (lat, lng) menggunakan Place Details API.
    """
    _ensure_clients_ready()
    try:
        params = {"place_id": place_id, "key": GOOGLE_API_KEY}
        response = await _async_client.get(GOOGLE_PLACE_DETAILS_URL, params=params)
        response.raise_for_status()
        data = response.json()

        result = data.get("result", {})
        location = (result.get("geometry") or {}).get("location") or {}

        lat = location.get("lat")
        lng = location.get("lng")
        if lat is None or lng is None:
            raise HTTPException(
                status_code=400, detail="Latitude/Longitude tidak ditemukan pada response."
            )

        return PlaceLocation(lat=lat, lng=lng)

    except HTTPException:
        raise
    except httpx.HTTPStatusError as http_error:
        logger.error("Google Place Details HTTP error: %s", http_error)
        raise HTTPException(
            status_code=502, detail="Gagal mengambil detail tempat dari upstream service."
        )
    except Exception as e:
        logger.error("convert_id error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal server.")


# ==============================
# Endpoints - ML Predictions
# ==============================

@app.post(
    "/predict/lstm",
    response_model=LSTMPredictResponse,
    summary="Prediksi waktu surut banjir (LSTM)",
)
@limiter.limit("20/minute")
async def predict_lstm_endpoint(request: Request, body: LSTMPredictRequest):
    """
    Endpoint untuk prediksi waktu surut banjir menggunakan LSTM model.

    Membutuhkan minimal 5 data points dengan fitur:
    - suhu_celsius
    - featureX
    - featureY
    """
    _ensure_ml_models_ready()

    try:
        # Convert Pydantic models to DataFrame (gunakan model_dump, bukan dict yang deprecated)
        data_dict = [item.model_dump() for item in body.data]
        input_df = pd.DataFrame(data_dict)

        # Prediksi
        prediction = predict_waktu_surut(input_df)

        return LSTMPredictResponse(
            success=True, prediksi_waktu_surut_jam=round(prediction, 4)
        )
    except ValueError as ve:
        return LSTMPredictResponse(success=False, error=str(ve))
    except Exception as e:
        logger.error("LSTM prediction error: %s", e, exc_info=True)
        return LSTMPredictResponse(
            success=False, error="Terjadi kesalahan saat melakukan prediksi."
        )


@app.post(
    "/predict/flood_risk",
    response_model=FloodRiskResponse,
    summary="Prediksi risiko banjir (Random Forest)",
)
@limiter.limit("20/minute")
async def predict_flood_endpoint(request: Request, body: FloodRiskRequest):
    """
    Endpoint untuk prediksi risiko banjir menggunakan Random Forest classifier.

    Returns:
    - prediction: 0 (no flood) atau 1 (flood)
    - is_flood: boolean
    - probabilities: kemungkinan untuk setiap kelas
    """
    _ensure_rf_model_ready()

    try:
        # Convert to DataFrame (gunakan model_dump, bukan dict yang deprecated)
        data_dict = body.model_dump()
        input_df = pd.DataFrame([data_dict])

        # Prediksi
        result = predict_flood_risk(input_df)

        return FloodRiskResponse(
            success=True,
            flood_prediction=result["prediction"],
            is_flood=result["is_flood"],
            probability_no_flood=result["probability_no_flood"],
            probability_flood=result["probability_flood"],
        )
    except Exception as e:
        logger.error("Flood risk prediction error: %s", e, exc_info=True)
        return FloodRiskResponse(
            success=False, error="Terjadi kesalahan saat melakukan prediksi risiko banjir."
        )


# ==============================
# Legacy Endpoints (Compatibility)
# ==============================

@app.get("/model/healthz", summary="Cek status ML models")
async def model_healthz():
    """Healthcheck untuk ML models."""
    return {
        "ok": True,
        "models": {
            "lstm_loaded": lstm_model is not None,
            "scaler_loaded": scaler is not None,
            "rf_loaded": rf_model is not None,
        },
    }


@app.post("/v1/flood/predict", summary="Legacy flood prediction endpoint")
async def flood_predict_legacy(body: FloodPredictIn):
    """
    Legacy endpoint untuk backward compatibility.
    Forward ke model service jika ada, atau return error.
    """
    # Jika Anda punya model_client.py yang terpisah, gunakan itu
    # Jika tidak, return informasi bahwa endpoint ini deprecated
    raise HTTPException(
        status_code=501,
        detail="This endpoint requires separate model service. Use /predict/lstm or /predict/flood_risk instead.",
    )


# ==================================
# Endpoints - Secure Map Services
# ==================================

@app.get(
    "/map/static_image",
    summary="Get a static Google Map image with polylines",
    response_class=Response,
    responses={
        200: {
            "content": {"image/png": {}},
            "description": "Returns the static map image as a PNG.",
        },
        502: {"description": "Error fetching the image from Google's API."},
    },
)
@limiter.limit("30/minute")
async def get_static_map_image(
    request: Request,
    lat: float = Query(..., ge=-90, le=90, description="Center latitude for the map."),
    lng: float = Query(..., ge=-180, le=180, description="Center longitude for the map."),
    zoom: int = Query(15, ge=1, le=20, description="Map zoom level."),
    width: int = Query(600, ge=100, le=1024, description="Image width in pixels."),
    height: int = Query(400, ge=100, le=1024, description="Image height in pixels."),
    polylines: Optional[List[str]] = Query(
        None, description="A list of URL-encoded polylines. Maksimal 10."
    ),
):
    """
    Creates a static Google Map by proxying the request to securely add the API key.
    It can render multiple polylines on the map. The polylines should be pre-encoded.
    """
    _ensure_clients_ready()

    if polylines and len(polylines) > 10:
        raise HTTPException(status_code=400, detail="Maksimal 10 polyline per request.")

    base_url = "https://maps.googleapis.com/maps/api/staticmap"

    # Core parameters for the map
    params = {
        "center": f"{lat},{lng}",
        "zoom": str(zoom),
        "size": f"{width}x{height}",
        "maptype": "roadmap",
        "key": GOOGLE_API_KEY,
    }

    # Build the full URL
    request_url = httpx.URL(base_url, params=params)

    # Add each polyline as a separate 'path' parameter
    if polylines:
        path_params = [('path', f'weight:3|color:0x0000ff|enc:{p}') for p in polylines]
        request_url = request_url.copy_merge_params(path_params)

    try:
        # Request the image from Google's API
        response = await _async_client.get(request_url)
        response.raise_for_status()

        # Stream the raw image data directly back to the Flutter client
        return Response(content=response.content, media_type="image/png")

    except httpx.HTTPStatusError as e:
        logger.error("Static map upstream error: %s", e)
        raise HTTPException(
            status_code=502, detail="Gagal mengambil peta dari upstream service."
        )
    except Exception as e:
        logger.error("Static map internal error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal server.")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)