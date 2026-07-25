import logging
import time
from datetime import datetime

import firebase_admin
import pytz
import requests
from firebase_admin import firestore
from firebase_functions import scheduler_fn

# ==============================
# Logging
# ==============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ==============================
# Konstanta
# ==============================
FLOOVIA_API_URL = "https://floovia-api-334714569491.asia-southeast2.run.app/weather"
API_TIMEOUT_SECONDS = 15
MAX_RETRIES = 3

KECAMATAN_LIST = [
    {"id": "MedanAmplas", "lat": 3.5285, "lon": 98.7001},
    {"id": "MedanArea", "lat": 3.5794, "lon": 98.6975},
    {"id": "MedanBarat", "lat": 3.6012, "lon": 98.6631},
    {"id": "MedanBaru", "lat": 3.5755, "lon": 98.6597},
    {"id": "MedanBelawan", "lat": 3.7711, "lon": 98.6835},
    {"id": "MedanDeli", "lat": 3.6748, "lon": 98.6942},
    {"id": "MedanDenai", "lat": 3.5583, "lon": 98.7145},
    {"id": "MedanHelvetia", "lat": 3.6163, "lon": 98.6412},
    {"id": "MedanJohor", "lat": 3.5358, "lon": 98.6565},
    {"id": "MedanKota", "lat": 3.5768, "lon": 98.6833},
    {"id": "MedanLabuhan", "lat": 3.7231, "lon": 98.6738},
    {"id": "MedanMaimun", "lat": 3.5681, "lon": 98.6766},
    {"id": "MedanMarelan", "lat": 3.7121, "lon": 98.6575},
    {"id": "MedanPerjuangan", "lat": 3.6062, "lon": 98.6925},
    {"id": "MedanPetisah", "lat": 3.5901, "lon": 98.6601},
    {"id": "MedanPolonia", "lat": 3.5574, "lon": 98.6732},
    {"id": "MedanSelayang", "lat": 3.5591, "lon": 98.6291},
    {"id": "MedanSunggal", "lat": 3.5947, "lon": 98.6180},
    {"id": "MedanTembung", "lat": 3.6033, "lon": 98.7237},
    {"id": "MedanTimur", "lat": 3.6201, "lon": 98.6845},
    {"id": "MedanTuntungan", "lat": 3.5312, "lon": 98.6015},
]

# ==============================
# Firestore Client (Lazy Init)
# ==============================
_db = None


def get_db():
    """Lazy initialization untuk Firestore client."""
    global _db
    if _db is None:
        if not firebase_admin._apps:
            firebase_admin.initialize_app()
        _db = firestore.client()
    return _db


# ==============================
# Helper Functions
# ==============================

def _fetch_weather_with_retry(lat: float, lon: float) -> dict:
    """
    Fetch data cuaca dari Floovia API dengan retry logic dan exponential backoff.
    Raises requests.exceptions.RequestException jika semua percobaan gagal.
    """
    api_params = {"lat": lat, "lng": lon}
    last_error: Exception = RuntimeError("Tidak ada percobaan dilakukan.")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                FLOOVIA_API_URL,
                params=api_params,
                timeout=API_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            last_error = e
            if attempt < MAX_RETRIES:
                wait_seconds = 2 ** attempt  # 2s, 4s
                logger.warning(
                    "Percobaan %d/%d gagal (akan retry dalam %ds): %s",
                    attempt,
                    MAX_RETRIES,
                    wait_seconds,
                    type(e).__name__,
                )
                time.sleep(wait_seconds)
            else:
                logger.error(
                    "Semua %d percobaan gagal: %s", MAX_RETRIES, type(e).__name__
                )

    raise last_error


def _validate_and_extract_weather(weather_data: dict, kecamatan_id: str):
    """
    Validasi dan ekstrak data cuaca dari response API.

    Returns:
        Tuple (temperature_c, rainfall_mm) jika valid, atau (None, None) jika tidak valid.
    """
    temperature_c = weather_data.get("temperature_c")
    rainfall_mm = weather_data.get("rainfall_mm")

    # Validasi suhu
    if temperature_c is None:
        return None, None

    if not isinstance(temperature_c, (int, float)):
        logger.warning(
            "Tipe suhu tidak valid untuk %s: %s", kecamatan_id, type(temperature_c).__name__
        )
        return None, None

    if not (-10.0 <= float(temperature_c) <= 60.0):
        logger.warning(
            "Suhu di luar rentang normal untuk %s: %s°C", kecamatan_id, temperature_c
        )
        return None, None

    # Validasi curah hujan (boleh None, default ke 0.0)
    if rainfall_mm is None:
        rainfall_mm = 0.0
    elif not isinstance(rainfall_mm, (int, float)) or float(rainfall_mm) < 0:
        logger.warning(
            "Curah hujan tidak valid untuk %s: %s, direset ke 0.0",
            kecamatan_id,
            rainfall_mm,
        )
        rainfall_mm = 0.0

    return float(temperature_c), float(rainfall_mm)


# ==============================
# Cloud Function
# ==============================

@scheduler_fn.on_schedule(
    schedule="0 * * * *",
    timezone="Asia/Jakarta",
    region="asia-southeast2",
)
def collect_weather_data_scheduled(event: scheduler_fn.ScheduledEvent) -> None:
    """
    Fungsi terjadwal yang mengumpulkan data cuaca setiap jam
    dan menyimpannya ke Firestore collection 'weather_daily'.
    """
    try:
        db = get_db()

        tz = pytz.timezone("Asia/Jakarta")
        now = datetime.now(tz)
        date_string = now.strftime("%Y-%m-%d")
        hour_string = now.strftime("%H:00")

        logger.info(
            "Memulai pengumpulan data cuaca — tanggal: %s, jam: %s", date_string, hour_string
        )

        success_count = 0
        fail_count = 0

        for kecamatan in KECAMATAN_LIST:
            kecamatan_id = kecamatan["id"]
            try:
                # Fetch data dengan retry
                data = _fetch_weather_with_retry(kecamatan["lat"], kecamatan["lon"])

                # Validasi dan ekstrak data cuaca dari nested dict "weather"
                weather_data = data.get("weather") or {}
                temperature_c, rainfall_mm = _validate_and_extract_weather(
                    weather_data, kecamatan_id
                )

                if temperature_c is None:
                    logger.warning("Data tidak valid untuk %s, skipping.", kecamatan_id)
                    fail_count += 1
                    continue

                # Simpan ke Firestore
                doc_id = f"{kecamatan_id}_{date_string}"
                doc_ref = db.collection("weather_daily").document(doc_id)
                data_to_save = {
                    hour_string: {
                        "curah_hujan": rainfall_mm,
                        "suhu": temperature_c,
                    }
                }

                doc_ref.set(data_to_save, merge=True)
                success_count += 1

            except requests.exceptions.RequestException as e:
                # Error tipe saja yang di-log, bukan pesan detail (mencegah info sensitif bocor)
                logger.error(
                    "Error API untuk %s setelah %d percobaan: %s",
                    kecamatan_id,
                    MAX_RETRIES,
                    type(e).__name__,
                )
                fail_count += 1
            except Exception as e:
                logger.error(
                    "Error tidak terduga saat memproses %s: %s",
                    kecamatan_id,
                    type(e).__name__,
                    exc_info=True,
                )
                fail_count += 1

        logger.info(
            "Pengumpulan data selesai — Berhasil: %d, Gagal: %d",
            success_count,
            fail_count,
        )

    except Exception as e:
        logger.error(
            "Error fatal di fungsi terjadwal: %s", type(e).__name__, exc_info=True
        )
        raise