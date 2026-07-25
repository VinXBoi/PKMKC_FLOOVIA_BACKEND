# 🌊 Floovia Backend

> **Sistem backend cerdas untuk prediksi dan mitigasi banjir di Kota Medan.**  
> Dibangun sebagai bagian dari kompetisi **PKMKC (Program Kreativitas Mahasiswa — Karsa Cipta)**.

---

## 📖 Daftar Isi

- [Tentang Proyek](#-tentang-proyek)
- [Arsitektur Sistem](#-arsitektur-sistem)
- [Komponen Backend](#-komponen-backend)
- [Prasyarat](#-prasyarat)
- [Setup & Konfigurasi](#-setup--konfigurasi)
- [Menjalankan Lokal](#-menjalankan-lokal)
- [Deployment](#-deployment)
- [Dokumentasi API](#-dokumentasi-api)
- [Model Machine Learning](#-model-machine-learning)
- [Keamanan](#-keamanan)
- [Kontribusi](#-kontribusi)

---

## 🌊 Tentang Proyek

Floovia adalah aplikasi mobile berbasis **Flutter** yang membantu warga Kota Medan dalam memantau kondisi banjir secara real-time, merencanakan rute perjalanan yang aman, dan mendapatkan prediksi risiko banjir berbasis kecerdasan buatan.

Backend ini menyediakan seluruh layanan yang dibutuhkan oleh aplikasi Flutter, mulai dari data cuaca, routing jalan, hingga prediksi banjir menggunakan model LSTM dan Random Forest.

---

## 🏗 Arsitektur Sistem

```
┌──────────────────────────────────────────────────────────┐
│                   Flutter Mobile App                      │
└────────────────────────┬─────────────────────────────────┘
                         │ HTTPS
         ┌───────────────┴────────────────┐
         │                                │
         ▼                                ▼
┌────────────────────┐      ┌─────────────────────────────┐
│  FastAPI Backend   │      │  Firebase Cloud Functions   │
│  (Google Cloud Run)│      │  (Scheduler — tiap jam)     │
│                    │      │                             │
│  • /weather        │      │  collect_weather_data       │
│  • /routes         │      │  → Floovia API              │
│  • /predict/lstm   │      │  → Firestore weather_daily  │
│  • /predict/flood  │      └─────────────────────────────┘
│  • /map/static     │
│  • /nearest_seg    │
│  • /place_suggest  │
└────────┬───────────┘
         │
    ┌────┴────────────────────┐
    │   External Services      │
    │  • OpenWeatherMap API    │
    │  • Google Maps APIs      │
    │    - Directions          │
    │    - Places Autocomplete │
    │    - Place Details       │
    │    - Static Maps         │
    └─────────────────────────┘
```

---

## 📦 Komponen Backend

### 1. `backend/` — FastAPI Server (Google Cloud Run)

Server REST API utama yang ditulis dengan **FastAPI** dan di-deploy di **Google Cloud Run**.

| File | Deskripsi |
|------|-----------|
| `app.py` | Aplikasi utama FastAPI — semua endpoint & logika bisnis |
| `ml_predict.py` | Helper untuk loading & inference ML model |
| `lstm_model.h5` | Model LSTM untuk prediksi waktu surut banjir |
| `scaler.pkl` | Scaler (normalisasi) untuk fitur LSTM |
| `rf_flood_classifier.pkl` | Model Random Forest untuk klasifikasi risiko banjir |
| `medan_drive_graph.graphml` | Graph jaringan jalan Kota Medan (OSMnx) |

### 2. `kecamatan/` — Firebase Cloud Functions

Fungsi terjadwal yang berjalan **setiap jam** untuk mengambil data cuaca dari Floovia API dan menyimpannya ke **Firestore** collection `weather_daily`.

```
kecamatan/
├── firebase.json
├── .firebaserc
└── functions/
    ├── main.py          # Cloud Function utama
    └── requirements.txt
```

---

## ✅ Prasyarat

- Python `3.12+`
- [Google Cloud SDK (`gcloud`)](https://cloud.google.com/sdk/docs/install)
- [Firebase CLI (`firebase`)](https://firebase.google.com/docs/cli)
- Akun Google Cloud dengan billing aktif
- API Keys:
  - [Google Maps Platform](https://console.cloud.google.com/google/maps-apis) (Directions, Places, Static Maps)
  - [OpenWeatherMap](https://openweathermap.org/api)

---

## ⚙️ Setup & Konfigurasi

### 1. Clone repository

```bash
git clone <repository-url>
cd PKMKC_FLOOVIA_BACKEND
```

### 2. Buat virtual environment

```bash
cd backend
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi environment variables

Buat file `.env` di dalam folder `backend/`:

```env
# API Keys
GOOGLE_API_KEY=your_google_maps_api_key_here
OPENWEATHER_API_KEY=your_openweathermap_api_key_here

# Konfigurasi Aplikasi
ENABLE_DOCS=false           # Set "true" hanya di development/staging
PREDICTION_MIN_SEQ=24       # Minimum sequence length untuk prediksi LSTM
PORT=8080                   # Port server (default: 8080)
```

> **⚠️ Penting:** Jangan pernah commit file `.env` ke repository. File ini sudah termasuk dalam `.gitignore`.

---

## 🚀 Menjalankan Lokal

```bash
cd backend
python app.py
```

Atau dengan uvicorn langsung:

```bash
uvicorn app:app --host 0.0.0.0 --port 8080 --reload
```

Server akan berjalan di `http://localhost:8080`.

> **Catatan:** Swagger UI (`/docs`) hanya aktif jika `ENABLE_DOCS=true` di `.env`. Untuk development, set ke `true`.

---

## 🌐 Deployment

### FastAPI → Google Cloud Run

```bash
cd backend

# Build dan deploy ke Cloud Run
gcloud run deploy floovia-backend \
  --source . \
  --region asia-southeast2 \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars "GOOGLE_API_KEY=your_key,OPENWEATHER_API_KEY=your_key,ENABLE_DOCS=false"
```

### Firebase Cloud Functions → Firebase

```bash
cd kecamatan

# Login Firebase
firebase login

# Deploy functions
firebase deploy --only functions
```

---

## 📡 Dokumentasi API

### Base URL (Production)
```
https://floovia-api-334714569491.asia-southeast2.run.app
```

---

### `GET /` — Health Check

```http
GET /
```

**Response:**
```json
{
  "status": "ok",
  "service": "Floovia Backend",
  "version": "1.0.0",
  "ml_models": {
    "lstm": true,
    "scaler": true,
    "random_forest": true
  }
}
```

---

### `GET /weather` — Data Cuaca

Mengambil data cuaca dari OpenWeatherMap berdasarkan koordinat. Data dicache 1 menit.

```http
GET /weather?lat=3.5952&lng=98.6722
```

| Parameter | Tipe | Wajib | Deskripsi |
|-----------|------|-------|-----------|
| `lat` | float | ✅ | Latitude (-90 s/d 90) |
| `lng` | float | ✅ | Longitude (-180 s/d 180) |

**Response:**
```json
{
  "code": "Ok",
  "weather": {
    "pressure_hpa": 1012.0,
    "temperature_c": 29.5,
    "humidity_percent": 82,
    "weather_condition": "Rain",
    "rainfall_mm": 1.2
  }
}
```

**Rate limit:** 60 request/menit per IP

---

### `GET /routes` — Rute Perjalanan

Mengambil rute mengemudi via Google Directions API.

```http
GET /routes?origin_lat=3.5952&origin_lng=98.6722&dest_lat=3.6201&dest_lng=98.6845
```

| Parameter | Tipe | Wajib | Deskripsi |
|-----------|------|-------|-----------|
| `origin_lat` | float | ✅ | Latitude titik asal |
| `origin_lng` | float | ✅ | Longitude titik asal |
| `dest_lat` | float | ✅ | Latitude tujuan |
| `dest_lng` | float | ✅ | Longitude tujuan |

**Rate limit:** 30 request/menit per IP

---

### `GET /place_suggestions` — Autocomplete Tempat

```http
GET /place_suggestions?input=Medan+Maimun&country=ID
```

| Parameter | Tipe | Wajib | Default | Deskripsi |
|-----------|------|-------|---------|-----------|
| `input` | string | ✅ | - | Kata kunci pencarian (1–100 karakter) |
| `country` | string | ❌ | `ID` | Kode negara ISO 3166-1 alpha-2 (2 huruf) |

**Response:** Mengembalikan maksimal 3 saran teratas.

**Rate limit:** 30 request/menit per IP

---

### `GET /convert_id` — Konversi Place ID

```http
GET /convert_id?place_id=ChIJN1t_tDeuEmsRUsoyG83frY4
```

| Parameter | Tipe | Wajib | Deskripsi |
|-----------|------|-------|-----------|
| `place_id` | string | ✅ | Google Place ID (maks. 300 karakter) |

**Response:**
```json
{ "lat": 3.5952, "lng": 98.6722 }
```

**Rate limit:** 30 request/menit per IP

---

### `POST /nearest_segment` — Segmen Jalan Terdekat

Mencari segmen jalan terdekat dari sekumpulan titik koordinat.

```http
POST /nearest_segment
Content-Type: application/json

[
  { "lat": 3.5952, "lng": 98.6722 },
  { "lat": 3.6012, "lng": 98.6631 }
]
```

**Batasan:** Maksimal **50 titik** per request.

**Rate limit:** 10 request/menit per IP

---

### `POST /predict/lstm` — Prediksi Waktu Surut Banjir

```http
POST /predict/lstm
Content-Type: application/json

{
  "data": [
    { "suhu_celsius": 28.5, "featureX": 0.3, "featureY": 0.7 },
    { "suhu_celsius": 29.0, "featureX": 0.4, "featureY": 0.6 },
    { "suhu_celsius": 30.1, "featureX": 0.5, "featureY": 0.5 },
    { "suhu_celsius": 29.8, "featureX": 0.3, "featureY": 0.8 },
    { "suhu_celsius": 28.2, "featureX": 0.2, "featureY": 0.9 }
  ]
}
```

Minimal **5 data points** diperlukan.

**Response:**
```json
{
  "success": true,
  "prediksi_waktu_surut_jam": 3.1415
}
```

**Rate limit:** 20 request/menit per IP

---

### `POST /predict/flood_risk` — Prediksi Risiko Banjir

```http
POST /predict/flood_risk
Content-Type: application/json

{
  "ketinggian_air_cm": 85.0,
  "curah_hujan_mm": 45.2
}
```

**Response:**
```json
{
  "success": true,
  "flood_prediction": 1,
  "is_flood": true,
  "probability_no_flood": 0.12,
  "probability_flood": 0.88
}
```

**Rate limit:** 20 request/menit per IP

---

### `GET /map/static_image` — Peta Statis

Proxy ke Google Static Maps API (API key tidak terekspos ke client).

```http
GET /map/static_image?lat=3.5952&lng=98.6722&zoom=15&width=600&height=400
```

| Parameter | Tipe | Default | Deskripsi |
|-----------|------|---------|-----------|
| `lat` | float | wajib | Latitude pusat peta |
| `lng` | float | wajib | Longitude pusat peta |
| `zoom` | int | `15` | Level zoom (1–20) |
| `width` | int | `600` | Lebar gambar px (100–1024) |
| `height` | int | `400` | Tinggi gambar px (100–1024) |
| `polylines` | string[] | - | Daftar encoded polyline (maks. 10) |

**Response:** `image/png`

**Rate limit:** 30 request/menit per IP

---

### `GET /model/healthz` — Cek Status Model ML

```http
GET /model/healthz
```

**Response:**
```json
{
  "ok": true,
  "models": {
    "lstm_loaded": true,
    "scaler_loaded": true,
    "rf_loaded": true
  }
}
```

---

## 🤖 Model Machine Learning

### LSTM — Prediksi Waktu Surut

- **File:** `backend/lstm_model.h5`
- **Tujuan:** Memprediksi berapa jam yang dibutuhkan air banjir untuk surut
- **Input:** Window 5 titik data dengan fitur `suhu_celsius`, `featureX`, `featureY`
- **Output:** Estimasi waktu surut dalam jam (float)

### Random Forest — Klasifikasi Risiko Banjir

- **File:** `backend/rf_flood_classifier.pkl`
- **Tujuan:** Mengklasifikasikan apakah suatu area berisiko banjir
- **Input:** `ketinggian_air_cm`, `curah_hujan_mm`
- **Output:** Label biner (0 = aman, 1 = banjir) beserta probabilitas

---

## 🔒 Keamanan

Beberapa lapisan keamanan yang telah diterapkan pada sistem ini:

| Lapisan | Implementasi |
|---------|-------------|
| **Rate Limiting** | `slowapi` — batas per-endpoint, per-IP |
| **Input Validation** | Pydantic schema + `Query` bounds (lat/lng, panjang string, jumlah item) |
| **Error Sanitization** | Exception detail di-log server-side, client hanya menerima pesan generik |
| **Security Headers** | `X-Content-Type-Options`, `X-Frame-Options`, `X-XSS-Protection`, `Referrer-Policy`, `Cache-Control: no-store` |
| **API Key Proxy** | Google API Key tidak pernah dikirim ke client — semua request melalui server |
| **Swagger Disabled** | Endpoint `/docs` & `/redoc` dinonaktifkan di production (`ENABLE_DOCS=false`) |
| **Structured Logging** | `logging` module standar Python — tidak ada debug print yang bocor ke log produksi |
| **Retry + Timeout** | Cloud Function: timeout 15s, max 3x retry dengan exponential backoff |
| **Data Validation** | Validasi rentang suhu & curah hujan sebelum disimpan ke Firestore |

### Variabel Lingkungan Sensitif

Variabel berikut **wajib** disimpan sebagai secret (jangan hardcode di kode):

| Variabel | Keterangan |
|----------|------------|
| `GOOGLE_API_KEY` | Google Maps Platform API Key |
| `OPENWEATHER_API_KEY` | OpenWeatherMap API Key |

Gunakan **Google Cloud Secret Manager** untuk menyimpan secrets di production.

---

## 🤝 Kontribusi

1. Fork repository ini
2. Buat branch baru: `git checkout -b feature/nama-fitur`
3. Commit perubahan: `git commit -m 'feat: tambah fitur X'`
4. Push ke branch: `git push origin feature/nama-fitur`
5. Buat Pull Request

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan **PKMKC (Program Kreativitas Mahasiswa — Karsa Cipta)**. Hak cipta sepenuhnya milik tim pengembang.

---

<p align="center">
  Dibuat oleh Tim Floovia — PKMKC 2026
</p>
