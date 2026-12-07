from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
import tempfile
import os
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from inference import predict_runoff_risk
from pydantic import BaseModel
from gee_fetch import fetch_satellite_npy
import json


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

SAMPLES_DIR = Path("samples")
PREVIEWS_DIR = Path("sample_previews")


# --------------------------------------------------
# FASTAPI APP
# --------------------------------------------------

app = FastAPI(
    title="Agricultural Runoff Risk Assessment API",
    version="1.0.0"
)


# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
def root():
    return FileResponse("index.html")


# --------------------------------------------------
# GET ALL SAMPLE FILES
# --------------------------------------------------

@app.get("/samples")
def get_samples():

    samples = []

    npy_files = sorted(
        SAMPLES_DIR.glob("*.npy")
    )

    for npy_file in npy_files:

        stem = npy_file.stem

        preview_path = (
            PREVIEWS_DIR /
            f"{stem}.jpg"
        )

        samples.append(
            {
                "name": npy_file.name,
                "preview": f"/sample-preview/{preview_path.name}",
                "download": f"/download/{npy_file.name}"
            }
        )

    return samples


# --------------------------------------------------
# SERVE PREVIEW IMAGE
# --------------------------------------------------

@app.get("/sample-preview/{filename}")
def serve_preview(filename: str):

    path = PREVIEWS_DIR / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Preview image not found"
        )

    return FileResponse(path)


# --------------------------------------------------
# DOWNLOAD NPY
# --------------------------------------------------

@app.get("/download/{filename}")
def download_file(filename: str):

    path = SAMPLES_DIR / filename

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="File not found"
        )

    return FileResponse(
        path,
        filename=filename,
        media_type="application/octet-stream"
    )

# --------------------------------------------------
# SEARCH LOCATION
# --------------------------------------------------

@app.get("/search-location")
def search_location(q: str):

    if len(q.strip()) < 3:
        return []

    try:

        url = (
            "https://nominatim.openstreetmap.org/search"
            f"?q={quote(q)}&format=json&limit=5&countrycodes=in"
        )

        request = Request(
            url,
            headers={
                "User-Agent": "AgriculturalRunoffMonitoring/1.0"
            }
        )

        with urlopen(request, timeout=10) as response:
            places = json.loads(response.read().decode("utf-8"))

        return [
            {
                "display_name": place["display_name"],
                "lat": place["lat"],
                "lon": place["lon"]
            }
            for place in places
        ]

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Location search failed: {str(e)}"
        )
# --------------------------------------------------
# PREDICT
# --------------------------------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    if not file.filename.endswith(".npy"):

        raise HTTPException(
            status_code=400,
            detail="Only .npy files are allowed"
        )

    temp_file = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".npy"
        ) as tmp:

            contents = await file.read()

            tmp.write(contents)

            temp_file = tmp.name

        result = predict_runoff_risk(
            temp_file
        )

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if (
            temp_file
            and
            os.path.exists(temp_file)
        ):
            os.remove(temp_file)


class LocationRequest(BaseModel):

    latitude: float
    longitude: float
    date: str
    time: str


@app.post("/predict-location")
def predict_location(
        req: LocationRequest
):

    try:


        np_array = fetch_satellite_npy(
            req.latitude,
            req.longitude,
            req.date
        )


        with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".npy"
        ) as tmp:

            np.save(
                tmp.name,
                np_array
            )

            result = predict_runoff_risk(
                tmp.name
            )

        os.remove(tmp.name)

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )