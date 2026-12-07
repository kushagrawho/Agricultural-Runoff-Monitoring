from pathlib import Path
import io
import base64
import kagglehub
import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.ndimage import distance_transform_edt


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

MODEL_PATH = r"/Users/arjavpatil/Documents/AgriRunoff/runoff_risk_assessment_notebook/outputs/runoff_random_forest.joblib"

PIXEL_SIZE_METERS = 10

NDWI_WATER_THRESHOLD = 0.0
NEAR_WATER_METERS = 90


# --------------------------------------------------
# CLASSES
# --------------------------------------------------

CLASS_NAMES = {
    0: "Water",
    1: "Cropland",
    2: "Flooded Vegetation",
    3: "Grassland",
    4: "Bare Soil",
    5: "Other",
}

WATER = 0
CROPLAND = 1
FLOODED_VEGETATION = 2
GRASSLAND = 3
BARE_SOIL = 4
OTHER = 5


LAND_COVER_COLORS = [
    "#1f78b4",
    "#33a02c",
    "#00a884",
    "#b2df8a",
    "#c49a6c",
    "#bdbdbd",
]

LAND_COVER_CMAP = ListedColormap(LAND_COVER_COLORS)

LAND_COVER_NORM = BoundaryNorm(
    np.arange(-0.5, len(CLASS_NAMES) + 0.5, 1),
    len(CLASS_NAMES)
)

RISK_NAMES = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk"
}

RISK_COLORS = [
    "#2ca25f",
    "#fdae61",
    "#d7191c"
]

RISK_CMAP = ListedColormap(RISK_COLORS)

RISK_NORM = BoundaryNorm(
    [-0.5, 0.5, 1.5, 2.5],
    3
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

MODEL_HANDLE = "arjavpatil/agrifrunoff-rf-model/scikitLearn/default/1"

MODEL_DIR = kagglehub.model_download(MODEL_HANDLE)

MODEL_FILE = Path(MODEL_DIR) / "model.joblib"

MODEL = joblib.load(MODEL_FILE)

# --------------------------------------------------
# IMAGE LOADING
# --------------------------------------------------

def normalize_bands_array(bands):

    arr = np.asarray(bands)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got {arr.shape}")

    if arr.shape[-1] == 4:
        pass

    elif arr.shape[0] == 4:
        arr = np.moveaxis(arr, 0, -1)

    else:
        raise ValueError(
            f"Expected 4-band image, got {arr.shape}"
        )

    return arr.astype(np.float32)


def load_bands(npy_path):

    bands = np.load(npy_path)

    return normalize_bands_array(bands)

# --------------------------------------------------
# INDICES
# --------------------------------------------------

def compute_ndvi(red, nir):

    ndvi = (
        (nir - red)
        /
        (nir + red + 1e-6)
    )

    return np.nan_to_num(ndvi).astype(np.float32)


def compute_ndwi(green, nir):

    ndwi = (
        (green - nir)
        /
        (green + nir + 1e-6)
    )

    return np.nan_to_num(ndwi).astype(np.float32)


def build_feature_image(bands):

    blue = bands[..., 0]
    green = bands[..., 1]
    red = bands[..., 2]
    nir = bands[..., 3]

    ndvi = compute_ndvi(red, nir)
    ndwi = compute_ndwi(green, nir)

    X = np.column_stack([
        blue.reshape(-1),
        green.reshape(-1),
        red.reshape(-1),
        nir.reshape(-1),
        ndvi.reshape(-1),
        ndwi.reshape(-1),
    ]).astype(np.float32)

    return X, ndvi, ndwi


# --------------------------------------------------
# LAND COVER
# --------------------------------------------------

def predict_land_cover(bands):

    h, w = bands.shape[:2]

    X, ndvi, ndwi = build_feature_image(bands)

    preds = MODEL.predict(X)

    landcover = preds.reshape(h, w)

    return landcover, ndvi, ndwi


# --------------------------------------------------
# WATER
# --------------------------------------------------

def make_water_mask(
    predicted_land_cover,
    ndwi
):

    return (
        (predicted_land_cover == WATER)
        &
        (ndwi >= NDWI_WATER_THRESHOLD)
    )


def distance_to_water(water_mask):

    if water_mask.any():

        dist_pixels = distance_transform_edt(
            ~water_mask
        ).astype(np.float32)

    else:

        dist_pixels = np.full(
            water_mask.shape,
            np.inf,
            dtype=np.float32
        )

    return dist_pixels * PIXEL_SIZE_METERS

# --------------------------------------------------
# RUNOFF
# --------------------------------------------------

def make_runoff_risk_map(
    predicted_land_cover,
    ndvi,
    distance_map
):

    risk = np.zeros(
        predicted_land_cover.shape,
        dtype=np.uint8
    )

    near_water = (
        distance_map <= NEAR_WATER_METERS
    )

    cropland = (
        predicted_land_cover == CROPLAND
    )

    bare_soil = (
        predicted_land_cover == BARE_SOIL
    )

    flooded = (
        predicted_land_cover == FLOODED_VEGETATION
    )

    grassland = (
        predicted_land_cover == GRASSLAND
    )

    low_ndvi = ndvi < 0.30
    healthy_ndvi = ndvi >= 0.45

    risk[
        bare_soil & near_water
    ] = 1

    risk[
        grassland &
        low_ndvi &
        near_water
    ] = 1

    risk[
        cropland &
        low_ndvi &
        near_water
    ] = 2

    risk[
        flooded &
        near_water
    ] = 2

    risk[
        healthy_ndvi &
        (risk == 1)
    ] = 0

    return risk

# --------------------------------------------------
# RUNOFF
# --------------------------------------------------

def make_runoff_risk_map(
    predicted_land_cover,
    ndvi,
    distance_map
):

    risk = np.zeros(
        predicted_land_cover.shape,
        dtype=np.uint8
    )

    near_water = (
        distance_map <= NEAR_WATER_METERS
    )

    cropland = (
        predicted_land_cover == CROPLAND
    )

    bare_soil = (
        predicted_land_cover == BARE_SOIL
    )

    flooded = (
        predicted_land_cover == FLOODED_VEGETATION
    )

    grassland = (
        predicted_land_cover == GRASSLAND
    )

    low_ndvi = ndvi < 0.30
    healthy_ndvi = ndvi >= 0.45

    risk[
        bare_soil & near_water
    ] = 1

    risk[
        grassland &
        low_ndvi &
        near_water
    ] = 1

    risk[
        cropland &
        low_ndvi &
        near_water
    ] = 2

    risk[
        flooded &
        near_water
    ] = 2

    risk[
        healthy_ndvi &
        (risk == 1)
    ] = 0

    return risk

# --------------------------------------------------
# RGB PREVIEW
# --------------------------------------------------

def make_rgb_preview(bands):

    rgb = np.stack(
        [
            bands[..., 2],  # Red
            bands[..., 1],  # Green
            bands[..., 0],  # Blue
        ],
        axis=-1
    ).astype(np.float32)

    lo, hi = np.nanpercentile(rgb, [2, 98])

    rgb = (rgb - lo) / (hi - lo + 1e-6)

    return np.clip(rgb, 0, 1)


# --------------------------------------------------
# IMAGE -> BASE64
# --------------------------------------------------

def fig_to_base64(fig):

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close(fig)

    buffer.seek(0)

    return base64.b64encode(
        buffer.read()
    ).decode("utf-8")


# --------------------------------------------------
# GENERIC PLOT
# --------------------------------------------------

def create_plot_image(
    image,
    title,
    cmap=None,
    vmin=None,
    vmax=None,
    norm=None,
    colorbar=False
):

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    im = ax.imshow(
        image,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm
    )

    ax.set_title(title)
    ax.axis("off")

    if colorbar:
        plt.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

    return fig_to_base64(fig)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

def build_summary(risk_map):

    total_pixels = risk_map.size

    low_pct = float(
        100 * np.mean(risk_map == 0)
    )

    medium_pct = float(
        100 * np.mean(risk_map == 1)
    )

    high_pct = float(
        100 * np.mean(risk_map == 2)
    )

    return {
        "total_pixels": int(total_pixels),
        "low_risk_percent": round(low_pct, 2),
        "medium_risk_percent": round(medium_pct, 2),
        "high_risk_percent": round(high_pct, 2),
    }


# --------------------------------------------------
# MAIN PREDICTION
# --------------------------------------------------

def predict_runoff_risk(npy_path):

    bands = load_bands(npy_path)

    landcover, ndvi, ndwi = predict_land_cover(
        bands
    )

    water_mask = make_water_mask(
        landcover,
        ndwi
    )

    distance_map = distance_to_water(
        water_mask
    )

    runoff_map = make_runoff_risk_map(
        landcover,
        ndvi,
        distance_map
    )

    rgb_preview = make_rgb_preview(
        bands
    )

    rgb_img = create_plot_image(
        rgb_preview,
        "RGB Image"
    )

    ndvi_img = create_plot_image(
        ndvi,
        "NDVI Map",
        cmap="RdYlGn",
        vmin=-1,
        vmax=1,
        colorbar=True
    )

    ndwi_img = create_plot_image(
        ndwi,
        "NDWI Map",
        cmap="BrBG",
        vmin=-1,
        vmax=1,
        colorbar=True
    )

    landcover_img = create_plot_image(
        landcover,
        "Predicted Land Cover",
        cmap=LAND_COVER_CMAP,
        norm=LAND_COVER_NORM
    )

    watermask_img = create_plot_image(
        water_mask,
        "Water Mask"
    )

    vmax = np.nanpercentile(
        distance_map[np.isfinite(distance_map)],
        95
    ) if np.isfinite(distance_map).any() else 1

    distance_img = create_plot_image(
        distance_map,
        "Distance To Water",
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        colorbar=True
    )

    runoff_img = create_plot_image(
        runoff_map,
        "Runoff Risk",
        cmap=RISK_CMAP,
        norm=RISK_NORM
    )

    summary = build_summary(
        runoff_map
    )

    return {
        "images": {
            "rgb": rgb_img,
            "ndvi": ndvi_img,
            "ndwi": ndwi_img,
            "landcover": landcover_img,
            "watermask": watermask_img,
            "distance": distance_img,
            "runoff": runoff_img,
        },
        "summary": summary,
    }