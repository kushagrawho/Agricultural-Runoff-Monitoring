
import os
import json
import ee
import geemap
import numpy as np
from datetime import datetime, timedelta

def initialize_gee():

    service_account_info = json.loads(
        os.environ["GEE_SERVICE_ACCOUNT"]
    )

    credentials = ee.ServiceAccountCredentials(
        service_account_info["client_email"],
        key_data=json.dumps(service_account_info)
    )

    ee.Initialize(credentials)


def fetch_satellite_npy(
        lat,
        lon,
        date,
):

    # Initialize Google Earth Engine only when
    # satellite data is actually requested.
    initialize_gee()

    point = ee.Geometry.Point(
        [lon, lat]
    )

    region = point.buffer(5000)

    image = (
        ee.ImageCollection(
            "COPERNICUS/S2_SR_HARMONIZED"
        )
        .filterBounds(region)
        .filterDate(
            date,
            (datetime.strptime(date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        )
        .filter(
            ee.Filter.lt(
                "CLOUDY_PIXEL_PERCENTAGE",
                20
            )
        )
        .sort(
            "CLOUDY_PIXEL_PERCENTAGE"
        )
        .first()
    )

    if image.getInfo() is None:
        raise Exception(
            "No satellite image found for the selected date and location"
        )

    image = image.clip(region)

    bands = [
        "B4",
        "B3",
        "B2",
        "B8"
    ]

    image = image.select(bands)

    npy = geemap.ee_to_numpy(
        image,
        region=region,
        scale=10
    )

    return npy
