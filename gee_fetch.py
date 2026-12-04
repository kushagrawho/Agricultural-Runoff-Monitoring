import os
import json
import ee
import geemap
import numpy as np


def initialize_gee():

    service_account_info = json.loads(
        os.environ["GEE_SERVICE_ACCOUNT"]
    )

    credentials = ee.ServiceAccountCredentials(
        service_account_info["client_email"],
        key_data=json.dumps(service_account_info)
    )

    ee.Initialize(credentials)


initialize_gee()


def fetch_satellite_npy(
        lat,
        lon,
        date,
):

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
            date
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

    if image is None:
        raise Exception(
            "No satellite image found"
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