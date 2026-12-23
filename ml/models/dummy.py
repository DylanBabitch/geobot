import cv2
from ..data.helpers import render_views

def dummy_loop(panoramas: list[str]):
    for panorama in panorama:
        img = cv2.imread(panorama)
        if img is None:
            raise ValueError(f"Image {panorama} cannot be read")

        


def dummy_predictor():
