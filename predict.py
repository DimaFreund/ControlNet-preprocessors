import io
import numpy as np
from PIL import Image
from controlnet_aux import LineartDetector, LineartAnimeDetector, HEDdetector, PidiNetDetector, CannyDetector

def preprocess(image, mode="lineart"):
    if mode == "lineart":
        detector = LineartDetector()
    elif mode == "lineart_realistic":
        detector = LineartAnimeDetector()
    elif mode == "hed":
        detector = HEDdetector()
    elif mode == "pidi":
        detector = PidiNetDetector()
    elif mode == "canny":
        detector = CannyDetector()
    else:
        detector = LineartDetector()

    np_img = np.array(image)
    result = detector(np_img)
    return Image.fromarray(result)

def predict(image: Image, mode: str = "lineart") -> Image:
    result = preprocess(image, mode)
    return result
