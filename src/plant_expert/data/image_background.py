"""Conservative background masking shared by training export and inference."""
import cv2
import numpy as np
from PIL import Image

BACKGROUND_METHOD = "border_color_v1"


def _rim(pixels):
    return np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))


def remove_leaf_background(image: Image.Image) -> tuple[Image.Image, bool]:
    """Replace clear, border-connected background without changing image geometry."""
    rgb = np.array(image.convert("RGB"))
    if min(rgb.shape[:2]) < 8:
        return image, False

    red, green, blue = cv2.split(rgb.astype(np.int16))
    leaf = (green > red + 4) & (green > blue + 4)
    if leaf.mean() < .12:
        return image, False

    dark = rgb.max(axis=2) < 24
    blue_purple = (blue - green >= 13) & (blue - red >= 6)
    candidate = (dark | blue_purple) & ~leaf
    if _rim(candidate).mean() < .24:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        rim = _rim(lab)
        center = np.median(rim, axis=0)
        if np.linalg.norm(center[1:] - 128) <= 11:
            chroma = np.linalg.norm(lab[:, :, 1:] - center[1:], axis=2)
            candidate |= (chroma <= 7) & (np.abs(lab[:, :, 0] - center[0]) <= 44) & ~leaf

    if _rim(candidate).mean() < .24:
        return image, False
    _, components = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    background_ids = np.unique(_rim(components))
    background = np.isin(components, background_ids[background_ids != 0])
    if not .05 <= background.mean() <= .78:
        return image, False

    rgb[background] = 114
    return Image.fromarray(rgb), True
