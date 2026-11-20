# -*- coding: utf-8 -*-
# Corruption functions adapted from https://github.com/hendrycks/robustness (Apache License 2.0).
# The parameters of Gaussian blur and defocus blur are modified for 32x32 images.
# The parameters are listed in Supplementary Section S2 (pixel values scaled to [0, 1]).

import warnings

import cv2
import numpy as np
import skimage as sk
from PIL import Image as PILImage
from skimage.filters import gaussian

warnings.simplefilter("ignore", UserWarning)


# /////////////// Corruption Helpers ///////////////

def disk(radius, alias_blur=0.1, dtype=np.float32):
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    aliased_disk = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=dtype)
    aliased_disk /= np.sum(aliased_disk)

    # supersample disk to antialias
    return cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)


# /////////////// End Corruption Helpers ///////////////


# /////////////// Corruptions ///////////////

def gaussian_noise(x, severity=1):
    # ImageNet-C values
    c = [.08, .12, 0.18, 0.26, 0.38][severity - 1]

    x = np.array(x) / 255.
    return np.clip(x + np.random.normal(size=x.shape, scale=c), 0, 1) * 255


def shot_noise(x, severity=1):
    # ImageNet-C values
    c = [60, 25, 12, 5, 3][severity - 1]

    x = np.array(x) / 255.
    return np.clip(np.random.poisson(x * c) / float(c), 0, 1) * 255


def impulse_noise(x, severity=1):
    # ImageNet-C values
    c = [.03, .06, .09, 0.17, 0.27][severity - 1]

    x = sk.util.random_noise(np.array(x) / 255., mode='s&p', amount=c)
    return np.clip(x, 0, 1) * 255


def gaussian_blur(x, severity=1):
    # Modified for 32x32 images
    c = [0.4, 0.8, 1.2, 1.6, 2.0][severity - 1]

    x = gaussian(np.array(x) / 255., sigma=c, multichannel=True)
    return np.clip(x, 0, 1) * 255


def defocus_blur(x, severity=1):
    # Modified for 32x32 images: (radius, alias blur)
    c = [(1, 0.08), (1.5, 0.1), (2, 0.2), (2.5, 0.3), (3, 0.4)][severity - 1]

    x = np.array(x) / 255.
    kernel = disk(radius=c[0], alias_blur=c[1])

    channels = []
    for d in range(3):
        channels.append(cv2.filter2D(x[:, :, d], -1, kernel))
    channels = np.array(channels).transpose((1, 2, 0))  # 3x32x32 -> 32x32x3

    return np.clip(channels, 0, 1) * 255


def contrast(x, severity=1):
    # ImageNet-C values
    c = [0.4, .3, .2, .1, .05][severity - 1]

    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def brightness(x, severity=1):
    # ImageNet-C values
    c = [.1, .2, .3, .4, .5][severity - 1]

    x = np.array(x) / 255.
    x = sk.color.rgb2hsv(x)
    x[:, :, 2] = np.clip(x[:, :, 2] + c, 0, 1)
    x = sk.color.hsv2rgb(x)

    return np.clip(x, 0, 1) * 255


def saturate(x, severity=1):
    # ImageNet-C values: (scale, shift) of the HSV saturation
    c = [(0.3, 0), (0.1, 0), (2, 0), (5, 0.1), (20, 0.2)][severity - 1]

    x = np.array(x) / 255.
    x = sk.color.rgb2hsv(x)
    x[:, :, 1] = np.clip(x[:, :, 1] * c[0] + c[1], 0, 1)
    x = sk.color.hsv2rgb(x)

    return np.clip(x, 0, 1) * 255


def pixelate(x, severity=1):
    # ImageNet-C values: resize the 32x32 image by the factor c and back
    c = [0.6, 0.5, 0.4, 0.3, 0.25][severity - 1]

    if not isinstance(x, PILImage.Image):
        x = PILImage.fromarray(np.uint8(x))

    x = x.resize((int(32 * c), int(32 * c)), PILImage.BOX)
    x = x.resize((32, 32), PILImage.BOX)

    return np.array(x)


# /////////////// End Corruptions ///////////////
