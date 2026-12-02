import numpy as np
from skimage.exposure import rescale_intensity
from skimage.transform import rescale


def rescale_and_normalize(image, pixel_size, reference_pixel_size=110, lower_quantile=1.5, upper_quantile=98.5):
    """Normalize intensities to [0, 1] (between the given percentiles) and rescale to the reference pixel size."""
    lq, uq = np.percentile(image, [lower_quantile, upper_quantile])
    image = rescale_intensity(image, in_range=(lq,uq), out_range=(0,1))
    image = image.astype(np.float32)

    scale_factor = pixel_size/reference_pixel_size

    if scale_factor != 1.0:
        image = rescale(image, scale_factor, preserve_range=True)

    return image
