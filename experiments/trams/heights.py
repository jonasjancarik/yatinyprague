import numpy as np
from PIL import Image
from paths import DATA
DIR = DATA / "heights"
def load(fid):
    """World height (m) of what each pixel of frame fid shows; nan where there's nothing."""
    v = np.asarray(Image.open(DIR / f"{fid}.png")).astype(np.float64) / 65535
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    z = lin * 400 + 150
    z[v == 0] = np.nan
    return z
