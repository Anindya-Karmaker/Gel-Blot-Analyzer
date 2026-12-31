"""Gel Blot Analyzer: display colors and merging of images (v9.9.7).

Pure numpy / OpenCV, no Qt, so it can be tested on its own. Used by
  * Image and Contrast > Channel Mixer > Color (any image: Main Image, Overlay 1, Overlay 2),
  * the Multi-Image Overlay window (any number of images, aligned and merged).

Display only: colors, contrast and blending never change the recorded pixel values that
the analysis reads.
"""
import numpy as np

# Display colors: stains (colored bands on a light background) and fluorophores (colored
# light on black), by the color they are usually shown in. (key, menu label, band RGB 0..1).
# "Original" keeps the image as it is. Keys are stored in projects: never rename them.
CHANNELS = [
    ("original", "Original (no color)", None),
    # stains and colorimetric detection: dark bands on a light background
    ("coomassie", "Coomassie Blue", (0.05, 0.13, 0.52)),
    ("silver", "Silver stain (brown-black)", (0.20, 0.13, 0.06)),
    ("ponceau", "Ponceau S (red)", (0.80, 0.10, 0.24)),
    ("amido", "Amido Black (blue-black)", (0.10, 0.10, 0.24)),
    ("dab", "DAB, colorimetric (brown)", (0.42, 0.24, 0.08)),
    ("bcip", "BCIP/NBT, colorimetric (purple)", (0.32, 0.12, 0.42)),
    ("dark", "Black on white", (0.0, 0.0, 0.0)),
    # fluorescence: light bands on black
    ("red", "Red: Cy5, Alexa Fluor 647, IRDye 680", (1.0, 0.0, 0.0)),
    ("green", "Green: Cy2, Alexa Fluor 488, FITC, GFP, SYBR, IRDye 800", (0.0, 1.0, 0.0)),
    ("blue", "Blue: DAPI, Hoechst, Alexa Fluor 350", (0.0, 0.35, 1.0)),
    ("orange", "Orange: Cy3, Alexa Fluor 555, TRITC, ethidium bromide, SYPRO Ruby", (1.0, 0.55, 0.0)),
    ("magenta", "Magenta: far red (color-blind safe)", (1.0, 0.0, 1.0)),
    ("cyan", "Cyan: Cy2 / Alexa Fluor 488 (alternative)", (0.0, 1.0, 1.0)),
    ("yellow", "Yellow: Cy3 / Alexa Fluor 546 (alternative)", (1.0, 1.0, 0.0)),
    ("gray", "White on black", (1.0, 1.0, 1.0)),
]
CHANNEL_RGB = {k: rgb for k, _l, rgb in CHANNELS}
CHANNEL_LABEL = {k: l for k, l, _rgb in CHANNELS}
STAIN_KEYS = ("coomassie", "silver", "ponceau", "amido", "dab", "bcip", "dark")
FLUOR_KEYS = ("red", "green", "blue", "orange", "magenta", "cyan", "yellow", "gray")
# How a stain looks, as real dye does: the background tint of the stained gel or membrane,
# and how strongly the dye absorbs red, green and blue (Beer-Lambert: the color deepens
# with the amount of dye, faint bands are a light tint, strong bands a deep saturated
# color). (background RGB, absorption per channel, density of the strongest band)
STAIN_LOOK = {
    "coomassie": ((0.93, 0.93, 0.99), (0.85, 0.82, 0.06), 1.00),   # blue-violet on pale blue
    "silver": ((0.99, 0.96, 0.87), (0.55, 0.85, 1.35), 1.10),      # amber-brown on cream
    "ponceau": ((1.00, 0.97, 0.97), (0.08, 1.00, 0.75), 1.00),     # red on pale pink
    "amido": ((0.97, 0.97, 0.98), (1.00, 0.95, 0.70), 1.30),       # blue-black
    "dab": ((0.98, 0.97, 0.94), (0.45, 0.75, 1.10), 1.00),         # brown
    "bcip": ((0.97, 0.96, 0.97), (0.60, 1.00, 0.50), 1.10),        # purple
}
# background a stain is shown on (white unless given)
STAIN_BACKGROUND = {k: v[0] for k, v in STAIN_LOOK.items()}


def stain_colorize(sig01, key):
    """A band signal 0..1 shown as stained by `key`: the stain's background, darkening like
    dye (Beer-Lambert) to its deep color in the strongest bands. 'dark' (black on white) and
    unknown keys are a straight grey / tint. Returns float RGB 0..1."""
    s = np.clip(np.asarray(sig01, dtype=np.float32), 0.0, 1.0)[:, :, None]
    look = STAIN_LOOK.get(key)
    if look is None:
        c = np.asarray(CHANNEL_RGB.get(key) or (0.0, 0.0, 0.0), np.float32).reshape(1, 1, 3)
        return 1.0 - s * (1.0 - c)
    bg, eps, dens = look
    bg = np.asarray(bg, np.float32).reshape(1, 1, 3)
    eps = np.asarray(eps, np.float32).reshape(1, 1, 3)
    return (bg * np.power(10.0, -float(dens) * s * eps)).astype(np.float32)
# menu sections: (title, keys) -- for grouped combo boxes
CHANNEL_GROUPS = [(None, ("original",)),
                  ("Stains (dark bands on light)", STAIN_KEYS),
                  ("Fluorescence (light bands on black)", FLUOR_KEYS)]
# order used when images are added to the Multi-Image Overlay
DEFAULT_ORDER = ["green", "magenta", "blue", "orange", "cyan", "yellow", "red", "gray"]


def channel_kind(key):
    """'stain', 'fluor' or None (no color)."""
    if key in STAIN_KEYS:
        return "stain"
    if key in FLUOR_KEYS:
        return "fluor"
    return None


def fill_color_combo(combo, item_data_role=None):
    """Fill a Qt combo box with the colors, in sections (section titles are disabled items).
    Kept Qt-free at import: the combo's own API is used."""
    for title, keys in CHANNEL_GROUPS:
        if title:
            combo.addItem("\u2014 " + title + " \u2014", None)
            it = combo.model().item(combo.count() - 1)
            if it is not None:
                it.setEnabled(False)
        for k in keys:
            combo.addItem(("    " if title else "") + CHANNEL_LABEL[k], k)
            tip = COLOR_TIPS.get(channel_kind(k))
            if tip:
                combo.setItemData(combo.count() - 1, tip, 3)     # 3 = Qt.ToolTipRole


# what a color does to the picture (item tooltips of the color menus)
COLOR_TIPS = {
    "stain": "Stain color: bands are shown dark on a light background, as stained.",
    "fluor": ("Fluorescence color: bands are shown light on black. A gel with dark bands "
              "is shown inverted (bright bands on black); its original pixels are not changed."),
}
FLUOR_NOTE = ("Fluorescence colors show bands light on black: a gel with dark bands is shown "
              "inverted. The original pixels are not changed.")


_STAIN_LUTS = {}


def _stain_lut(key):
    """uint8 (1024, 3) table of stain_colorize over the signal 0..1."""
    lut = _STAIN_LUTS.get(key)
    if lut is None:
        ramp = np.linspace(0.0, 1.0, 1024, dtype=np.float32).reshape(1, 1024)
        lut = (np.clip(stain_colorize(ramp, key)[0], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        _STAIN_LUTS[key] = lut
    return lut


def pseudo_color_array(arr, key, light_bands=None, gain=1.0):
    """An image (as displayed, after its Levels etc.) shown in display color `key`, exactly
    as the Multi-Image Overlay window shows it (v9.9.7: one rule for both, see signal()):
    the band signal starts at the picture's background and is stretched to its strongest
    bands, with the slow background (uneven lighting) taken out; stains put the bands in
    their color on the stain's background, fluorescence colors as colored light on black.
    light_bands None = decide from the picture. gain > 1 brightens the bands. Transparent
    pixels are left out of every measurement and stay transparent. 8- or 16-bit grey / RGB
    / RGBA input (read without widening the whole picture to float). Returns uint8 RGBA,
    or None for 'original'."""
    col = CHANNEL_RGB.get(key)
    if col is None:
        return None
    a = np.asarray(arr)
    if a.dtype not in (np.uint8, np.uint16):
        f, alpha = to_float_rgb(a)
        a = (f * 65535.0 + 0.5).astype(np.uint16)
        if alpha is not None:
            a = np.dstack([a, (alpha * 65535.0 + 0.5).astype(np.uint16)])
    mx = 65535.0 if a.dtype == np.uint16 else 255.0
    if a.ndim == 2:
        chans = [a]
        alpha = None
    else:
        chans = [a[..., k] for k in range(min(3, a.shape[2]))]
        alpha = a[..., 3] if a.shape[2] == 4 else None
    if alpha is not None:
        alpha_f = alpha.astype(np.float32) * np.float32(1.0 / mx)
        if not np.any(alpha_f < 0.999):
            alpha_f = None
    else:
        alpha_f = None
    if light_bands is None:
        h, w = chans[0].shape
        st = max(1, int(np.ceil(max(h, w) / 400.0)))
        g = sum(c[::st, ::st].astype(np.float32) for c in chans) / (len(chans) * mx)
        light_bands = bands_are_light(g, alpha_f[::st, ::st] if alpha_f is not None else None)
    # the brightest channel for light bands, the darkest for dark ones (see signal)
    red = chans[0]
    for c in chans[1:]:
        red = np.maximum(red, c) if light_bands else np.minimum(red, c)
    sig = red.astype(np.float32)
    sig *= np.float32(1.0 / mx)
    if not light_bands:
        np.subtract(np.float32(1.0), sig, out=sig)
    s = _stretch_signal(sig, alpha_f, gain=max(0.05, float(gain or 1.0)))
    h, w = s.shape
    out = np.empty((h, w, 4), np.uint8)
    if channel_kind(key) == "stain":
        # the stain's look through a 1024-step table (the dye curve is smooth): the same
        # colors as stain_colorize to within one 8-bit step, without a power per pixel
        lut = _stain_lut(key)
        idx = (s * np.float32(1023.0) + np.float32(0.5)).astype(np.int16)
        out[..., :3] = lut[idx]
    else:
        for k in range(3):
            ck = float(col[k])
            if ck <= 0.0:
                out[..., k] = 0
            else:
                out[..., k] = (s * np.float32(255.0 * ck) + np.float32(0.5)).astype(np.uint8)
    if alpha_f is None:
        out[..., 3] = 255
    else:
        out[..., 3] = (alpha_f * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
    return out


# How a layer is mixed with the layers under it.
BLENDS = [
    ("normal", "Normal (cover)"),
    ("screen", "Screen: add light (fluorescence)"),
    ("multiply", "Multiply: darken (stains, blots)"),
]
BLEND_LABEL = dict(BLENDS)

# Multi-Image Overlay merge modes
MERGE_MODES = [
    ("fluorescence", "Fluorescence: colors add on black"),
    ("stained", "Stained gels / blots: colors darken on white"),
    ("normal", "Normal: each image over the one below"),
]


def to_float_rgb(a):
    """Any grey / RGB / RGBA array (8- or 16-bit, or float) -> (rgb float32 0..1, alpha 0..1 or None)."""
    a = np.asarray(a)
    if a.dtype == np.uint16:
        f = a.astype(np.float32) / 65535.0
    elif a.dtype == np.uint8:
        f = a.astype(np.float32) / 255.0
    else:
        f = a.astype(np.float32)
        mx = float(np.nanmax(f)) if f.size else 1.0
        if mx > 1.0:
            f = f / (65535.0 if mx > 255.0 else 255.0)
    alpha = None
    if f.ndim == 2:
        rgb = np.repeat(f[:, :, None], 3, axis=2)
    else:
        if f.shape[2] == 4:
            alpha = f[:, :, 3]
        rgb = f[:, :, :3] if f.shape[2] >= 3 else np.repeat(f[:, :, :1], 3, axis=2)
    return np.clip(rgb, 0.0, 1.0), alpha


def bands_are_light(gray01, alpha=None):
    """True when the bands are LIGHT on a darker background (fluorescence / stain-free look).
    Same rule as the app's polarity on load (gba_ai_gel.band_polarity): the picture is first
    stretched between its 0.5 / 99.5 percentiles -- a raw 16-bit file can sit anywhere in its
    range -- then the background (median) level and which tail stands out decide."""
    g = np.asarray(gray01, dtype=np.float32)
    if alpha is not None:
        a = np.asarray(alpha) > 0.5
        v = g[a]
        # v9.9.7.1: keep the picture 2-D when its visible part is (nearly) a full rectangle, so
        # the polarity rule can see a bright membrane on a dark surround (as on open)
        ys, xs = np.nonzero(a) if v.size else (np.array([]), np.array([]))
        if ys.size and a.ndim == 2:
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            if ys.size >= 0.97 * (y1 - y0) * (x1 - x0) and (y1 - y0) >= 20 and (x1 - x0) >= 20:
                v = g[y0:y1, x0:x1]
        g = v if v.size else g.ravel()
    try:
        from gba_ai_gel import band_polarity
        pol = band_polarity(g).get("polarity")
        if pol in ("light_bands", "dark_bands"):
            return pol == "light_bands"
    except Exception:
        pass
    lo, hi = np.percentile(g, [0.5, 99.5])
    return float(np.median((g - lo) / max(1e-9, hi - lo))) < 0.5


def flatten_background(s, frac=0.06):
    """Signal minus its slow background (uneven lighting, a shadow, a glowing gel body): a
    grey opening with a disc about 12 % of the picture across, on a <= 400 px copy, smoothed
    and subtracted -- like a rolling ball. Bands, being narrower than the disc, stay."""
    import cv2
    s = np.asarray(s, dtype=np.float32)
    h, w = s.shape[:2]
    k = min(1.0, 400.0 / max(h, w))
    sm = cv2.resize(s, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else s
    r = max(3, int(round(frac * max(sm.shape))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    op = cv2.morphologyEx(sm, cv2.MORPH_OPEN, ker, borderType=cv2.BORDER_REPLICATE)
    bg = cv2.GaussianBlur(op, (0, 0), r / 2.0)
    # v9.9.7.1: beside a large sharp step (a bright membrane on a black tray) smoothing
    # pulls the background far below the opening, which left a glowing rim around it.
    # Only there (the gap is a large part of the picture's range) the background is
    # raised to the opening; elsewhere the smooth background is used as before
    lo_, hi_ = np.percentile(sm[::4, ::4], [0.5, 99.5])
    rng = float(hi_ - lo_)
    if rng > 1e-9:
        w_ = np.clip(((op - bg) / rng - 0.02) / 0.04, 0.0, 1.0)
        w_ = cv2.GaussianBlur(w_.astype(np.float32), (0, 0), max(1.0, r / 6.0))
        bg = bg + w_ * np.maximum(op - bg, 0.0)
    if k < 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(s - bg, 0.0, None)


def _stretch_signal(s, alpha=None, lo_pct=0.5, hi_pct=99.8, gain=1.0, flatten=True):
    """The band signal s (HxW float32, bands high) as used for coloring: the slow
    background taken out (flatten), then stretched from the picture's background (its
    median) to its hi percentile. Percentiles come from at most ~250 000 evenly spread
    pixels (the same numbers to well under 1 %, ~20x faster on a large image)."""
    s = np.asarray(s, dtype=np.float32)
    keep = None
    if alpha is not None:
        keep = alpha > 0.5
        if keep.all():
            keep = None
    step = max(1, int(np.ceil(np.sqrt(s.size / 250_000.0))))
    if flatten:
        if keep is not None:
            ks = keep[::step, ::step]
            fill = float(np.median(s[::step, ::step][ks])) if np.any(ks) else 0.0
            s = np.where(keep, s, np.float32(fill))
        s = flatten_background(s)
    sub = s[::step, ::step]
    if keep is not None:
        ks = keep[::step, ::step]
        v = sub[ks] if np.any(ks) else sub.ravel()
    else:
        v = sub.ravel()
    if v.size == 0:
        v = s.ravel()
    lo, med, hi = np.percentile(v, [lo_pct, 50.0, hi_pct])
    if hi - med > 0.05 * max(1e-6, hi - lo):        # bands stand out from the background
        lo = med
    hi = lo + (hi - lo) / max(1e-3, float(gain))
    out = s - np.float32(lo)
    out *= np.float32(1.0 / max(1e-6, hi - lo))
    np.clip(out, 0.0, 1.0, out=out)
    if keep is not None:
        out *= keep
    return out


def signal(rgb01, alpha=None, invert=None, lo_pct=0.5, hi_pct=99.8, gain=1.0, flatten=True):
    """Band signal 0..1 (bands = 1, background = 0) of an image, for coloring.
    invert None = decide from the background; True = bands are dark (signal = 1 - grey).
    In a color picture the stain is read where it absorbs or glows most: the darkest channel
    for dark bands (blue Coomassie bands are darkest in red), the brightest for light bands;
    a grey picture is the same either way. `flatten` removes the slow background (uneven
    lighting, a bench or scanner bed, see flatten_background). The range starts at the
    picture's background (its median) and ends at the hi percentile; `gain` > 1 brightens
    the bands."""
    g = rgb01.mean(axis=2) if rgb01.ndim == 3 else rgb01
    if invert is None:
        invert = not bands_are_light(g, alpha)
    if rgb01.ndim == 3 and rgb01.shape[2] >= 3:
        r, gg, b = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
        s = (1.0 - np.minimum(np.minimum(r, gg), b)) if invert else np.maximum(np.maximum(r, gg), b)
    else:
        s = (1.0 - g) if invert else g
    return _stretch_signal(s, alpha, lo_pct, hi_pct, gain, flatten)


def colorize(sig01, rgb, on="black"):
    """A band signal shown in a channel color: light on black (fluorescence) or a tint on
    white (on='white', for darkening blends). Returns float RGB 0..1."""
    c = np.asarray(rgb, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(sig01, dtype=np.float32)[:, :, None]
    if on == "white":
        return 1.0 - s * (1.0 - c)
    return s * c


def merge(layers, mode="fluorescence"):
    """Merge layers already in one frame. Each layer: dict(rgb=HxWx3 float 0..1 image,
    sig=HxW band signal 0..1, color=RGB or None (None = the image's own colors),
    opacity 0..1, mask=HxW 0..1 where the layer has pixels).
    fluorescence: sum of signal x color on black (clipped), like a multichannel merge;
    stained: product of tints on white (a stain darkens what is under it);
    normal: each layer painted over the one below at its opacity."""
    if not layers:
        return None
    H, W = layers[0]["sig"].shape[:2]
    if mode == "fluorescence":
        out = np.zeros((H, W, 3), np.float32)
        for L in layers:
            col = L.get("color") or (1.0, 1.0, 1.0)
            m = L.get("mask")
            add = colorize(L["sig"], col, "black") * float(L.get("opacity", 1.0))
            out += add if m is None else add * m[:, :, None]
        return np.clip(out, 0.0, 1.0)
    if mode == "stained":
        out = np.ones((H, W, 3), np.float32)
        for L in layers:
            op = float(L.get("opacity", 1.0))
            t = L["rgb"] if L.get("color") is None else colorize(L["sig"], L["color"], "white")
            t = 1.0 - op * (1.0 - t)
            m = L.get("mask")
            if m is not None:
                t = 1.0 - (1.0 - t) * m[:, :, None]
            out *= t
        return np.clip(out, 0.0, 1.0)
    out = np.ones((H, W, 3), np.float32)
    for L in layers:
        op = float(L.get("opacity", 1.0))
        t = L["rgb"] if L.get("color") is None else colorize(L["sig"], L["color"], "black")
        a = op * (L["mask"] if L.get("mask") is not None else np.ones((H, W), np.float32))
        out = out * (1.0 - a[:, :, None]) + t * a[:, :, None]
    return np.clip(out, 0.0, 1.0)


def colorize_layer_array(arr, key=None, rgb=None, blend="screen"):
    """Image 1 / Image 2 color option: the layer (its displayed, adjusted pixels) in a channel
    color. Light on black for Screen / Normal, a tint on white for Multiply, so the layer
    mixes the way the blend expects. Keeps the alpha. Returns uint8 RGBA."""
    col = rgb if rgb is not None else CHANNEL_RGB.get(key)
    f, alpha = to_float_rgb(arr)
    if col is None:
        out = f
    else:
        s = signal(f, alpha, lo_pct=0.0, hi_pct=100.0)
        if blend == "multiply" and channel_kind(key) == "stain":
            out = stain_colorize(s, key)
        else:
            out = colorize(s, col, "white" if blend == "multiply" else "black")
    a = np.ones(out.shape[:2], np.float32) if alpha is None else alpha
    return (np.dstack([out, a]) * 255.0 + 0.5).astype(np.uint8)
