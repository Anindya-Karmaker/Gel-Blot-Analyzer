"""Gel Blot Analyzer — image understanding for the AI bridge (numpy/scipy only, no Qt).

The AI tools in gba_ai_bridge.py call these functions to *understand* a gel or blot before
they drive the app: which way round the bands are (dark-on-light or light-on-dark), where
the lanes are, which bands are real (noise-gated), which lane is the molecular-weight
ladder, and whether some lanes look like a dilution series of a standard.

Everything here is a pure function of a 2-D grayscale array so it can be unit-tested
without the app. The lane finder is the same algorithm as the Auto Gel wizard
(AutoGelAnalysisDialog._compute_lane_profile / _run_lane_detection): column projection of
the band signal, log-compressed, padded find_peaks with an adaptive prominence sweep that
prefers regularly spaced lanes.

Conventions
-----------
* `gray`  : 2-D float array of the analysis image (what the densitometry measures).
* `sig`   : band signal, HIGH where a band is. For dark-band images sig = max - gray.
* Bands are reported top -> bottom with image-pixel y (already offset by the region origin).
"""

import itertools
import os
import re

import numpy as np

try:
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, grey_opening, median_filter
    from scipy.signal import find_peaks, peak_widths
    SCIPY = True
except Exception:  # pragma: no cover - the app itself requires scipy
    SCIPY = False

# Defaults chosen so that "only true bands" are reported: a band must stand clearly above
# the lane's own noise (SNR), be wider than a speck, and (sample lanes) not be a ripple on
# the shoulder of a much stronger band.
DEFAULT_SNR_MIN = 5.0          # band height / noise sigma
DEFAULT_REL_MIN = 0.01         # sample lanes: >= 1 % of the lane's strongest band
DEFAULT_MIN_WIDTH = 2.0        # FWHM in px; narrower peaks are specks / dust


# ============================================================================ basics
def _ladder_profile_bands(sig, x0, x1, half=35):
    """Bands of a ladder lane measured in a narrow window centred on its sharpest column (lane
    boxes on raw imager files are often too wide and dilute the ladder)."""
    x0, x1 = int(max(0, x0)), int(min(sig.shape[1], x1))
    if x1 - x0 < 4:
        return []
    col = np.std(sig[:, x0:x1], axis=0)
    k = max(3, min(25, (x1 - x0) // 3))
    c = x0 + int(np.argmax(np.convolve(col, np.ones(k) / k, "same")))
    bands, _ = detect_bands(lane_profile(sig, max(0, c - half), min(sig.shape[1], c + half)), is_ladder=True)
    return [b["y"] for b in bands]


def find_ladder_columns(sig, local_noise=False):
    """x centres of ladder-like columns: a ladder has many sharp, separated bands, more than any
    sample lane or background column. Scans narrow vertical strips, counts noise-gated bands and
    returns the centres of clusters well above the typical count (gel edges excluded)."""
    H, W = sig.shape
    win = max(20, W // 70); step = max(4, W // 140)
    xs = list(range(win, W - win, step))
    if len(xs) < 10:
        return []
    cnt = np.array([len(detect_bands(lane_profile(sig, x - win // 2, x + win // 2), is_ladder=True, local_noise=local_noise)[0])
                    for x in xs], float)
    sm = np.convolve(cnt, np.ones(3) / 3.0, "same")
    edge = int(0.03 * W)
    ok = np.array([edge <= x <= W - edge for x in xs])
    base = float(np.median(sm[ok])) if ok.any() else float(np.median(sm))
    thr = max(base + 3.0, 7.0)
    hot = (sm >= thr) & ok
    cols, i = [], 0
    while i < len(xs):
        if hot[i]:
            j = i
            while j + 1 < len(xs) and hot[j + 1]:
                j += 1
            seg = range(i, j + 1)
            cols.append({"x": int(round(np.average([xs[k] for k in seg], weights=[sm[k] for k in seg]))),
                         "bands": float(max(sm[k] for k in seg))})
            i = j + 1
        else:
            i += 1
    return cols


def trim_slanted_edges(gray, keep=None, max_frac=0.15, surround=None, outside=None):
    """Largest axis-aligned rectangle inside the gel: removes the wedges of surround (dark or light)
    left at the borders when the gel's edges are slanted (a gel that is not a perfect rectangle, a
    slight perspective, or the corners left by straightening). Only regions that touch the image
    border and differ clearly from the gel background count as surround, so bands are never
    mistaken for it. Border rows / columns are peeled off, worst first, until every edge is gel.
    keep = (x0, y0, x1, y1) that must stay inside (ladders, band rows); at most max_frac of the
    width / height is removed per side. surround = grey level of the surround measured on the image
    border before the gel was cropped (more reliable for low-contrast wedges); outside = boolean mask
    of pixels known to be outside the gel (transparent corners left by straightening). Returns {"x","y","width","height","trimmed": {...}} or None
    when nothing needs trimming."""
    import cv2
    g = np.asarray(gray, dtype=np.float32)
    H, W = g.shape[:2]
    s = min(1.0, 600.0 / max(H, W))
    sm = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g.copy()
    sm = cv2.GaussianBlur(sm, (0, 0), 1.5)
    h, w = sm.shape
    core = sm[int(0.25 * h):int(0.75 * h), int(0.25 * w):int(0.75 * w)]
    bg = float(np.median(core))
    mad = float(np.median(np.abs(core - bg))) * 1.4826 + 1e-6
    rng = float(np.percentile(sm, 99.5) - np.percentile(sm, 0.5)) + 1e-6
    if surround is not None and abs(bg - float(surround)) > 6.0 * mad:
        # closer to the surround's grey level than to the gel background
        out = np.abs(sm - float(surround)) < 0.5 * np.abs(sm - bg)
    else:
        out = np.abs(sm - bg) > max(8.0 * mad, 0.18 * rng)
    if outside is not None and np.shape(outside) == (H, W):
        o_ = cv2.resize(np.asarray(outside, np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        out = out | o_
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    sur = np.zeros_like(out, dtype=bool)
    for i in range(1, n):
        x_, y_, w_, h_, a_ = stats[i]
        touches = x_ == 0 or y_ == 0 or x_ + w_ >= w or y_ + h_ >= h
        if touches and a_ >= 0.001 * h * w:
            sur |= lab == i
    if not sur.any():
        return None
    gel = ~sur
    if keep is not None:
        kx0, ky0, kx1, ky1 = [int(round(v * s)) for v in keep]
    else:
        kx0, ky0, kx1, ky1 = w, h, 0, 0
    lim_x, lim_y = int(max_frac * w), int(max_frac * h)
    t, b, l, r = 0, h, 0, w
    for _ in range(2 * (lim_x + lim_y)):
        cov = {"top": gel[t, l:r].mean(), "bottom": gel[b - 1, l:r].mean(),
               "left": gel[t:b, l].mean(), "right": gel[t:b, r - 1].mean()}
        cand = [(v, k) for k, v in cov.items() if v < 0.98 and (
            (k == "top" and t < lim_y and t + 1 <= ky0) or (k == "bottom" and h - b < lim_y and b - 1 >= ky1) or
            (k == "left" and l < lim_x and l + 1 <= kx0) or (k == "right" and w - r < lim_x and r - 1 >= kx1))]
        if not cand:
            break
        k = min(cand)[1]
        if k == "top": t += 1
        elif k == "bottom": b -= 1
        elif k == "left": l += 1
        else: r -= 1
    if (t, b, l, r) == (0, h, 0, w):
        return None
    X0, Y0 = int(np.ceil(l / s)), int(np.ceil(t / s)); X1, Y1 = int(np.floor(r / s)), int(np.floor(b / s))
    X0, Y0, X1, Y1 = min(X0, W - 2), min(Y0, H - 2), max(X1, X0 + 2), max(Y1, Y0 + 2)
    return {"x": X0, "y": Y0, "width": min(W, X1) - X0, "height": min(H, Y1) - Y0,
            "trimmed": {"left": X0, "top": Y0, "right": W - min(W, X1), "bottom": H - min(H, Y1)}}


def fallback_lane_region(gray, max_val, n_lanes=None, analysis=None, dark_bands=True):
    """Backup when suggest_gel_region finds no ladder pair (one ladder only, ladders not at the ends,
    unusual gels): keep the full width, but cut away the comb wells above and the dye front below,
    using the bands of the ladder lane(s) that analyze() identifies (comb artefacts removed as the
    longest evenly spaced run). Returns {"x","y","width","height","method"} or None."""
    g = np.asarray(gray, dtype=float)
    H, W = g.shape[:2]
    res = analysis or analyze(g, max_val, gel_type="auto", expected_lanes=n_lanes)
    lanes = res.get("lanes") or []
    lad = [ln for ln in lanes if ln["lane"] in (res.get("ladder_lanes") or [])] or \
          sorted(lanes, key=lambda ln: -ln.get("n_bands", 0))[:1]
    best, above = None, None
    for ln in lad:
        ys = sorted(int(b["y"]) for b in ln.get("bands") or [])
        if len(ys) < 5:
            continue
        st = np.diff(ys); typ = float(np.median(st)); runs, cur = [], [ys[0]]
        for y, d in zip(ys[1:], st):
            if d > 3.0 * typ:
                runs.append(cur); cur = []
            cur.append(y)
        runs.append(cur); k_ = max(range(len(runs)), key=lambda i: len(runs[i])); run = runs[k_]
        if len(run) >= 5 and (best is None or len(run) > len(best)):
            best = run
            above = runs[k_ - 1][-1] if k_ > 0 else None      # last comb / well artefact above the ladder
    if not best:
        return None
    # dye front: a band row present in most lanes below the ladder run's lower part
    tol = max(10, int(0.012 * H))
    others = [ln for ln in lanes if ln not in lad]
    rows = sorted({int(b["y"]) for ln in others for b in ln.get("bands") or [] if b["y"] > best[len(best) // 2]})
    need = max(3, int(0.6 * len(others))) if others else 10 ** 6
    dye = next((y for y in rows if sum(1 for ln in others if any(abs(b["y"] - y) <= 1.5 * tol for b in ln.get("bands") or [])) >= need), None)
    run = [y for y in best if dye is None or y < dye - tol] or best
    sp = float(np.median(np.diff(run))) if len(run) > 1 else 0.05 * H
    # Top: trimmed only when comb / well artefacts were seen above the ladder run (halfway between
    # them and the first ladder band); otherwise the top is kept -- a backup must never cut bands.
    y0 = max(0, int(round(min((above + run[0]) / 2.0, run[0] - 2.0 * sp)))) if above is not None else 0
    if dye is not None:                          # halfway between the dye front and the lowest band of ANY lane above it
        low = max([int(b["y"]) for ln in lanes for b in ln.get("bands") or [] if run[0] < b["y"] < dye - tol] or [run[-1]])
        y1 = min(H, int(round((dye + low) / 2.0)))
    else:
        y1 = min(H, int(round(run[-1] + 1.0 * sp)))
    if y1 - y0 < 0.35 * H or (y1 - y0) >= 0.97 * H:
        return None
    return {"x": 0, "y": y0, "width": W, "height": y1 - y0, "dye_front_y": dye, "ladder_bands": run,
            "method": "backup: rows from above the top ladder band to %s (full width; ladders not found at both ends)"
                      % ("just above the dye front" if dye is not None else "below the bottom ladder band")}


def suggest_gel_region(gray, max_val, analysis=None, dark_bands=True, n_lanes=None, _local_noise=False):
    """Where the lanes are on a raw imager file (gel + comb + edges + dye front).

    x: the two outermost ladder columns (find_ladder_columns, or the ladder lanes of `analysis`)
    bracket the sample lanes; the region runs half a lane pitch beyond each (pitch = ladder
    distance / (n_lanes - 1) when the lane count is known). Only used when the ladders sit at the
    two ends of the gel, so lanes outside them are never cut off.
    y: ladder bands are those found at the same height in both ladders (narrow profiles); the dye
    front is the band also present in most lanes between them; the region ends halfway between the
    dye front and the last ladder band and starts two band steps above the top ladder band.
    Returns {"x","y","width","height","pitch","ladder_x","dye_front_y","ladder_bands"} or None."""
    g = np.asarray(gray, dtype=float)
    sig = band_signal(g, max_val, dark_bands=dark_bands)
    H, W = sig.shape
    cols = find_ladder_columns(sig, local_noise=_local_noise)
    tol = max(10, int(0.012 * H))
    def _bands(x, half):
        bands, _ = detect_bands(lane_profile(sig, max(0, int(x) - half), min(W, int(x) + half)), is_ladder=True, local_noise=_local_noise)
        return [b["y"] for b in bands]
    def _n_match(a, b):
        return sum(1 for y in a if b and abs(min(b, key=lambda q: abs(q - y)) - y) <= tol)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if cols[j]["x"] - cols[i]["x"] >= 0.3 * W:
                h0 = max(15, W // 60)
                ba, bb = _bands(cols[i]["x"], h0), _bands(cols[j]["x"], h0)
                m = _n_match(ba, bb)
                # agreement as a FRACTION, so a noisy gel edge with many peaks cannot win on count
                pairs.append((m / float(max(1, len(ba) + len(bb) - m)), m, cols[i]["x"], cols[j]["x"]))
    pairs = sorted([q for q in pairs if q[1] >= 5], reverse=True)
    # Candidate ladder pairs, best agreement first. A column beside a ladder (its wide bands spill
    # over, or a well edge) can agree slightly better than the ladder itself, especially after an
    # 8-bit export or on a dim image; so every pair is tried and the first that yields a valid
    # lane region wins, instead of trusting the single best score.
    cands = [(q[2], q[3]) for q in pairs]

    def _from_analysis():
        res = analysis or analyze(g, max_val, gel_type="auto")
        lad = [ln for ln in (res.get("lanes") or []) if ln["lane"] in (res.get("ladder_lanes") or [])]
        if len(lad) < 2:
            return None
        return (min(l["center_x"] for l in lad), max(l["center_x"] for l in lad))

    _why = []
    def _region(xl, xr):
        if xr - xl < 0.3 * W or xl > 0.3 * W or xr < 0.7 * W:     # ladders not near the two ends of the gel
            _why.append((int(xl), int(xr), 'if xr - xl < 0.3 * W or xl > 0.3 * W or xr < 0.7 * W:     # ')); return None
        pitch = (xr - xl) / float(n_lanes - 1) if n_lanes and n_lanes > 2 else max(30.0, (xr - xl) / 9.0)
        half = max(15, W // 60)                      # the narrow strip the ladders were found with
        def bands_at(x):
            bands, _ = detect_bands(lane_profile(sig, max(0, x - half), min(W, x + half)), is_ladder=True, local_noise=_local_noise)
            return [b["y"] for b in bands]
        pl, pr = bands_at(int(xl)), bands_at(int(xr))
        matched = sorted({int(round((y + min(pr, key=lambda q: abs(q - y))) / 2.0))
                          for y in pl if pr and abs(min(pr, key=lambda q: abs(q - y)) - y) <= tol})
        if len(matched) < 5:
            _why.append((int(xl), int(xr), 'if len(matched) < 5:')); return None
        inner = [int(xl + k * (xr - xl) / 6.0) for k in range(1, 6)]
        inner_bands = [bands_at(x) for x in inner]
        def n_lanes_with(y):
            return sum(1 for bl in inner_bands if any(abs(b - y) <= 1.5 * tol for b in bl))
        # dye front: a band row shared by (nearly) every lane between the ladders, in the lower part
        # of the ladder (it may bend, so it is NOT required to match between the two ladders)
        lad_all = sorted(pl + pr)
        low_cut = float(np.percentile(lad_all, 70)) if lad_all else float(np.median(matched))
        rows = sorted({y for bl in inner_bands for y in bl if y > low_cut and n_lanes_with(y) >= 4})
        dye = None
        if rows:
            first = rows[0]
            dye = int(round(np.median([y for y in rows if y - first <= 2 * tol])))
        ladder = [y for y in matched if dye is None or y < dye - tol]
        if len(ladder) < 4:
            _why.append((int(xl), int(xr), 'if len(ladder) < 4:')); return None
        st = np.diff(ladder); typ = float(np.median(st)); runs, cur = [], [ladder[0]]
        for y, d in zip(ladder[1:], st):          # wells / comb artefacts sit far above the ladder run
            if d > 3.0 * typ:
                runs.append(cur); cur = []
            cur.append(y)
        runs.append(cur); ladder = max(runs, key=len)
        if len(ladder) < 4:
            _why.append((int(xl), int(xr), 'if len(ladder) < 4:')); return None
        sp = float(np.median(np.diff(ladder)))
        x0 = max(0, int(round(xl - 0.75 * pitch))); x1 = min(W, int(round(xr + 0.75 * pitch)))
        y0 = max(0, int(round(ladder[0] - 2.0 * sp)))
        if dye is not None:                          # the lowest band of EITHER ladder above the dye front
            low = max([y for y in pl + pr if ladder[0] < y < dye - tol] or [ladder[-1]])
            y1 = min(H, int(round((dye + low) / 2.0)))
        else:
            y1 = min(H, int(round(max([y for y in pl + pr if y <= ladder[-1] + 3 * sp] or [ladder[-1]]) + 0.5 * sp)))
        if y1 - y0 < max(4 * sp, 0.45 * H) or len(ladder) < 5:
            _why.append((int(xl), int(xr), 'if y1 - y0 < max(4 * sp, 0.45 * H) or len(ladder) < 5:')); return None
        return {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0, "pitch": round(pitch, 1),
                "ladder_x": [int(xl), int(xr)], "dye_front_y": dye, "ladder_bands": ladder}

    tried = set()
    for xl, xr in cands:
        if (xl, xr) in tried:
            continue
        tried.add((xl, xr))
        r = _region(xl, xr)
        if r:
            return r
    fb = _from_analysis()
    if fb and fb not in tried:
        tried.add(fb)
        r = _region(*fb)
        if r:
            return r
    # A ladder can be missed as a column (its strip also crosses high-contrast comb wells), while
    # the other ladder is found. Pair by pattern instead: for each ladder-like column, scan the
    # opposite end of the gel for the strip whose bands line up best with it.
    h0 = max(15, W // 60); stp = max(4, W // 140)
    for c in sorted(cols, key=lambda c: -c["bands"]):
        xa = int(c["x"]); ba = _bands(xa, h0)
        if len(ba) < 5:
            continue
        rng = range(int(0.03 * W), int(0.3 * W), stp) if xa > 0.5 * W else range(int(0.7 * W), int(0.97 * W), stp)
        scored = []
        for x in rng:
            bb = _bands(x, h0); m = _n_match(ba, bb)
            if m >= 5:
                scored.append((m / float(max(1, len(ba) + len(bb) - m)), m, x))
        for _sc in sorted(scored, reverse=True)[:6]:
            xb = _sc[2]
            pr_ = (min(xa, xb), max(xa, xb))
            if pr_ in tried:
                continue
            tried.add(pr_)
            r = _region(*pr_)
            if not r:
                continue
            r["ladder_scan"] = True       # one ladder found by pattern: x may be off by a fraction of a lane
            return r

    if os.environ.get("GBA_REGION_DEBUG"):
        print("suggest_gel_region(local_noise=%s): cols=%s pairs=%s rejected=%s" % (_local_noise, [c["x"] for c in cols],
              [(round(q[0], 2), q[1], q[2], q[3]) for q in pairs], _why))
    if not _local_noise:
        # Nothing found: retry with a local noise estimate (high-contrast comb wells in an 8-bit
        # export can hide the fainter ladder bands). Raw files that already work are unaffected.
        return suggest_gel_region(gray, max_val, analysis=analysis, dark_bands=dark_bands,
                                  n_lanes=n_lanes, _local_noise=True)
    return None


def find_gel_body(gray):
    """The gel itself on a raw imager file: the largest region that differs from the uniform
    surround (border pixels). Returns {"x","y","width","height","angle_deg","fill"} (angle of the
    gel's rectangle, Rotation-slider convention) or None when the gel fills the image or no
    clear rectangle is found."""
    import cv2
    g = np.asarray(gray, dtype=np.float32)
    H, W = g.shape
    s = min(1.0, 800.0 / max(H, W))
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g.copy()
    small = cv2.GaussianBlur(small, (0, 0), 3.0)
    b = max(2, int(0.02 * min(small.shape)))
    border = np.concatenate([small[:b].ravel(), small[-b:].ravel(), small[:, :b].ravel(), small[:, -b:].ravel()])
    out = float(np.median(border))
    dev = np.abs(small - out)
    hi = float(np.percentile(dev, 99.5))
    if hi <= 1e-6:
        return None
    d8 = np.clip(dev / hi * 255.0, 0, 255).astype(np.uint8)
    _, m = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[i, cv2.CC_STAT_AREA]); A = float(small.shape[0] * small.shape[1])
    if not (0.08 * A <= area <= 0.9 * A):
        return None
    ys, xs = np.nonzero(lab == i)
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    if rw < rh:                                        # make the angle that of the long (horizontal) side
        ang = ang - 90.0 if ang > 0 else ang + 90.0
        rw, rh = rh, rw
    if ang > 45: ang -= 90
    if ang < -45: ang += 90
    fill = area / max(1.0, rw * rh)
    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    return {"x": int(x / s), "y": int(y / s), "width": int(w / s), "height": int(h / s),
            "angle_deg": float(np.round(-ang * 20.0) / 20.0), "fill": round(float(fill), 2)}


def estimate_rotation_ladders(gray, max_val, analysis=None, max_deg=6.0):
    """Tilt from the MW ladders: the vertical offset between the two outermost ladders (cross-
    correlation of their narrow lane profiles) over their horizontal distance. This is the tilt
    that biases MW calibration, and unlike whole-image edge methods it is not fooled by the gel
    box, glow or vignetting. Same sign convention as the Rotation slider (+ = rotate clockwise).
    Returns {"angle_deg", "confidence", "method": "ladders", "ladders"} or None."""
    res = analysis or analyze(gray, max_val, gel_type="auto")
    lanes = res.get("lanes") or []
    lad = [ln for ln in lanes if ln["lane"] in (res.get("ladder_lanes") or [])]
    if len(lad) < 2:
        return None
    left, right = min(lad, key=lambda l: l["center_x"]), max(lad, key=lambda l: l["center_x"])
    dx = float(right["center_x"] - left["center_x"])
    if dx < 0.2 * np.asarray(gray).shape[1]:
        return None
    dark = res.get("polarity", {}).get("polarity") != "light_bands"
    sig = band_signal(np.asarray(gray, dtype=float), max_val, dark_bands=dark)

    def prof(ln):
        x0, x1 = int(max(0, ln["x0"])), int(min(sig.shape[1], ln["x1"]))
        col = np.std(sig[:, x0:x1], axis=0)
        k = max(3, min(25, (x1 - x0) // 3))
        c = x0 + int(np.argmax(np.convolve(col, np.ones(k) / k, "same")))
        p = lane_profile(sig, max(0, c - 30), min(sig.shape[1], c + 30))
        p = p - gaussian_filter1d(p, 25.0)                # keep bands, drop slow background
        return (p - p.mean()) / (p.std() + 1e-12), c
    pl, cl = prof(left)
    pr, cr = prof(right)
    dx = float(cr - cl)
    max_lag = int(np.ceil(abs(np.tan(np.radians(max_deg))) * dx))
    n = len(pl)
    best, best_c = 0, -1.0
    for lag in range(-max_lag, max_lag + 1):          # pr[y + lag] ~ pl[y]
        a = pl[max(0, -lag):n - max(0, lag)]
        b = pr[max(0, lag):n - max(0, -lag)]
        if len(a) < n // 3:
            continue
        c = float(np.dot(a, b) / len(a))
        if c > best_c:
            best, best_c = lag, c
    ang = -float(np.degrees(np.arctan2(best, dx)))
    return {"angle_deg": float(np.round(ang * 20.0) / 20.0), "confidence": round(best_c, 2),
            "method": "ladders", "ladders": [left["lane"], right["lane"]], "offset_px": best}


def tilt_signal(img):
    """The picture the tilt is measured on. Grey images: as they are. COLOR images whose bands
    are a stain color (Coomassie / silver photos and scans): the chroma, max(R,G,B) - min(R,G,B),
    which is high on the stained bands and low on the grey/white gel edges, glare, shadows and
    paper -- in a camera photo those edges are stronger than the bands and pulled the estimate
    off by several degrees. Images without real color fall back to the mean of the channels."""
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3 and a.shape[2] >= 3:
        rgb = a[..., :3]
        if _stained_color(rgb):
            return rgb.max(axis=2) - rgb.min(axis=2)
        return rgb.mean(axis=2)
    return a


def _stained_color(rgb):
    """True when a color image has real stain color (Coomassie/silver photo or scan): the
    chroma max(R,G,B) - min(R,G,B) of the strongest 0.1 % of pixels (the bands are a small
    share of the picture) exceeds 10 % of the brightness. Grey exports have chroma 0."""
    rgb = np.asarray(rgb, dtype=np.float32)[..., :3]
    if rgb.size > 12_000_000:
        st = int(np.ceil(np.sqrt(rgb.shape[0] * rgb.shape[1] / 4_000_000)))
        rgb = rgb[::st, ::st]
    top = float(np.percentile(rgb.max(axis=2), 99.5)) or 1.0
    ch = rgb.max(axis=2) - rgb.min(axis=2)
    return float(np.percentile(ch, 99.9)) > 0.1 * top


def _tilt_band_signal(img):
    """Band signal for the tilt (bands HIGH): stain color for color photos/scans
    (_stained_color), else the grey image oriented by its band polarity. 0..1."""
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3 and _stained_color(a):
        sig = a[..., :3].max(axis=2) - a[..., :3].min(axis=2)
    else:
        g = a[..., :3].mean(axis=2) if a.ndim == 3 else a
        lo, hi = np.percentile(g, [0.5, 99.5])
        light = band_polarity(g, None).get("polarity") == "light_bands"
        sig = (g - lo) if light else (hi - g)
    sig = np.clip(sig, 0, None)
    p = float(np.percentile(sig, 99.9)) or 1.0
    return np.clip(sig / p, 0, 1).astype(np.float32)


def _band_strokes(sig, size=2000, max_deg=8.0):
    """Every band of the picture as a stroke: horizontal ridges of the band signal that are
    band-shaped (wider than tall, not touching the picture edge, not wider than 30 % of it).
    For each: [slope_deg, length, thickness, centre_x, centre_y] (lengths in units of the
    working width / height). The centre line is the sub-pixel ridge peak of every column."""
    import cv2
    from scipy.ndimage import gaussian_filter
    H, W = sig.shape
    sc = min(1.0, float(size) / max(H, W))
    sm = cv2.resize(sig, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else sig
    h, w = sm.shape
    sg = max(1.5, 0.004 * h)
    rid = -gaussian_filter(sm, sigma=(sg, 1.0), order=(2, 0))
    rid[rid < 0] = 0
    v = rid[rid > 0]
    if v.size < 100:
        return [], None
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-9
    m = (rid > med + 4.0 * mad).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out, keep = [], np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bw < max(8, 0.015 * w) or bw > 0.30 * w or bw < 2.5 * bh or bh > 0.08 * h:
            continue
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        keep[i] = True
        pad = int(np.ceil(2.0 * sg + 0.5 * bh)) + 2
        ya, yb = max(0, y - pad), min(h, y + bh + pad)
        win = rid[ya:yb, x:x + bw]
        if win.shape[0] < 3:
            continue
        pk = np.argmax(win, axis=0)
        pv = win[pk, np.arange(bw)]
        inside = (lab[y:y + bh, x:x + bw] == i).any(axis=0)
        ok = inside & (pv > 0.3 * float(pv.max())) & (pk > 0) & (pk < win.shape[0] - 1)
        if ok.sum() < 8:
            continue
        cols = np.nonzero(ok)[0]
        y0v, y1v, y2v = win[pk[cols] - 1, cols], win[pk[cols], cols], win[pk[cols] + 1, cols]
        den = y0v - 2 * y1v + y2v
        off = np.where(np.abs(den) > 1e-9, 0.5 * (y0v - y2v) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
        cy = pk[cols] + np.clip(off, -1, 1)
        k, c0 = np.polyfit(cols.astype(np.float64), cy, 1, w=np.sqrt(pv[cols]))
        ang = float(np.degrees(np.arctan(k)))
        if abs(ang) > max_deg:
            continue
        out.append([ang, len(cols) / float(w), bh / float(h), (x + bw / 2.0) / w, (ya + c0 + k * bw / 2.0) / h])
    mask = keep[lab].astype(np.float32)
    return out, mask


def _tilt_from_band_slopes(strokes):
    """Weighted median of the band slopes (a band counts by its length, at most 3x a typical
    band; bands more than twice the typical thickness -- overloaded smears -- left out).
    Rotation-slider degrees, or None with fewer than 3 bands."""
    if len(strokes) < 3:
        return None
    B = np.asarray(strokes, dtype=np.float64)
    B = B[B[:, 2] <= 2.0 * float(np.median(B[:, 2]))]
    if len(B) < 3:
        return None
    w_ = np.minimum(B[:, 1], 3.0 * float(np.median(B[:, 1])))
    o = np.argsort(B[:, 0]); cw = np.cumsum(w_[o]) / w_.sum()
    return -float(B[o, 0][int(np.searchsorted(cw, 0.5))])


def _tilt_ladder_pair(sig, max_deg=6.0):
    """Tilt from two ladders: ladder-like columns (many sharp bands) are found, and of every
    pair at least a quarter of the picture apart the one whose band patterns match best is
    used; the vertical offset of the match over their distance is the tilt (the offset that
    biases MW sizing). Rotation-slider degrees, or None."""
    import cv2
    from scipy.signal import find_peaks
    H, W = sig.shape
    s = min(1.0, 1500.0 / max(H, W))
    g = cv2.resize(sig * 255.0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else sig * 255.0
    H, W = g.shape
    win = max(20, W // 70); step = max(4, W // 140)
    xs = np.arange(win, W - win, step)
    if len(xs) < 10:
        return None
    cnt = np.array([len(detect_bands(lane_profile(g, x - win // 2, x + win // 2), is_ladder=True)[0]) for x in xs], float)
    sm = np.convolve(cnt, np.ones(3) / 3.0, "same")
    pk, _ = find_peaks(np.r_[0, sm, 0], distance=max(1, int(0.04 * W / step)))
    pk = [p - 1 for p in pk if 0 <= p - 1 < len(xs) and sm[p - 1] >= 4]
    pk = sorted(pk, key=lambda p: -sm[p])[:10]
    hw = max(6, W // 90)

    def prof(x):
        p_ = g[:, max(0, x - hw):x + hw].mean(axis=1)
        p_ = p_ - gaussian_filter1d(p_, max(8.0, H / 60.0))
        return (p_ - p_.mean()) / (p_.std() + 1e-9)
    P = {p: prof(int(xs[p])) for p in pk}
    best = None
    for a_ in pk:
        for b_ in pk:
            dx = float(xs[b_] - xs[a_])
            if dx < 0.25 * W:
                continue
            pl, pr = P[a_], P[b_]; n = len(pl)
            m_ = int(np.ceil(np.tan(np.radians(max_deg)) * dx))
            for lag in range(-m_, m_ + 1):
                c = float(np.dot(pl[max(0, -lag):n - max(0, lag)], pr[max(0, lag):n - max(0, -lag)]) / (n - abs(lag)))
                if best is None or c > best[0]:
                    best = (c, lag, dx)
    if best is None:
        return None
    return -float(np.degrees(np.arctan2(best[1], best[2])))


def _tilt_projection(img, max_deg=6.0, width=600):
    """Projection-profile tilt of the whole picture (the estimator of 9.9.1-9.9.5): horizontal
    structures give the sharpest row projection when level. Color images are measured on the
    stain color (tilt_signal). Returns (angle_deg, gain over 0 deg)."""
    import cv2
    g = tilt_signal(img)
    if g.ndim != 2 or min(g.shape) < 16:
        return 0.0, 1.0
    lo, hi = np.percentile(g, 1), np.percentile(g, 99.5)
    g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    s = min(1.0, float(width) / g.shape[1])
    if s < 1.0:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    edge = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return _best_projection_angle(edge, max_deg, energy="diff")


def _best_projection_angle(img, max_deg=6.0, energy="diff"):
    import cv2
    h, w = img.shape

    def score(th):
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -th, 1.0)
        rows = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0).sum(axis=1)
        return float(np.sum(np.diff(rows) ** 2)) if energy == "diff" else float(np.sum(rows ** 2))
    coarse = np.arange(-max_deg, max_deg + 1e-9, 0.25)
    sc = [score(t) for t in coarse]
    b = float(coarse[int(np.argmax(sc))])
    fine = np.arange(b - 0.3, b + 0.3 + 1e-9, 0.05)
    sf = [score(t) for t in fine]
    best = float(fine[int(np.argmax(sf))])
    s0 = score(0.0)
    return best, (float(max(sf) / s0) if s0 > 0 else 1.0)


def estimate_rotation(gray, max_deg=6.0, width=600):
    """Tilt of a gel or blot, in degrees, in the convention of the app's Transform > Rotation
    slider (the angle Apply must rotate by to make lanes vertical and bands horizontal).
    `gray` may be grey or COLOR (color photos/scans are measured on the stain color).

    Measured on the BANDS (9.9.6):
      1. Ladder pair: the two ladders' band patterns are matched; their vertical offset over
         their distance is the tilt that biases MW sizing.
      2. Band slopes: every band's own centre-line slope, weighted median.
      Both come from the bands only, so gel/slab edges, glare, shadows, labels and the photo
      frame do not count. When the two agree (within 1.75 deg) the ladder value is used.
      3. Otherwise the median of the band slopes, the projection of the band strokes and the
         whole-picture projection (the 9.9.1-9.9.5 estimator) -- whichever two agree.
    Benchmarked on 138 GBA-saved gels x 3 known rotations and 7 raw imager/camera files.
    Returns {"angle_deg", "confidence", "method", "estimates"}; confidence > 1 means a
    clear answer (the old projection gain is kept for the fallback)."""
    a = np.asarray(gray, dtype=np.float32)
    if min(a.shape[:2]) < 16:
        return {"angle_deg": 0.0, "confidence": 1.0, "method": "none"}
    if a.ndim == 3 and a.shape[2] > 3:
        a = a[..., :3]
    est = {}
    try:
        sig = _tilt_band_signal(a)
        strokes, mask = _band_strokes(sig)
        est["band_slopes"] = _tilt_from_band_slopes(strokes)
        try:
            est["ladders"] = _tilt_ladder_pair(sig, max_deg)
        except Exception:
            est["ladders"] = None
        if mask is not None and mask.any():
            est["band_projection"] = _best_projection_angle(mask, max_deg, energy="rows")[0]
    except Exception:
        strokes = []
    proj, gain = _tilt_projection(a, max_deg, width)
    est["picture_projection"] = proj
    lad, bs = est.get("ladders"), est.get("band_slopes")
    if lad is not None and bs is not None and abs(lad - bs) <= 1.75:
        ang, method, conf = lad, "ladders, confirmed by band slopes", max(2.0, gain)
    else:
        vals = [v for v in (bs, est.get("band_projection"), proj) if v is not None]
        ang = float(np.median(vals)) if vals else 0.0
        method = "median of band slopes, band projection and picture projection"
        conf = gain if abs(ang - proj) < 0.3 else (1.5 if len(vals) == 3 else 1.0)
    ang = float(np.clip(np.round(ang * 20.0) / 20.0, -max_deg, max_deg))
    if abs(ang) < 0.05:
        ang, conf = 0.0, 1.0
    return {"angle_deg": ang, "confidence": round(float(conf), 2), "method": method,
            "bands": len(strokes),
            "estimates": {k: (None if v is None else round(float(v), 2)) for k, v in est.items()}}


def _rotate_keep(a, ang):
    """Rotate an array as the Transform tab does (about its centre, +ang = clockwise, canvas
    enlarged to hold it). Returns (rotated, 3x3 matrix original px -> rotated px)."""
    import cv2
    a = np.asarray(a, dtype=np.float32)
    h, w = a.shape[:2]
    c, s_ = abs(np.cos(np.radians(ang))), abs(np.sin(np.radians(ang)))
    W2, H2 = int(np.ceil(w * c + h * s_)), int(np.ceil(h * c + w * s_))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -ang, 1.0)
    M[0, 2] += (W2 - w) / 2.0; M[1, 2] += (H2 - h) / 2.0
    fill = np.median(a.reshape(-1, a.shape[2]) if a.ndim == 3 else a.ravel(), axis=0)
    bv = tuple(float(v) for v in np.atleast_1d(fill)) if a.ndim == 3 else float(fill)
    r = cv2.warpAffine(a, M, (W2, H2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
    return r, np.vstack([M, [0.0, 0.0, 1.0]])


def _band_components(sig, k, thr, peak=0.0):
    """Band-shaped pieces of the band-ridge image at scale k: (x centre, y centre, width,
    peak) in the scaled pixels, plus the ridge image."""
    import cv2
    R = _band_ridges(sig, k, is_signal=True)
    hh, ww = R.shape
    n, lab, st, cen = cv2.connectedComponentsWithStats((R > thr).astype(np.uint8))
    out = []
    for i in range(1, n):
        x, y, bw, bh, _a = st[i]
        if not (0.008 * ww <= bw <= 0.12 * ww and bw >= 2 * bh and x > 1 and y > 1
                and x + bw < ww - 1 and y + bh < hh - 1):
            continue
        sub = R[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == i]
        pv = float(sub.max()) if sub.size else 0.0
        if pv >= peak:
            out.append((x + bw / 2.0, float(cen[i][1]), float(bw), pv))
    return R, np.asarray(out, dtype=np.float64).reshape(-1, 4)


def _ladder_columns(C, hh):
    """Columns of stacked bands (lanes with >= 4 bands), from band pieces C."""
    if len(C) < 4:
        return []
    mw = float(np.median(C[:, 2]))
    cl = []
    for i in np.argsort(C[:, 0]):
        for c in cl:
            if abs(float(np.median(C[c, 0])) - C[i, 0]) <= 0.5 * mw:
                c.append(i)
                break
        else:
            cl.append([i])
    cols = []
    for c in cl:
        ys = np.sort(C[c, 1]); u = [ys[0]]
        for y in ys[1:]:
            if y - u[-1] > 0.006 * hh:
                u.append(y)
        cols.append({"x": float(np.median(C[c, 0])), "bands": np.asarray(u)})
    cols.sort(key=lambda c: c["x"])
    merged = []                                       # one lane split in two pieces
    for c in cols:
        if merged and c["x"] - merged[-1]["x"] <= 1.2 * mw:
            m = merged[-1]
            ys = np.sort(np.r_[m["bands"], c["bands"]]); u = [ys[0]]
            for y in ys[1:]:
                if y - u[-1] > 0.006 * hh:
                    u.append(y)
            m["bands"] = np.asarray(u); m["x"] = 0.5 * (m["x"] + c["x"])
        else:
            merged.append(dict(c))
    return [c for c in merged if len(c["bands"]) >= 4]


def _ladder_pair(cols, hh):
    """The two far-apart columns whose band patterns agree best (same bands at nearly the
    same heights), or None."""
    if len(cols) < 2:
        return None
    tol = max(2.0, 0.008 * hh)
    span = cols[-1]["x"] - cols[0]["x"]
    best = None
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            dx = b["x"] - a["x"]
            if dx < 0.4 * span:
                continue
            mo = np.tan(np.radians(4.0)) * dx + tol
            bb = None
            for d in np.unique(np.round((b["bands"][None, :] - a["bands"][:, None]).ravel())):
                if abs(d) > mo:
                    continue
                n = int(np.sum(np.min(np.abs(a["bands"][:, None] + d - b["bands"][None, :]), axis=1) <= tol))
                if bb is None or n > bb:
                    bb = n
            if bb is None or bb < 3:
                continue
            f = 2.0 * bb / (len(a["bands"]) + len(b["bands"]))
            if best is None or bb * f > best[0]:
                best = (bb * f, a, b)
    return None if best is None else [best[1], best[2]]


def find_ladders(img, max_ladders=2, size=1200):
    """Ladder lanes of a LEVEL gel/blot image (grey or color, any polarity).
    Bands are the band-shaped pieces of the band-ridge image; a ladder is a column of stacked
    bands, and with two or more columns the far-apart pair whose band patterns agree is taken
    (one column when there is no such pair). A gel that fills only a small part of the picture
    (a scan of the whole scanner bed) is first cut to the area holding its bands, and on a
    textured picture (bands found everywhere) the band threshold is raised until only real
    lanes are left. Returns [{"x", "bands": [y, ...]}, ...] left to right, in image pixels."""
    sig = np.asarray(_tilt_band_signal(np.asarray(img, dtype=np.float32)), dtype=np.float32)
    H0, W0 = sig.shape
    X0 = Y0 = 0
    try:
        k0 = min(1.0, 1000.0 / max(H0, W0))
        _R0, C0 = _band_components(sig, k0, 0.5)
        if len(C0) >= 3:
            xa = np.percentile(C0[:, 0] - C0[:, 2] / 2, 2) / k0
            xb = np.percentile(C0[:, 0] + C0[:, 2] / 2, 98) / k0
            ya, yb = np.percentile(C0[:, 1], 2) / k0, np.percentile(C0[:, 1], 98) / k0
            mx, my = 0.5 * (xb - xa) + 10, 1.0 * (yb - ya) + 10
            x0, x1 = int(max(0, xa - mx)), int(min(W0, xb + mx))
            y0, y1 = int(max(0, ya - my)), int(min(H0, yb + my))
            if (x1 - x0) * (y1 - y0) < 0.25 * W0 * H0 and x1 - x0 > 50 and y1 - y0 > 50:
                X0, Y0 = x0, y0
                sig = sig[y0:y1, x0:x1]
    except Exception:
        pass
    k = min(1.0, float(size) / max(sig.shape))
    chosen = []
    for peak in (0.15, 0.3, 0.45):
        R, C = _band_components(sig, k, 0.08, peak)
        cols = _ladder_columns(C, R.shape[0])
        if len(cols) > 12 and peak < 0.45:            # texture: "bands" in every column
            continue
        pair = _ladder_pair(cols, R.shape[0]) if max_ladders >= 2 else None
        if pair:
            chosen = pair
        elif cols:
            chosen = [max(cols, key=lambda c: len(c["bands"]))]
        if chosen:
            break
    out = []
    for c in chosen:
        if len(chosen) == 2:
            side = "left" if c is chosen[0] else "right"
        else:   # a lone ladder: the sample bands lie on its other side
            # (the band-ridge signal on each side of it: the sample lanes)
            hw_ = float(np.median(C[:, 2])) if len(C) else 10.0
            xi = int(round(c["x"]))
            nl = float(R[:, :max(0, int(xi - hw_))].sum())
            nr = float(R[:, min(R.shape[1], int(xi + hw_)):].sum())
            side = "left" if nr >= nl else "right"
        out.append({"x": c["x"] / k + X0, "bands": sorted(float(y) / k + Y0 for y in c["bands"]), "side": side})
    return out


# ---------------------------------------------------------------- ladders WITH their sizes
# Mean migration of the Precision Plus protein ladder (250 ... 10 kDa) on 163 saved gels, as
# 0 (top band) .. 1 (bottom band) along the ladder (band-to-band spread about 0.03; the same
# mean from 132 gels when 16 test gels are left out). Other ladders are placed on this curve
# by their sizes (migration follows the size whatever the brand); ladders outside its size
# range use the same shape over their own range.
_LADDER_REF_MW = np.array([250, 150, 100, 75, 50, 37, 25, 20, 15, 10], dtype=float)
_LADDER_REF_U = np.array([0.0, 0.093, 0.199, 0.294, 0.429, 0.542, 0.715, 0.786, 0.912, 1.0])


def ladder_template(sizes):
    """Expected position (0 = top band .. 1 = bottom band) of each ladder size."""
    lm = np.log10(np.asarray(sizes, dtype=float))
    pp = np.log10(_LADDER_REF_MW)
    if lm.max() <= pp.max() + 0.05 and lm.min() >= pp.min() - 0.05:
        u = np.interp(-lm, -pp, _LADDER_REF_U)
    else:
        x = (lm[0] - lm) / max(1e-9, lm[0] - lm[-1])
        u = np.interp(x, (pp[0] - pp) / (pp[0] - pp[-1]), _LADDER_REF_U)
    span = max(1e-9, float(u.max() - u.min()))
    return (u - u.min()) / span


def ladder_candidates(img, size=1200):
    """Every column of stacked bands (at least 4) of a LEVEL picture at several band
    thresholds, in picture px: [{"x", "bands"}] (the band pieces of find_ladders)."""
    sig = np.asarray(_tilt_band_signal(np.asarray(img, dtype=np.float32)), dtype=np.float32)
    H0, W0 = sig.shape
    X0 = Y0 = 0
    try:
        k0 = min(1.0, 1000.0 / max(H0, W0))
        _R0, C0 = _band_components(sig, k0, 0.5)
        if len(C0) >= 3:
            xa = np.percentile(C0[:, 0] - C0[:, 2] / 2, 2) / k0
            xb = np.percentile(C0[:, 0] + C0[:, 2] / 2, 98) / k0
            ya, yb = np.percentile(C0[:, 1], 2) / k0, np.percentile(C0[:, 1], 98) / k0
            mx, my = 0.5 * (xb - xa) + 10, 1.0 * (yb - ya) + 10
            x0, x1 = int(max(0, xa - mx)), int(min(W0, xb + mx))
            y0, y1 = int(max(0, ya - my)), int(min(H0, yb + my))
            if (x1 - x0) * (y1 - y0) < 0.25 * W0 * H0 and x1 - x0 > 50 and y1 - y0 > 50:
                X0, Y0 = x0, y0
                sig = sig[y0:y1, x0:x1]
    except Exception:
        pass
    k = min(1.0, float(size) / max(sig.shape))
    out = []
    for peak in (0.08, 0.15, 0.3, 0.45):
        R, C = _band_components(sig, k, 0.08, peak)
        for c in _ladder_columns(C, R.shape[0]):
            out.append({"x": c["x"] / k + X0, "bands": sorted(float(y) / k + Y0 for y in c["bands"])})
    return out, W0, H0


def label_ladder(ys, sizes, tol_frac=0.05):
    """Which ladder size each band of one lane is: y = y0 + S * u(size) (u: ladder_template).
    Every (band, size) pair with every other one proposes S, y0; a size counts when it lands
    within 5 % of the ladder length of a band (one band each, in order). Refined by least
    squares. Returns (score, {size index: y}, rms as a fraction of the ladder) or None;
    score = sizes matched - 0.5 x bands left over - rms / tol (a sample lane full of bands or
    a ladder read a band off scores low)."""
    ys = np.asarray(sorted(ys), dtype=float)
    u = ladder_template(sizes)
    L, n = len(u), len(ys)
    if n < 3 or L < 3:
        return None
    I, J = np.triu_indices(n, 1)
    P, Q = np.triu_indices(L, 1)
    du = u[Q] - u[P]
    keep = du > 0.15
    P, Q, du = P[keep], Q[keep], du[keep]
    if not len(P):
        return None
    S = (ys[J][:, None] - ys[I][:, None]) / du[None, :]
    Y0 = ys[I][:, None] - S * u[P][None, :]
    S = S.ravel(); Y0 = Y0.ravel()
    span = ys[-1] - ys[0]
    ok = (S > 0.5 * span) & (S < 3.0 * span)
    S, Y0 = S[ok], Y0[ok]
    if not len(S):
        return None
    pred = Y0[:, None] + S[:, None] * u[None, :]
    d = np.abs(pred[:, :, None] - ys[None, None, :])
    j = d.argmin(axis=2); dm = d.min(axis=2)
    tol = tol_frac * S[:, None]
    hit = dm <= tol
    jj = np.where(hit, j, -1 - np.arange(L)[None, :])
    srt = np.sort(jj, axis=1)
    nm = 1 + np.sum(srt[:, 1:] != srt[:, :-1], axis=1) - np.sum(~hit, axis=1)
    dev = np.sum(np.where(hit, dm / tol, 0), axis=1) / np.maximum(1, nm)
    scs = nm - 0.5 * (n - nm) - dev
    b = int(np.argmax(scs))
    s_, y0 = float(S[b]), float(Y0[b])

    def assign(s_, y0):
        pr = y0 + s_ * u
        dd = np.abs(pr[:, None] - ys[None, :]); t = tol_frac * s_
        cand = sorted((dd[i, k], i, k) for i in range(L) for k in range(n) if dd[i, k] <= t)
        ui, uk, m = set(), set(), {}
        for _d, i, k in cand:
            if i in ui or k in uk:
                continue
            ui.add(i); uk.add(k); m[i] = k
        out, last = {}, -1
        for i in sorted(m):
            if m[i] > last:
                out[i] = m[i]; last = m[i]
        return out
    m = assign(s_, y0)
    for _ in range(3):
        if len(m) < 3:
            return None
        li = np.array(sorted(m)); yy = ys[[m[i] for i in li]]
        A = np.vstack([u[li], np.ones(len(li))]).T
        (s2, y02), *_ = np.linalg.lstsq(A, yy, rcond=None)
        if s2 <= 0:
            break
        m2 = assign(float(s2), float(y02))
        if len(m2) < len(m):
            break
        m, s_, y0 = m2, float(s2), float(y02)
    if len(m) < 3:
        return None
    li = np.array(sorted(m)); yy = ys[[m[i] for i in li]]
    rmsf = float(np.sqrt(np.mean(((y0 + s_ * u[li] - yy) / s_) ** 2)))
    label_ladder.last_fit = (float(y0), float(s_), u)
    return (len(m) - 0.5 * (n - len(m)) - rmsf / tol_frac,
            {int(i): float(ys[k]) for i, k in m.items()}, rmsf)


def find_mw_ladders(img, sizes, max_ladders=2):
    """find_mw_ladders_in on the whole picture and on its gel (the area with the bands, a
    margin around it); the reading with the better ladder score is kept. Benchmarked on 16
    saved gels x 4 'raw' pictures each (turned, resized, on their surroundings; 64 pictures,
    Precision Plus), band sizes right / wrong: whole 961 / 89, gel 1066 / 48, the better of
    the two 1113 / 48."""
    a = np.asarray(img)
    best = find_mw_ladders_in(a, sizes, max_ladders)
    try:
        bx = _reg_band_box(a, pad=0.15)
    except Exception:
        bx = None
    if bx is not None and (bx[2] - bx[0]) * (bx[3] - bx[1]) < 0.85 * a.shape[0] * a.shape[1]:
        sub = find_mw_ladders_in(np.ascontiguousarray(a[bx[1]:bx[3], bx[0]:bx[2]]), sizes, max_ladders)
        for l in sub:
            l["x"] += bx[0]
            l["bands"] = [y + bx[1] for y in l["bands"]]
            l["mw"] = {k: y + bx[1] for k, y in l["mw"].items()}
            l["expected"] = {k: y + bx[1] for k, y in l["expected"].items()}
        def total(ls):
            return sum(l["score"] for l in ls) + (2.0 if len(ls) == 2 else 0.0)
        if total(sub) > total(best):
            best = sub
    return best


def find_mw_ladders_in(img, sizes, max_ladders=2):
    """The MW ladder lanes of a LEVEL picture with the size of each of their bands:
    [{"x", "bands", "mw": {size: y}, "score", "side"}] left to right (picture px). Every column
    of stacked bands is read as the ladder `sizes` (label_ladder); the best one is taken, and a
    second one far from it whose sizes lie at the same heights. Benchmarked on 16 saved gels
    (32 ladder lanes, Precision Plus): 267 of 280 band sizes right."""
    sizes = [float(v) for v in sizes]
    if len(sizes) < 3 or any(v <= 0 for v in sizes):
        return []
    cands, W, _H = ladder_candidates(img)
    scored = []
    for c in cands:
        r = label_ladder(c["bands"], sizes)
        if r is None:
            continue
        sc, m, rmsf = r
        y0, S, u = label_ladder.last_fit
        scored.append(dict(c, score=float(sc), idx=m, rms=rmsf, pred=[float(y0 + S * v) for v in u]))
    scored.sort(key=lambda c: -c["score"])
    chosen = []
    for c in scored:
        if c["score"] < 3:
            break
        if any(abs(c["x"] - o["x"]) < 0.25 * W for o in chosen):
            continue
        if chosen:
            o = chosen[0]
            com = [i for i in c["idx"] if i in o["idx"]]
            if len(com) < 3:
                continue
            d = np.array([c["idx"][i] - o["idx"][i] for i in com])
            if np.ptp(d) > 0.06 * (max(o["idx"].values()) - min(o["idx"].values())) + 6:
                continue
            if c["score"] < 0.5 * o["score"]:
                break
        chosen.append(c)
        if len(chosen) >= max_ladders:
            break
    chosen.sort(key=lambda c: c["x"])
    out = []
    for c in chosen:
        side = ("left" if c is chosen[0] else "right") if len(chosen) == 2 else ("left" if c["x"] < W / 2.0 else "right")
        out.append({"x": float(c["x"]), "bands": [float(y) for y in c["bands"]], "side": side,
                    "mw": {sizes[i]: float(y) for i, y in c["idx"].items()}, "score": c["score"],
                    # where every size should be (also the ones not found: a faint top band)
                    "expected": {sizes[i]: y for i, y in enumerate(c["pred"])}})
    return out


def register_mw_ladders(lad_a, lad_b, match_size=True, min_sizes=4):
    """Scale + shift putting the ladder sizes of A on B's (both level, find_mw_ladders):
    y_b = s * y_a + ty (the same kDa at the same height), x_b = s * x_a + tx (a left ladder on a
    left ladder). Least squares on the sizes both show, dropping sizes that do not fit (gels
    run differently). match_size=False: s = 1. Returns {"s", "tx", "ty", "matched", "pairs",
    "sizes", "rms"} or None."""
    def per_size(lads):
        d = {}
        for l in lads or []:
            for k, y in (l.get("mw") or {}).items():
                d.setdefault(float(k), []).append(float(y))
        return {k: float(np.mean(v)) for k, v in d.items()}
    A, B = per_size(lad_a), per_size(lad_b)
    com = sorted(set(A) & set(B), reverse=True)
    if len(com) < min_sizes:
        return None
    ya = np.array([A[k] for k in com]); yb = np.array([B[k] for k in com])
    keep = np.ones(len(com), bool)
    span = max(1e-9, float(np.ptp(yb)))
    for _ in range(len(com)):
        if match_size:
            Am = np.vstack([ya[keep], np.ones(keep.sum())]).T
            (s_, t_), *_ = np.linalg.lstsq(Am, yb[keep], rcond=None)
        else:
            s_, t_ = 1.0, float(np.median(yb[keep] - ya[keep]))
        r = np.abs(s_ * ya + t_ - yb)
        lim = max(0.02 * span, 3.0 * float(np.median(r[keep])) + 1e-9)
        worst = int(np.argmax(np.where(keep, r, -1)))
        if r[worst] <= lim or keep.sum() <= max(3, min_sizes - 1):
            break
        keep[worst] = False
    if not (0.2 <= s_ <= 5.0):
        return None
    # across: a left ladder on the left ladder (gels with different lane counts have their
    # ladders at different distances: one pair is put exactly on each other, not both halfway)
    tx = []
    for side in ("left", "right"):
        la = [l for l in lad_a or [] if l.get("side") == side]
        lb = [l for l in lad_b or [] if l.get("side") == side]
        if la and lb:
            tx.append(lb[0]["x"] - s_ * la[0]["x"])
            break
    if not tx and lad_a and lad_b:
        tx.append(lad_b[0]["x"] - s_ * lad_a[0]["x"])
    rr = (s_ * ya + t_ - yb)[keep]
    return {"s": float(s_), "tx": float(np.mean(tx)) if tx else 0.0, "ty": float(t_), "matched": int(keep.sum()),
            "pairs": [(float(a), float(b)) for a, b, k in zip(ya, yb, keep) if k],
            "sizes": [k for k, kk in zip(com, keep) if kk], "rms": float(np.sqrt(np.mean(rr ** 2)))}


def _match_ladder(ya, yb, tol, s_lo, s_hi, s_prior=None, good=0.8):
    """Scale + offset putting ladder bands `ya` onto `yb` (y_b = s*y_a + t): every pair of A
    bands against every pair of B bands proposes (s, t); scored by how many bands land on a
    band (one-to-one, within tol). Proposals nearest `s_prior` are tried first, and the search
    stops as soon as `good` (80 %) of the shorter ladder's bands match. Returns
    (n_matched, s, t, pairs) refined by least squares, or None."""
    ya = np.asarray(ya, float); yb = np.asarray(yb, float)
    if len(ya) < 3 or len(yb) < 3:
        return None
    need = max(3, int(np.ceil(good * min(len(ya), len(yb)))))

    def score(s_, t_):
        q = s_ * ya + t_
        d = np.abs(q[:, None] - yb[None, :])
        j = d.argmin(axis=1); dm = d[np.arange(len(ya)), j]
        used = {}
        for i in np.nonzero(dm <= tol)[0]:
            if j[i] not in used or dm[i] < dm[used[j[i]]]:
                used[j[i]] = i
        return [(ya[i], yb[k]) for k, i in used.items()]
    props = []
    for i in range(len(ya)):
        for j in range(i + 1, len(ya)):
            da = ya[j] - ya[i]
            if da < 2 * tol:
                continue
            for k in range(len(yb)):
                for l in range(k + 1, len(yb)):
                    s_ = (yb[l] - yb[k]) / da
                    if s_lo <= s_ <= s_hi:
                        props.append((s_, yb[k] - s_ * ya[i]))
    if not props:
        return None
    if s_prior:
        props.sort(key=lambda p: abs(np.log(p[0] / s_prior)))
    best = None
    for s_, t_ in props:
        pr = score(s_, t_)
        if len(pr) >= 3 and (best is None or len(pr) > len(best[0])):
            best = (pr, s_, t_)
            if len(pr) >= need:
                break
    if best is None:
        return None
    pr, s_, t_ = best
    for _ in range(2):                                # least squares on the matched bands
        A = np.array([[a, 1.0] for a, _b in pr]); bb = np.array([b for _a, b in pr])
        (s2, t2), *_ = np.linalg.lstsq(A, bb, rcond=None)
        pr2 = score(s2, t2)
        if len(pr2) < len(pr):
            break
        pr, s_, t_ = pr2, s2, t2
    return len(pr), float(s_), float(t_), pr


def register_ladders(lad_a, lad_b, tol_frac=0.008, size_b=None, s_range=(0.2, 5.0), good=0.8):
    """Scale + shift that put the ladder(s) of image A on those of image B (both level):
    y_b = s*y_a + ty, x_b = s*x_a + tx.
    One ladder is matched first (each A ladder against each B ladder, the best kept; a match of
    80 % of the bands is enough); a second ladder, when both images have one on the other side,
    is then matched at that size and refines the size and the shift. Works with a single
    ladder in either image.
    Returns {"s", "tx", "ty", "matched", "bands", "rms", "ladders_used", "pairs"} or None."""
    if not lad_a or not lad_b:
        return None
    hb = float(size_b) if size_b else float(max(max(l["bands"]) for l in lad_b))
    tol = max(2.0, tol_frac * hb)
    # both images show two ladders: the distance between them gives the size (within the
    # few % a blot shrinks or swells), which keeps a ladder from being read a band off
    s_x = None
    if len(lad_a) == 2 and len(lad_b) == 2 and lad_a[1]["x"] - lad_a[0]["x"] > 1:
        s_x = (lad_b[1]["x"] - lad_b[0]["x"]) / (lad_a[1]["x"] - lad_a[0]["x"])
    best = None
    for ia, la in enumerate(lad_a):
        for ib, lb in enumerate(lad_b):
            rs = [_match_ladder(la["bands"], lb["bands"], tol, s_range[0], s_range[1], good=good)]
            if s_x is not None:
                rs.append(_match_ladder(la["bands"], lb["bands"], tol, max(s_range[0], 0.85 * s_x),
                                        min(s_range[1], 1.15 * s_x), s_prior=s_x, good=good))
            for r in rs:
                if r is None:
                    continue
                frac = r[0] / float(min(len(la["bands"]), len(lb["bands"])))
                ok = frac >= 0.5
                # a left ladder on a left ladder, a size the ladder distance agrees with,
                # then the most bands
                same = la.get("side", "left") == lb.get("side", "left")
                in_win = s_x is None or 0.85 * s_x <= r[1] <= 1.15 * s_x
                key = (bool(ok and same), bool(ok and in_win), round(min(frac, good), 2), r[0])
                if best is None or key > best[0]:
                    best = (key, ia, ib, r)
    if best is None:
        return None
    _k, ia, ib, (n, s_, ty, pairs) = best
    used = [(ia, ib)]
    tx = float(lad_b[ib]["x"] - s_ * lad_a[ia]["x"])
    all_pairs = list(pairs)
    if len(lad_a) == 2 and len(lad_b) == 2 and ia == ib:     # then the next ladder
        ja = jb = 1 - ia
        r2 = _match_ladder(lad_a[ja]["bands"], lad_b[jb]["bands"], tol,
                           0.97 * s_, 1.03 * s_, s_prior=s_, good=good)
        if r2 is not None and r2[0] >= 3:
            pp = all_pairs + list(r2[3])
            A = np.array([[a, 1.0] for a, _b in pp]); bb = np.array([b for _a, b in pp])
            (s2, ty2), *_ = np.linalg.lstsq(A, bb, rcond=None)
            rr = np.array([s2 * a + ty2 - b for a, b in pp])
            if float(np.sqrt(np.mean(rr ** 2))) <= 1.5 * tol:   # the two ladders agree
                used.append((ja, jb))
                all_pairs, s_, ty = pp, float(s2), float(ty2)
                tx = float(np.mean([lad_b[j]["x"] - s_ * lad_a[i]["x"] for i, j in used]))
    res = [s_ * a + ty - b for a, b in all_pairs]
    return {"s": float(s_), "tx": tx, "ty": float(ty), "matched": len(all_pairs),
            "bands": int(sum(len(lad_a[i]["bands"]) for i, _j in used)),
            "rms": float(np.sqrt(np.mean(np.square(res)))) if res else 0.0,
            "ladders_used": [[int(i), int(j)] for i, j in used],
            "pairs": [(float(a), float(b)) for a, b in all_pairs]}


def _band_ridges(img, scale, is_signal=False):
    """Band ridges of a level image at `scale` (bands high, edges and slow background low)."""
    import cv2
    from scipy.ndimage import gaussian_filter
    sig = img if is_signal else _tilt_band_signal(np.asarray(img, dtype=np.float32))
    g = cv2.resize(sig, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else sig
    sg = max(1.0, 0.004 * g.shape[0])
    r = -gaussian_filter(g, sigma=(sg, 1.5 * sg), order=(2, 0))
    r[r < 0] = 0
    p = float(np.percentile(r, 99.8)) or 1.0
    return np.clip(r / p, 0, 1).astype(np.float32)


def _refine_turn(la, lb, S, P, max_deg=3.0, step=0.25):
    """Small turn (deg, about point P of level image B) that best overlaps the band ridges of
    level image A (mapped by S) with B's. Returns (deg or 0.0, correlation gain)."""
    import cv2
    k = min(1.0, 700.0 / max(lb.shape[:2]))
    ka = min(1.0, 700.0 / max(la.shape[:2]))
    RB = _band_ridges(lb, k); RA = _band_ridges(la, ka)
    H, W = RB.shape
    Kb = np.diag([k, k, 1.0]); Ka_inv = np.diag([1.0 / ka, 1.0 / ka, 1.0])

    def ncc(d):
        c, s_ = np.cos(np.radians(d)), np.sin(np.radians(d))
        Rp = np.array([[c, -s_, P[0] - c * P[0] + s_ * P[1]], [s_, c, P[1] - s_ * P[0] - c * P[1]], [0, 0, 1.0]])
        M = (Kb @ Rp @ S @ Ka_inv)[:2].astype(np.float32)
        wa = cv2.warpAffine(RA, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=-1.0)
        m = wa >= 0
        if m.sum() < 0.03 * W * H:
            return -1.0
        a_, b_ = wa[m] - wa[m].mean(), RB[m] - RB[m].mean()
        den = float(np.sqrt((a_ * a_).sum() * (b_ * b_).sum()))
        return float((a_ * b_).sum() / den) if den > 0 else -1.0
    ds = np.arange(-max_deg, max_deg + 1e-9, step)
    cs = np.array([ncc(d) for d in ds])
    c0 = ncc(0.0); i = int(np.argmax(cs))
    # a clear peak inside the range (a best value at the range end is no answer)
    if 0 < i < len(ds) - 1 and cs[i] > c0 + 0.08 and cs[i] > 1.2 * max(c0, 1e-6):
        return float(ds[i]), round(float(cs[i] - c0), 3)
    return 0.0, round(float(cs[i] - c0), 3)


# ============================================================================ Auto Overlap
# v9.9.7: Auto Overlap registers the IMAGES, not only their ladders. Each picture is turned
# into a polarity-free structure image (gradient magnitude of the normalised, smoothed
# picture), sizes and turns are searched by template matching at low resolution, and the best
# candidates (plus the ladder match of v9.9.6) are refined by maximising the normalised
# correlation of the structure images. Candidates are ranked by how unlikely their match is by
# chance (Fisher z of the correlation x sqrt(effective pixel count)), so a small piece matching
# texture never beats the whole gel. Benchmark (14 real gels x 7 known shifts / turns / sizes /
# contrasts / inversions / crops / noise): 98 of 98 within 4 px (v9.9.6: 26 of 98).

def _reg_gray(img):
    """Grey picture 0..1 for registration: the stain chroma for a colour photo / scan of a
    stained gel (judged on a smoothed copy, so pixel noise is not taken for colour), else the
    mean of the channels; stretched between the 0.5 / 99.5 percentiles."""
    import cv2
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., :3]
        k = min(1.0, 500.0 / max(a.shape[:2]))
        sm = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else a
        sm = cv2.GaussianBlur(np.ascontiguousarray(sm), (0, 0), 1.0)
        g = (a.max(axis=2) - a.min(axis=2)) if _stained_color(sm) else a.mean(axis=2)
    else:
        g = a
    lo, hi = np.percentile(g, [0.5, 99.5])
    return np.clip((g - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


class _RegImage:
    """A picture and its structure images at the scales asked for (cached)."""

    def __init__(self, img):
        self.shape = np.asarray(img).shape[:2]
        self.g = _reg_gray(img)
        self._f = {}

    def feature(self, k):
        """Structure image at scale k: gradient magnitude of the smoothed picture, less the
        noise floor of the flat background; polarity and contrast free. 0..1."""
        import cv2
        k = float(min(1.0, k))
        key = round(k, 4)
        if key not in self._f:
            g = self.g
            if k < 1:
                g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            g = cv2.GaussianBlur(g, (0, 0), 1.2)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            m = np.sqrt(gx * gx + gy * gy)
            m = np.clip(m - 2.0 * float(np.median(m)), 0, None)
            p = float(np.percentile(m, 99.5)) or 1.0
            self._f[key] = np.clip(m / p, 0, 1).astype(np.float32)
        return self._f[key]


def _reg_sim(s, deg, tx, ty):
    c, sn = s * np.cos(np.radians(deg)), s * np.sin(np.radians(deg))
    return np.array([[c, -sn, tx], [sn, c, ty], [0, 0, 1.0]])


def _reg_signif(ncc, area, corr=9.0):
    """Fisher z of a correlation times sqrt(effective number of independent pixels)."""
    n = max(4.0, float(area) / corr)
    return float(np.arctanh(np.clip(ncc, -0.999, 0.999)) * np.sqrt(n - 3.0))


def _reg_ncc(FA, FB, M):
    """Correlation of structure image FA (mapped by M into FB's pixels) with FB over A's
    footprint; the part of A that falls outside B's frame counts against B = 0.
    Returns (ncc, pixels of the footprint inside B)."""
    import cv2
    H, W = FB.shape
    M2 = M[:2].astype(np.float32)
    wa = cv2.warpAffine(FA, M2, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(np.ones_like(FA), M2, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    det = abs(float(np.linalg.det(M[:2, :2])))
    areaA = det * FA.shape[0] * FA.shape[1]
    n_in = int(m.sum())
    if n_in < 0.05 * areaA or n_in < 50:
        return -1.0, n_in
    a = wa[m]; b = FB[m]
    sa_out = max(0.0, float(FA.sum()) * det - float(a.sum()))
    ea_out = max(0.0, float((FA * FA).sum()) * det - float((a * a).sum()))
    N = n_in + max(0.0, areaA - n_in)
    Sa = float(a.sum()) + sa_out; Sb = float(b.sum())
    Saa = float((a * a).sum()) + ea_out; Sbb = float((b * b).sum()); Sab = float((a * b).sum())
    cov = Sab - Sa * Sb / N; va = Saa - Sa * Sa / N; vb = Sbb - Sb * Sb / N
    return float(cov / np.sqrt(max(va, 1e-12) * max(vb, 1e-12))), n_in


def _reg_scales(RA, RB, M, work):
    hB, wB = RB.shape; hA, wA = RA.shape
    kB = min(1.0, work / max(hB, wB))
    kA = min(1.0, work / max(hA, wA) * max(0.3, float(np.hypot(M[0, 0], M[1, 0]))))
    return kA, kB


def _reg_score(RA, RB, M, work=300):
    """(ncc, significance) of the full-pixel transform M (A px -> B px)."""
    kA, kB = _reg_scales(RA, RB, M, work)
    Mf = np.diag([kB, kB, 1.0]) @ M @ np.diag([1 / kA, 1 / kA, 1.0])
    ncc, n_in = _reg_ncc(RA.feature(kA), RB.feature(kB), Mf)
    return ncc, _reg_signif(ncc, n_in)


def _reg_refine(RA, RB, M, work):
    """Local search (Powell, bounded) of scale, turn and shift maximising the correlation.
    Returns (M, ncc); M is kept when the search does not improve it."""
    from scipy.optimize import minimize
    kA, kB = _reg_scales(RA, RB, M, work)
    FA, FB = RA.feature(kA), RB.feature(kB)
    hA, wA = RA.shape
    Sa_i = np.diag([1 / kA, 1 / kA, 1.0]); Sb = np.diag([kB, kB, 1.0])
    cA = np.array([[1, 0, wA / 2.0], [0, 1, hA / 2.0], [0, 0, 1.0]]); cAi = np.linalg.inv(cA)
    M0 = M @ cA
    p0 = np.array([np.log(np.hypot(M0[0, 0], M0[1, 0])), np.degrees(np.arctan2(M0[1, 0], M0[0, 0])),
                   M0[0, 2], M0[1, 2]])
    step = np.array([0.02, 0.5, 2.0 / kB, 2.0 / kB])
    build = lambda p: _reg_sim(np.exp(p[0]), p[1], p[2], p[3]) @ cAi
    f = lambda q: -_reg_ncc(FA, FB, Sb @ build(p0 + q * step) @ Sa_i)[0]
    f0 = f(np.zeros(4))
    try:
        r = minimize(f, np.zeros(4), method="Powell", bounds=[(-6, 6)] * 4,
                     options={"xtol": 0.05, "ftol": 1e-4, "maxfev": 300})
    except Exception:
        return M, -f0
    if not np.isfinite(r.fun) or r.fun > f0:
        return M, -f0
    return build(p0 + r.x * step), -float(r.fun)


def _reg_candidates(RA, RB, turns=(0.0,), work=180, n_keep=6):
    """Coarse search: every size (5 % steps, the placed picture between 12 % and 3x the
    reference) and the given turns, each placed by template matching of the structure
    images. Returns up to n_keep distinct (significance, 3x3 A px -> B px)."""
    import cv2
    hA, wA = RA.shape; hB, wB = RB.shape
    kB = min(1.0, work / max(hB, wB)); FB = RB.feature(kB)
    kA0 = min(1.0, 2.0 * work / max(hA, wA)); FA0 = RA.feature(kA0)
    hb, wb = FB.shape
    lo = max(0.05, 0.12 * max(hB, wB) / max(hA, wA)); hi = min(20.0, 3.0 * max(hB, wB) / max(hA, wA))
    ss = np.exp(np.arange(np.log(lo), np.log(hi) + 1e-9, np.log(1.05)))
    cands = []
    for th in sorted(set(round(float(t), 2) for t in turns)):
        for s in ss:
            k = s * kB / kA0                                  # FA0 px -> FB px
            if wA * kA0 * k < 8 or hA * kA0 * k < 8:
                continue
            R = _reg_sim(k, th, 0, 0)
            cs = R[:2, :2] @ np.array([[0, wA * kA0, wA * kA0, 0], [0, 0, hA * kA0, hA * kA0]])
            R[:2, 2] = -cs.min(axis=1)
            bw = int(np.ceil(np.ptp(cs[0]))) + 1; bh = int(np.ceil(np.ptp(cs[1]))) + 1
            if bw > 3 * wb + 10 or bh > 3 * hb + 10:
                continue
            T = cv2.warpAffine(FA0, R[:2].astype(np.float32), (bw, bh),
                               flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=0)
            if float(T.std()) < 1e-6:
                continue
            P = cv2.copyMakeBorder(FB, bh, bh, bw, bw, cv2.BORDER_CONSTANT, value=0)
            res = cv2.matchTemplate(P, T, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _l, loc = cv2.minMaxLoc(res)
            x0, y0 = loc[0] - bw, loc[1] - bh                  # template corner in FB px
            ox = max(0, min(wb, x0 + bw) - max(0, x0)); oy = max(0, min(hb, y0 + bh) - max(0, y0))
            z = _reg_signif(mx, float(ox * oy) * float((T > 0).mean()))
            M = R.copy(); M[0, 2] += x0; M[1, 2] += y0
            cands.append((z, s, th, M))
    cands.sort(key=lambda c: -c[0])
    top = []
    for c in cands:
        if all(abs(np.log(c[1] / t[1])) > 0.04 or abs(c[2] - t[2]) > 1
               or np.hypot(*(c[3][:2, 2] - t[3][:2, 2])) > 4 for t in top):
            top.append(c)
        if len(top) >= n_keep:
            break
    Sa = np.diag([kA0, kA0, 1.0]); Sbi = np.diag([1 / kB, 1 / kB, 1.0])
    return [(c[0], Sbi @ c[3] @ Sa) for c in top]


def _orient(a, k, flip):
    """Picture `a` turned k quarter turns clockwise, mirrored left-right first when flip;
    returns (array, 3x3 matrix a px -> oriented px)."""
    h, w = np.asarray(a).shape[:2]
    O = np.eye(3)
    out = np.asarray(a)
    if flip:
        out = out[:, ::-1]
        O = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1.0]]) @ O
    for _ in range(k):
        hh, ww = out.shape[:2]
        out = np.rot90(out, -1)                       # clockwise
        O = np.array([[0, -1, hh], [1, 0, 0], [0, 0, 1.0]]) @ O
    return np.ascontiguousarray(out), O


def _reg_band_box(img, pad=0.3):
    """(x0, y0, x1, y1): the area of the picture that holds its bands, with a margin (30 % of
    the band area each side), or None. Used to match two pictures on their gels when the
    rest of the pictures (a scanner bed, a bench, a light box) differs."""
    try:
        sig = _tilt_band_signal(img)
        H0, W0 = sig.shape
        k0 = min(1.0, 1000.0 / max(H0, W0))
        _R, C = _band_components(sig, k0, 0.5)
        if len(C) < 3:
            return None
        xa = np.percentile(C[:, 0] - C[:, 2] / 2, 2) / k0
        xb = np.percentile(C[:, 0] + C[:, 2] / 2, 98) / k0
        ya, yb = np.percentile(C[:, 1], 2) / k0, np.percentile(C[:, 1], 98) / k0
        mx = pad * (xb - xa) + 10
        my = pad * (yb - ya) + 0.1 * (xb - xa) + 10
        b = (int(max(0, xa - mx)), int(max(0, ya - my)), int(min(W0, xb + mx)), int(min(H0, yb + my)))
        if b[2] - b[0] < 40 or b[3] - b[1] < 40:
            return None
        return b
    except Exception:
        return None


def register_images(img_a, img_b, extra=(), turns=None, orientations=True, weak=0.5, crop_below=0.6):
    """_register_oriented on the whole pictures; when that match is not clear (correlation <
    `crop_below`) both pictures are also matched on their band areas only (_reg_band_box), in
    every orientation, and the two answers are compared on the band areas: the one that
    matches the gels better is kept (its correlation is the band-area one)."""
    r = _register_oriented(img_a, img_b, extra=extra, turns=turns, orientations=orientations, weak=weak)
    if r is not None and r["ncc"] >= crop_below:
        return r
    a = np.asarray(img_a); b = np.asarray(img_b)
    ba, bb = _reg_band_box(a), _reg_band_box(b)
    if ba is None or bb is None:
        return r
    areaA = (ba[2] - ba[0]) * (ba[3] - ba[1]) / float(a.shape[0] * a.shape[1])
    areaB = (bb[2] - bb[0]) * (bb[3] - bb[1]) / float(b.shape[0] * b.shape[1])
    if areaA > 0.8 and areaB > 0.8:
        return r                                   # the bands fill both pictures already
    Ac = np.ascontiguousarray(a[ba[1]:ba[3], ba[0]:ba[2]])
    Bc = np.ascontiguousarray(b[bb[1]:bb[3], bb[0]:bb[2]])
    Ta = np.array([[1, 0, -ba[0]], [0, 1, -ba[1]], [0, 0, 1.0]])
    Tb = np.array([[1, 0, -bb[0]], [0, 1, -bb[1]], [0, 0, 1.0]])
    try:
        rc = _register_oriented(Ac, Bc, turns=turns, orientations=orientations, weak=1.01)
    except Exception:
        rc = None
    if rc is None:
        return r
    RAc, RBc = _RegImage(Ac), _RegImage(Bc)
    z_c = _reg_score(RAc, RBc, rc["matrix"], 300)[1]
    if r is not None:
        n_w, z_w = _reg_score(RAc, RBc, Tb @ r["matrix"] @ np.linalg.inv(Ta), 300)
        if z_w >= z_c:
            return r
    out = dict(rc)
    out["matrix"] = np.linalg.inv(Tb) @ rc["matrix"] @ Ta
    out["region"] = "bands"
    return out


def _register_oriented(img_a, img_b, extra=(), turns=None, orientations=True, weak=0.5):
    """register_images_upright; when that match is not strong (correlation < `weak`) the
    placed picture is also screened turned by quarter turns and mirrored (a scanner or camera
    picture taken sideways or from the back). An orientation is taken only when it is clearly
    better, both in the quick search (>= 15 %) and after refining (>= 20 %)."""
    r = register_images_upright(img_a, img_b, extra=extra, turns=turns)
    if not orientations or (r is not None and r["ncc"] >= weak):
        return r
    RB = _RegImage(img_b)
    def coarse(a):
        c = _reg_candidates(_RegImage(a), RB, (0.0,), n_keep=1)
        return c[0][0] if c else -1e9
    z0 = coarse(img_a)
    best = None
    for flip in (False, True):
        for k in range(4):
            if not flip and k == 0:
                continue
            A2, O = _orient(img_a, k, flip)
            z = coarse(A2)
            if best is None or z > best[0]:
                best = (z, k, flip, A2, O)
    if best is None or best[0] < 1.15 * max(z0, 1e-6):
        return r
    z, k, flip, A2, O = best
    r2 = register_images_upright(A2, img_b, turns=turns)
    if r2 is None or (r is not None and r2["significance"] < 1.2 * r["significance"]):
        return r
    r2["matrix"] = r2["matrix"] @ O
    r2["orientation"] = {"quarter_turns": int(k), "mirrored": bool(flip)}
    return r2


def register_images_upright(img_a, img_b, extra=(), turns=None):
    """Similarity (3x3, A px -> B px) that lays picture A on picture B, from the pictures
    themselves (any polarity, contrast, colour, size, turn up to ~6 degrees, A may be a part
    of B or B a part of A). `extra`: further candidate matrices (e.g. from the ladders).
    Returns {"matrix", "ncc", "significance", "candidate"} ('search' or the index in extra)."""
    RA, RB = _RegImage(img_a), _RegImage(img_b)
    if turns is None:
        turns = (0.0, -2.5, 2.5)
    cands = [(z, M, "search") for z, M in _reg_candidates(RA, RB, turns)]
    for i, M in enumerate(extra or ()):
        if M is not None:
            cands.append((0.0, np.asarray(M, dtype=np.float64), i))
    if not cands:
        return None
    ref1 = []
    for _z, M, tag in cands:
        M1, _n = _reg_refine(RA, RB, M, 300)
        ref1.append((_reg_score(RA, RB, M1, 300)[1], M1, tag))
    ref1.sort(key=lambda t: -t[0])
    out = []
    for _z, M1, tag in ref1[:2]:
        M2, _n = _reg_refine(RA, RB, M1, 700)
        n2, z2 = _reg_score(RA, RB, M2, 300)
        out.append((z2, M2, n2, tag))
    out.sort(key=lambda t: -t[0])
    z, M, n, tag = out[0]
    return {"matrix": M, "ncc": float(n), "significance": float(z), "candidate": tag}


def overlap_transform(img_a, img_b):
    """Auto Overlap: the similarity transform that lays image A (a placed gel / blot / photo)
    on image B (the image underneath).
      1. both are levelled with estimate_rotation; the difference of the two tilts is one of
         the turns tried;
      2. the v9.9.6 ladder match (_overlap_by_ladders) gives one more candidate;
      3. register_images searches sizes and turns, refines every candidate on the pictures
         themselves and keeps the best.
    Returns {"matrix" (3x3 A px -> B px), "scale", "rotation_deg" (+ = clockwise),
    "tilt_a", "tilt_b", "method", "ncc", "confidence" ('high'/'medium'/'low'),
    "match" (the ladder match, or None), "ladders_a", "ladders_b"} or {"error": ...}."""
    # everything is measured on copies of at most 1600 px (the search itself works at
    # <= 700 px), so a 600 dpi scan is as quick as a screen-sized image; the matrix is
    # scaled back to the full pictures at the end. Ladder positions are in the small copies.
    import cv2
    def _small(img):
        a = np.asarray(img)
        k = min(1.0, 1600.0 / max(a.shape[:2]))
        if k >= 1.0:
            return a, 1.0
        a32 = a.astype(np.float32) if a.dtype != np.float32 else a
        return cv2.resize(a32, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k
    sa, ka = _small(img_a)
    sb, kb = _small(img_b)
    Ka = np.diag([ka, ka, 1.0]); Kb = np.diag([kb, kb, 1.0])
    try:
        ta = float(estimate_rotation(sa)["angle_deg"])
        tb = float(estimate_rotation(sb)["angle_deg"])
    except Exception:
        ta = tb = 0.0
    lad = None
    try:
        lad = _overlap_by_ladders(sa, sb, ta, tb)
    except Exception:
        lad = None
    extra = [np.asarray(lad["matrix"], dtype=np.float64)] if lad and "matrix" in lad else []
    turns = (0.0, -2.5, 2.5, tb - ta) if abs(tb - ta) < 8 else (0.0, -2.5, 2.5)
    r = register_images(sa, sb, extra=extra, turns=turns)
    if r is None:
        return {"error": "the images could not be matched", "tilt_a": ta, "tilt_b": tb}
    Mt = np.linalg.inv(Kb) @ r["matrix"] @ Ka
    n = r["ncc"]
    conf = "high" if n >= 0.5 else ("medium" if n >= 0.25 else "low")
    if r.get("orientation"):
        # turned by quarter turns / mirrored: the layer controls cannot show a mirror, so
        # report it; the matrix keeps the whole mapping
        conf = conf if conf != "high" else "medium"
    return {"matrix": Mt, "scale": float(np.sqrt(abs(np.linalg.det(Mt[:2, :2])))),
            "rotation_deg": float(np.degrees(np.arctan2(Mt[1, 0], Mt[0, 0]))),
            "orientation": r.get("orientation"),
            "tilt_a": ta, "tilt_b": tb, "ncc": n, "confidence": conf,
            "method": "ladders" if r["candidate"] == 0 else "images",
            "match": (lad or {}).get("match"),
            # the MW-ladder answer on its own (different gels share only their ladders)
            "ladder_matrix": (np.linalg.inv(Kb) @ np.asarray(lad["matrix"], dtype=np.float64) @ Ka)
            if lad and "matrix" in lad else None,
            "ladders_a": (lad or {}).get("ladders_a") or [], "ladders_b": (lad or {}).get("ladders_b") or []}


def overlap_ladder_first(img_a, img_b, min_bands=5, sizes=None):
    """Multi-Image Overlay's Auto Overlap: the MW markers first. The ladders of both pictures
    are matched (_overlap_by_ladders); with at least `min_bands` matched bands that answer is
    used -- refined on the pictures when they are the same gel or blot (correlation >= 0.5
    after refining), as it is for different gels, which share only their ladders. Without
    such a ladder match the whole-picture search of overlap_transform is run.
    Returns overlap_transform's dict, plus "bands" (matched ladder bands) and "method"
    'ladders' / 'ladders+pictures' / 'images'."""
    import cv2
    def _small(img):
        a = np.asarray(img)
        k = min(1.0, 1600.0 / max(a.shape[:2]))
        if k >= 1.0:
            return a, 1.0
        a32 = a.astype(np.float32) if a.dtype != np.float32 else a
        return cv2.resize(a32, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k
    sa, ka = _small(img_a)
    sb, kb = _small(img_b)
    Ka = np.diag([ka, ka, 1.0]); Kb = np.diag([kb, kb, 1.0])
    try:
        ta = float(estimate_rotation(sa)["angle_deg"])
        tb = float(estimate_rotation(sb)["angle_deg"])
    except Exception:
        ta = tb = 0.0
    try:
        lad = _overlap_by_ladders(sa, sb, ta, tb, sizes=sizes)
    except Exception:
        lad = None
    reg = (lad or {}).get("match") or {}
    nb = int(reg.get("matched", 0) or 0)
    if lad and "matrix" in lad and nb >= min_bands:
        RA, RB = _RegImage(sa), _RegImage(sb)
        M0 = np.asarray(lad["matrix"], dtype=np.float64)
        try:
            M1, _n = _reg_refine(RA, RB, M0, 300)
            M2, _n = _reg_refine(RA, RB, M1, 700)
            n2 = float(_reg_score(RA, RB, M2, 300)[0])
        except Exception:
            M2, n2 = M0, 0.0
        if n2 >= 0.5:
            Ms, method = M2, "ladders+pictures"
        else:
            Ms, method = M0, "ladders"
            try:
                n2 = float(_reg_score(RA, RB, M0, 300)[0])
            except Exception:
                pass
        Mt = np.linalg.inv(Kb) @ Ms @ Ka
        return {"matrix": Mt, "scale": float(np.sqrt(abs(np.linalg.det(Mt[:2, :2])))),
                "rotation_deg": float(np.degrees(np.arctan2(Mt[1, 0], Mt[0, 0]))),
                "orientation": None, "tilt_a": ta, "tilt_b": tb, "ncc": n2,
                "confidence": "high" if nb >= 6 else "medium", "method": method, "bands": nb,
                "match": reg, "ladder_matrix": np.linalg.inv(Kb) @ M0 @ Ka}
    r = overlap_transform(img_a, img_b)
    if isinstance(r, dict):
        r["bands"] = nb
        if r.get("method") != "ladders":
            r["method"] = "images"
    return r


def _overlap_by_ladders(img_a, img_b, ta=None, tb=None, sizes=None):
    """Ladder candidate of Auto Overlap (v9.9.6 method): the similarity transform that lays image A (a placed gel/blot/photo) on
    image B (the image underneath) so their ladders coincide.
      1. both images are levelled with estimate_rotation (the band-based tilt);
      2. the ladders of each are found (find_ladders) and A's ladder is matched to B's in
         size and position (register_ladders);
      3. the result is composed back: A px -> B px = rot_b^-1 . (scale, shift) . rot_a.
    Returns {"matrix" (3x3 A px -> B px), "scale", "rotation_deg" (+ = clockwise, the
    Rotation slider's convention), "tilt_a", "tilt_b", "match": register_ladders(...)} or None."""
    if ta is None:
        ta = float(estimate_rotation(img_a)["angle_deg"])
    if tb is None:
        tb = float(estimate_rotation(img_b)["angle_deg"])
    la_img, Ma = _rotate_keep(img_a, ta)
    lb_img, Mb = _rotate_keep(img_b, tb)
    reg = None
    if sizes:
        # the ladder sizes first: the same kDa on the same kDa (works for different gels)
        try:
            ma, mb = find_mw_ladders(la_img, sizes), find_mw_ladders(lb_img, sizes)
            reg = register_mw_ladders(ma, mb)
            if reg is not None:
                lad_a, lad_b = ma, mb
                reg["ladders_used"] = [[i, i] for i in range(min(len(ma), len(mb)))]
                reg["by_size"] = True
        except Exception:
            reg = None
    if reg is None:
        lad_a, lad_b = find_ladders(la_img), find_ladders(lb_img)
        reg = register_ladders(lad_a, lad_b, size_b=lb_img.shape[0])
    if reg is None:
        return {"error": "ladders not matched", "tilt_a": ta, "tilt_b": tb,
                "ladders_a": len(lad_a), "ladders_b": len(lad_b)}
    S = np.array([[reg["s"], 0, reg["tx"]], [0, reg["s"], reg["ty"]], [0, 0, 1.0]])
    reg["turn_refined_deg"] = 0.0
    if len(reg.get("ladders_used") or []) == 1:
        # one ladder fixes size and place but hardly the turn: refine it (about that ladder)
        # from how well all the bands overlap, kept only when clearly better
        try:
            ib = reg["ladders_used"][0][1]
            P = (float(lad_b[ib]["x"]), float(np.mean([b_ for _a, b_ in reg["pairs"]])))
            d, gain = _refine_turn(la_img, lb_img, S, P)
            if d:
                c, s_ = np.cos(np.radians(d)), np.sin(np.radians(d))
                Rp = np.array([[c, -s_, P[0] - c * P[0] + s_ * P[1]],
                               [s_, c, P[1] - s_ * P[0] - c * P[1]], [0, 0, 1.0]])
                S = Rp @ S
                reg["turn_refined_deg"] = float(d)
            reg["turn_refine_gain"] = gain
        except Exception:
            pass
    Mt = np.linalg.inv(Mb) @ S @ Ma
    return {"matrix": Mt, "scale": float(np.hypot(Mt[0, 0], Mt[1, 0])),
            "rotation_deg": float(np.degrees(np.arctan2(Mt[1, 0], Mt[0, 0]))),
            "tilt_a": ta, "tilt_b": tb, "ladders_a": lad_a, "ladders_b": lad_b, "match": reg}


def robust_noise_sigma(profile):
    """Noise sigma of a 1-D trace from the MAD of its first differences (robust to bands)."""
    p = np.asarray(profile, dtype=float)
    if p.size < 4:
        return 1e-9
    d = np.diff(p)
    mad = np.median(np.abs(d - np.median(d)))
    s = 1.4826 * mad / np.sqrt(2.0)
    if not np.isfinite(s) or s <= 0:
        s = max(1e-9, 1e-4 * float(np.ptp(p)))
    return float(s)


def background_sigma(net):
    """Robust spread of a baseline-subtracted trace: MAD about the median, which ignores the
    (sparse) bands and measures the background's own ripple/wander."""
    n = np.asarray(net, dtype=float)
    if n.size < 4:
        return 1e-9
    med = np.median(n)
    s = 1.4826 * np.median(np.abs(n - med))
    return float(s) if np.isfinite(s) and s > 0 else 1e-9


def baseline(profile, size):
    """Smooth background under a 1-D trace: grey opening (removes peaks narrower than
    `size`) then a light Gaussian, never above the trace."""
    p = np.asarray(profile, dtype=float)
    if p.size < 3:
        return np.zeros_like(p)
    size = int(max(3, min(size, p.size)))
    bg = grey_opening(p, size=size)
    bg = gaussian_filter1d(bg, sigma=max(1.0, size / 4.0))
    return np.minimum(bg, p)


def content_box(shape, margins):
    """(x0, y0, x1, y1) of the content inside transparent padding margins (l, r, t, b)."""
    H, W = shape[:2]
    l, r, t, b = (int(max(0, m)) for m in margins)
    x0, x1 = min(l, W - 1), max(min(l, W - 1) + 1, W - r)
    y0, y1 = min(t, H - 1), max(min(t, H - 1) + 1, H - b)
    return int(x0), int(y0), int(x1), int(y1)


# ============================================================================ polarity
def band_polarity(gray, max_val=None):
    """Decide whether bands are DARK on a light background or LIGHT on a dark background.

    Returns dict(polarity='dark_bands'|'light_bands'|'ambiguous', background_level 0..1,
    confidence 0..1, reason). The densitometry engine expects DARK bands on a LIGHT
    background (white lanes, black bands); 'light_bands' therefore means "invert first"."""
    g = np.asarray(gray, dtype=float)
    if g.size == 0:
        return {"polarity": "ambiguous", "confidence": 0.0, "background_level": None,
                "reason": "empty image"}
    if g.size > 4_000_000:                       # subsample big images (speed only)
        step = int(np.ceil(np.sqrt(g.size / 4_000_000)))
        g = g[::step, ::step]
    lo, hi = np.percentile(g, [0.5, 99.5])
    if hi - lo < 1e-9:
        return {"polarity": "ambiguous", "confidence": 0.0, "background_level": None,
                "reason": "image is flat"}
    n = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
    bg = float(np.median(n))
    p2, p98 = np.percentile(n, [2, 98])
    dark_tail = max(1e-6, bg - p2)       # how far the darkest features stand out
    bright_tail = max(1e-6, p98 - bg)    # how far the brightest features stand out
    ratio = bright_tail / dark_tail
    if ratio > 1.25 and bg < 0.55:
        pol, conf = "light_bands", min(1.0, (ratio - 1.0) / 2.0 + (0.55 - bg))
        why = "background is dark (%.2f) and the bright features stand out most" % bg
    elif ratio < 0.8 and bg > 0.45:
        pol, conf = "dark_bands", min(1.0, (1.0 / ratio - 1.0) / 2.0 + (bg - 0.45))
        why = "background is light (%.2f) and the dark features stand out most" % bg
    elif bg <= 0.35:
        pol, conf, why = "light_bands", 0.4, "background is dark (%.2f)" % bg
    elif bg >= 0.65:
        pol, conf, why = "dark_bands", 0.4, "background is light (%.2f)" % bg
    else:
        pol, conf, why = "ambiguous", 0.0, "background mid-grey (%.2f), no clear tail" % bg
    res = {"polarity": pol, "confidence": round(float(conf), 2),
           "background_level": round(bg, 3), "reason": why}
    if pol == "light_bands":
        # v9.9.7.1: a bright gel / membrane photographed on a dark surround (a colorimetric
        # blot on the imager tray, the black area outside it) reads 'light' as a whole: the
        # surround is the most common level and the bright membrane stands out. Its bands
        # are judged inside the membrane itself.
        try:
            inner = _polarity_inside_body(g)
            if inner is not None and inner["polarity"] == "dark_bands" and inner["confidence"] >= 0.6:
                res = dict(inner, reason="inside the gel/membrane: " + inner["reason"]
                           + " (the dark area around it is not the background)")
        except Exception:
            pass
    return res


def _polarity_inside_body(g):
    """band_polarity of the gel / membrane alone when it sits on a clearly DARKER surround
    (find_gel_body), or None. The body is shrunk by 8 % so its edges are left out."""
    body = find_gel_body(g)
    if body is None or body.get("fill", 0) < 0.8:
        return None
    H, W = g.shape
    x, y, w, h = body["x"], body["y"], body["width"], body["height"]
    mx_, my_ = int(0.08 * w), int(0.08 * h)
    x0, x1 = max(0, x + mx_), min(W, x + w - mx_)
    y0, y1 = max(0, y + my_), min(H, y + h - my_)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    inside = g[y0:y1, x0:x1]
    mask = np.ones(g.shape, bool); mask[y:y + h, x:x + w] = False
    outside = g[mask]
    if outside.size < 100:
        return None
    lo, hi = np.percentile(g, [0.5, 99.5])
    rng = max(1e-9, hi - lo)
    # the surround must be much darker than the body's own background
    if (float(np.median(inside)) - float(np.median(outside))) / rng < 0.35:
        return None
    r = band_polarity_plain(inside)
    return r


def band_polarity_plain(gray):
    """band_polarity without the gel-on-a-dark-surround check (used inside the gel)."""
    g = np.asarray(gray, dtype=float)
    lo, hi = np.percentile(g, [0.5, 99.5])
    if hi - lo < 1e-9:
        return {"polarity": "ambiguous", "confidence": 0.0, "background_level": None, "reason": "flat"}
    n = np.clip((g - lo) / (hi - lo), 0.0, 1.0)
    bg = float(np.median(n))
    p2, p98 = np.percentile(n, [2, 98])
    ratio = max(1e-6, p98 - bg) / max(1e-6, bg - p2)
    if ratio > 1.25 and bg < 0.55:
        return {"polarity": "light_bands", "confidence": round(min(1.0, (ratio - 1.0) / 2.0 + (0.55 - bg)), 2),
                "background_level": round(bg, 3), "reason": "background is dark (%.2f)" % bg}
    if ratio < 0.8 and bg > 0.45:
        return {"polarity": "dark_bands", "confidence": round(min(1.0, (1.0 / ratio - 1.0) / 2.0 + (bg - 0.45)), 2),
                "background_level": round(bg, 3), "reason": "background is light (%.2f) and the dark bands stand out" % bg}
    return {"polarity": "ambiguous", "confidence": 0.0, "background_level": round(bg, 3), "reason": "no clear tail"}


def band_signal(gray, max_val, dark_bands=True):
    g = np.asarray(gray, dtype=float)
    return (float(max_val) - g) if dark_bands else g.copy()


# ============================================================================ lanes
def _lane_column_profile(sig, smooth=5.0):
    """Same projection as AutoGelAnalysisDialog._compute_lane_profile."""
    inv = np.asarray(sig, dtype=float)
    H, W = inv.shape
    k = max(1, int(round(0.12 * H)))
    col_top = np.partition(inv, H - k, axis=0)[-k:, :].mean(axis=0)
    col = 0.6 * col_top + 0.4 * inv.mean(axis=0)
    if smooth > 0.05:
        col = gaussian_filter1d(col, sigma=smooth)
    col = np.log1p(np.maximum(col - float(np.min(col)), 0.0))
    pr = float(np.ptp(col))
    if pr < 1e-9:
        return np.zeros(W)
    return (col - float(np.min(col))) / pr


def _find_peaks_padded(col, prominence, distance, height=None):
    col = np.asarray(col, dtype=float)
    n = len(col)
    if n < 3:
        return np.array([], dtype=int)
    pad = min(max(2, int(distance)), n - 1)
    padded = np.pad(col, pad, mode="reflect")
    kw = dict(prominence=prominence, distance=max(1, int(distance)), width=1)
    if height is not None:
        kw["height"] = height
    try:
        pk, _ = find_peaks(padded, **kw)
    except Exception:
        return np.array([], dtype=int)
    pk = pk - pad
    return np.unique(pk[(pk >= 0) & (pk < n)]).astype(int)


def _regularity(pk):
    pk = np.asarray(pk, dtype=float)
    if len(pk) < 2:
        return len(pk) * 0.1
    sp = np.diff(np.sort(pk))
    sp = sp[sp > 0]
    if len(sp) == 0:
        return len(pk) * 0.1
    cv = float(np.std(sp) / (np.mean(sp) + 1e-9))
    return float(len(pk)) * float(np.exp(-2.0 * cv))


def _bounds_from_peaks(col, peaks, W, fallback_dist):
    peaks = np.unique(np.asarray(peaks, dtype=int))
    peaks = peaks[(peaks >= 0) & (peaks < W)]
    if len(peaks) == 0:
        return []
    if len(peaks) >= 2:
        sp = np.diff(peaks)
        sp = sp[sp > 0]
        med = float(np.median(sp)) if len(sp) else fallback_dist * 2.0
    else:
        med = fallback_dist * 2.0
    half = max(1.0, med / 2.0)
    b = []
    s0 = max(0, int(peaks[0] - half))
    seg = col[s0:peaks[0] + 1]
    b.append(s0 + int(np.argmin(seg)) if len(seg) else s0)
    for i in range(len(peaks) - 1):
        p0, p1 = int(peaks[i]), int(peaks[i + 1])
        seg = col[p0:p1 + 1]
        b.append(p0 + int(np.argmin(seg)) if len(seg) else (p0 + p1) // 2)
    e = min(W, int(peaks[-1] + half) + 1)
    seg = col[peaks[-1]:e]
    b.append(int(peaks[-1]) + int(np.argmin(seg)) if len(seg) else min(W - 1, e - 1))
    out = []
    for i in range(len(peaks)):
        x0, x1 = max(0, b[i]), min(W - 1, b[i + 1])
        if x1 > x0:
            out.append([int(x0), int(x1)])
    return out


def lane_pitch(col):
    """Dominant lane spacing (px) of a column profile from its autocorrelation, or None."""
    c = np.asarray(col, dtype=float)
    n = len(c)
    if n < 40:
        return None
    c = c - c.mean()
    if np.std(c) < 1e-9:
        return None
    ac = np.correlate(c, c, mode="full")[n - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = max(8, n // 60), max(9, n // 2)
    seg = ac[lo:hi]
    if seg.size < 3:
        return None
    pk, pr = find_peaks(seg, prominence=0.05)
    if len(pk) == 0:
        return None
    best = pk[int(np.argmax(seg[pk]))]
    # prefer the FIRST strong peak (the fundamental), not a harmonic
    strong = [p for p in pk if seg[p] >= 0.6 * seg[best]]
    return float(lo + (strong[0] if strong else best))


def _band_column_profile(sig):
    """Column profile that follows BANDS, not their darkest column: light 2-D blur, remove
    each row's background (its 10th percentile — NOT the median: on a band row the bands can
    cover most of the row), then the 97th percentile per column. A lane
    with one faint band still rises clearly above the empty gaps between lanes."""
    s2 = gaussian_filter(np.asarray(sig, dtype=float), (2, 2))
    s2 = np.clip(s2 - np.percentile(s2, 10, axis=1, keepdims=True), 0, None)
    col = gaussian_filter1d(np.percentile(s2, 97, axis=0), 3)
    col = np.log1p(col - col.min())
    pr = float(np.ptp(col))
    return (col - col.min()) / pr if pr > 1e-9 else np.zeros_like(col)


def _gap_lanes(col, min_frac=0.25):
    """Lanes as the runs of 'occupied' columns separated by empty gaps. Lane edges are put
    in the middle of each gap. Works when lanes are wide and unevenly stained (the darkest
    column is not the lane centre) — the classic failure of peak-based lane finding."""
    c = np.asarray(col, dtype=float)
    W = len(c)
    if W < 10 or np.ptp(c) < 1e-9:
        return []
    floor = float(np.percentile(c, 10))
    best = []
    for frac in (0.12, 0.18, 0.25, 0.35):
        on = c > floor + frac * (1.0 - floor)
        runs, start = [], None
        for x in range(W):
            if on[x] and start is None:
                start = x
            elif not on[x] and start is not None:
                runs.append([start, x - 1]); start = None
        if start is not None:
            runs.append([start, W - 1])
        if len(runs) < 2:
            continue
        # merge runs split by a tiny gap, drop slivers
        widths = np.array([r[1] - r[0] + 1 for r in runs])
        med = float(np.median(widths))
        merged = [runs[0]]
        for r in runs[1:]:
            if r[0] - merged[-1][1] < 0.15 * med:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        widths = np.array([r[1] - r[0] + 1 for r in merged])
        med = float(np.median(widths))
        merged = [r for r, w in zip(merged, widths) if w >= min_frac * med]
        if len(merged) < 2:
            continue
        cents = [(r[0] + r[1]) / 2.0 for r in merged]
        if not best or _regularity(cents) > _regularity([(r[0] + r[1]) / 2.0 for r in best]):
            best = merged
    if not best:
        return []
    bounds = []
    for i, r in enumerate(best):
        x0 = 0 if i == 0 else int((best[i - 1][1] + r[0]) // 2)
        x1 = W - 1 if i == len(best) - 1 else int((r[1] + best[i + 1][0]) // 2)
        if i == 0:
            x0 = max(0, r[0] - (best[1][0] - best[0][1]) // 2)
        if i == len(best) - 1:
            x1 = min(W - 1, r[1] + (best[-1][0] - best[-2][1]) // 2)
        bounds.append([int(x0), int(x1)])
    return bounds


def _grid_lanes(sig, n):
    """n lanes whose n-1 boundaries are placed JOINTLY (dynamic programming) on the emptiest
    columns — the gaps between lanes — with every lane 0.5-1.5x the average width and a mild
    preference for equal widths. Used when the user says how many lanes there are."""
    sig = np.asarray(sig, dtype=float)
    W = sig.shape[1]
    if n <= 1:
        return [[0, W - 1]]
    s2 = gaussian_filter(sig, (2, 2))
    s2 = np.clip(s2 - np.percentile(s2, 10, axis=1, keepdims=True), 0, None)
    col = gaussian_filter1d(np.percentile(s2, 99, axis=0), 3)
    col = np.clip(col - col.min(), 0, None)
    # log relative to the empty-gap level: a faint lane (10x the gap) then costs about as
    # much to cut through as a strong one (1000x), so cuts land in REAL gaps.
    s0 = max(float(np.percentile(col, 10)), 1e-3 * float(col.max()), 1e-9)
    col = np.log1p(col / s0)
    col = col / (col.max() + 1e-12)
    p = W / float(n)
    dmin, dmax = max(2, int(0.5 * p)), max(3, int(1.5 * p))
    INF = 1e18
    # cost[k][x]: best cost with the k-th cut (1-based) at column x
    prev = np.full(W, INF)
    for x in range(dmin, min(W, dmax + 1)):
        prev[x] = col[x] + 0.05 * ((x - p) / p) ** 2
    back = []
    for k in range(2, n):
        cur = np.full(W, INF)
        arg = np.zeros(W, dtype=int)
        for d in range(dmin, dmax + 1):
            cand = np.full(W, INF)
            cand[d:] = prev[:-d] + 0.05 * ((d - p) / p) ** 2
            better = cand < cur
            cur[better] = cand[better]
            arg[better] = (np.arange(W) - d)[better]
        cur = cur + col
        back.append(arg)
        prev = cur
    # last lane must also be 0.5-1.5x wide
    last = np.full(W, INF)
    for x in range(W):
        d = (W - 1) - x
        if dmin <= d <= dmax:
            last[x] = prev[x] + 0.05 * ((d - p) / p) ** 2
    if not np.isfinite(last).any() or last.min() >= INF:
        return [[int(round(i * p)), int(round((i + 1) * p)) - 1] for i in range(n)]
    x = int(np.argmin(last))
    cuts = [x]
    for arg in reversed(back):
        x = int(arg[x])
        cuts.append(x)
    cuts = [0] + sorted(cuts) + [W - 1]
    return [[int(cuts[i]), int(cuts[i + 1])] for i in range(n)]


def _gap_profile(sig):
    """Column profile in [0, 1] that is LOW in the empty gaps between lanes and HIGH on a
    lane, with faint and strong lanes on a comparable (log) scale: light 2-D blur, each row's
    background (10th percentile) removed, 99th percentile per column, log relative to the
    empty-gap level."""
    s2 = gaussian_filter(np.asarray(sig, dtype=float), (2, 2))
    s2 = np.clip(s2 - np.percentile(s2, 10, axis=1, keepdims=True), 0, None)
    col = gaussian_filter1d(np.percentile(s2, 99, axis=0), 3)
    col = np.clip(col - col.min(), 0, None)
    s0 = max(float(np.percentile(col, 10)), 1e-3 * float(col.max()), 1e-9)
    col = np.log1p(col / s0)
    return col / (col.max() + 1e-12)


def fit_target_lanes(sig, n, snap=0.3, stiffness=1.0, gap_profile=None):
    """Fit exactly `n` lanes (the user's Target Lanes) to a gel region.

    Two steps:

    1. COMB FIT. Lanes of one gel sit on an even pitch, so an n-lane comb -- n + 1 equally
       spaced borders, pitch p, left edge L -- is slid and stretched over the gap profile
       g(x). The comb kept is the one whose inner borders fall on the emptiest columns while
       (almost) no band signal is left outside it:

           J(p, L) = mean_k g(L + k p)  +  2 * (signal outside [L, L + n p]) / (all signal)
                     + 0.05 * |comb centre - image centre| / W

    2. BORDER SNAP. Each border may leave its comb position x_k for a nearby real gap:

           b_k = argmin_x  g(x) + stiffness * ((x - x_k) / p)^2 ,  |x - x_k| <= snap * p

       Next to a well-stained lane g has a clear minimum and the border snaps to it; between
       FAINT or EMPTY lanes g is flat, the quadratic term wins and the border stays at its
       equal-distance position -- which is the best estimate there is for such lanes.

    3. BAND-CUT CHECK. A border left inside a lane (g >= 0.8) moves to a column at least
       0.2 emptier within half a pitch.

    `gap_profile` lets a caller that re-fits often (the wizard's Target Lanes box) pass a
    cached _gap_profile(sig). Returns {"bounds": [[x0, x1], ...], "pitch": p, "left": L,
    "snapped": [bool, ...]} (snapped[k]: border k moved off its equal-distance position)."""
    sig = np.asarray(sig)
    W = sig.shape[1]
    n = int(n)
    if n <= 1 or W < 4 * max(1, n):
        return {"bounds": [[0, W - 1]] if n <= 1 else
                [[int(round(i * W / n)), int(round((i + 1) * W / n)) - 1] for i in range(n)],
                "pitch": float(W) / max(1, n), "left": 0.0, "snapped": []}
    g = _gap_profile(sig) if gap_profile is None else np.asarray(gap_profile, dtype=float)
    total = float(g.sum()) + 1e-12
    csum = np.concatenate([[0.0], np.cumsum(g)])
    xs = np.arange(W, dtype=float)
    best = None
    p_hi = W / float(n)
    for p in np.linspace(0.55 * p_hi, p_hi, 91):
        span = n * p
        offs = np.arange(0.0, W - span + 1e-9, max(1.0, p / 40.0))
        if offs.size == 0:
            offs = np.array([0.0])
        # inner borders L + k p, k = 1..n-1 (linear interpolation of g)
        teeth = offs[:, None] + p * np.arange(1, n)[None, :]
        gap_cost = np.interp(teeth.ravel(), xs, g).reshape(teeth.shape).mean(axis=1)
        a = np.clip(np.round(offs).astype(int), 0, W)
        b = np.clip(np.round(offs + span).astype(int), 0, W)
        outside = 1.0 - (csum[b] - csum[a]) / total
        centre = np.abs(offs + span / 2.0 - W / 2.0) / W
        cost = gap_cost + 2.0 * outside + 0.05 * centre
        i = int(np.argmin(cost))
        if best is None or cost[i] < best[0]:
            best = (float(cost[i]), float(p), float(offs[i]))
    _c, p, L = best
    borders, snapped = [], []
    half = max(1, int(round(snap * p)))
    for k in range(n + 1):
        xk = L + k * p
        lo = int(max(0, np.floor(xk - half)))
        hi = int(min(W - 1, np.ceil(xk + half)))
        if hi <= lo:
            borders.append(int(min(W - 1, max(0, round(xk))))); snapped.append(False)
            continue
        xx = np.arange(lo, hi + 1)
        j = int(np.argmin(g[lo:hi + 1] + stiffness * ((xx - xk) / p) ** 2))
        borders.append(int(xx[j]))
        snapped.append(abs(xx[j] - xk) > 0.04 * p)
    # 3. A border that still runs through a lane (g >= 0.8: the comb drifted more than the
    #    snap window, e.g. lanes of uneven width) moves to a clearly emptier column (g at
    #    least 0.2 lower) within half a pitch, keeping half a pitch from its neighbours.
    for k in range(1, n):
        x = borders[k]
        if g[x] < 0.8:
            continue
        lo = int(max(borders[k - 1] + 0.5 * p, x - 0.5 * p))
        hi = int(min(borders[k + 1] - 0.5 * p, x + 0.5 * p))
        if hi <= lo:
            continue
        xx = np.arange(lo, hi + 1)
        j = int(np.argmin(g[lo:hi + 1] + 0.5 * stiffness * ((xx - x) / p) ** 2))
        if g[xx[j]] <= g[x] - 0.2:
            borders[k] = int(xx[j]); snapped[k] = True
    borders[0] = max(0, borders[0]); borders[-1] = min(W - 1, borders[-1])
    for k in range(1, n + 1):                       # keep them strictly increasing
        if borders[k] <= borders[k - 1]:
            borders[k] = min(W - 1, borders[k - 1] + 1)
    return {"bounds": [[int(borders[k]), int(borders[k + 1])] for k in range(n)],
            "pitch": p, "left": L, "snapped": snapped}


def lane_layout_warning(bounds):
    """Text when the lanes look unreliable (uneven spacing or sliver lanes), else None."""
    if len(bounds) < 3:
        return None
    c = np.array([(a + b) / 2.0 for a, b in bounds])
    w = np.array([b - a for a, b in bounds], dtype=float)
    sp = np.diff(c)
    cv = float(np.std(sp) / (np.mean(sp) + 1e-9))
    inner = w[1:-1] if len(w) > 3 else w
    if cv > 0.18 or float(inner.min()) < 0.5 * float(np.median(w)):
        return ("lane spacing is uneven (centre gaps %s px)" % ", ".join(str(int(x)) for x in sp))
    return None


def detect_lanes(sig, expected=None, smooth=5.0, prominence=0.05, distance=None):
    """Lane x-bounds [[x0, x1], ...] in the coordinates of `sig` (left -> right).

    Without `expected` this is the Auto Gel wizard's detector. With `expected` the
    prominence/spacing are swept until exactly that many lanes are found; if no setting
    gives the count, the closest result is returned (and, as a last resort for a clean
    gel, the width is split evenly)."""
    sig = np.asarray(sig, dtype=float)
    H, W = sig.shape
    col = _lane_column_profile(sig, smooth)
    if np.ptp(col) < 1e-9:
        return {"bounds": [], "method": "flat"}
    dist = int(distance) if distance else 15

    def run(prom, d):
        pk = _find_peaks_padded(col, prom, d)
        # adaptive sweep (wizard): adopt the most regularly spaced set if clearly better
        best, best_s = pk, _regularity(pk)
        for p in np.linspace(max(0.011, prom), 0.01, 9):
            cand = _find_peaks_padded(col, float(p), d)
            s = _regularity(cand)
            if s > best_s * 1.15:
                best, best_s = cand, s
        pk = best
        if len(pk) >= 3:                              # snap to the lane pitch
            xi = np.arange(len(pk), dtype=float)
            c = np.polyfit(xi, pk.astype(float), 1)
            if abs(c[0]) > 2:
                fit = np.polyval(c, xi)
                pk = np.array([int(round(f)) if abs(r - f) < 0.25 * abs(c[0]) else int(r)
                               for r, f in zip(pk, fit)], dtype=int)
        return _bounds_from_peaks(col, pk, W, d)

    if not expected:
        # Three detectors; the lane set with the most REGULAR spacing wins (real lanes sit
        # on an even pitch, artefacts don't).
        cands = [(run(prominence, dist), "Auto Gel peak detection")]
        pitch = lane_pitch(col)
        if pitch:
            cands.append((run(prominence, max(dist, int(0.6 * pitch))),
                          "peak detection at lane pitch %.0f px" % pitch))
        try:
            cands.append((_gap_lanes(_band_column_profile(sig)), "gap segmentation"))
        except Exception:
            pass

        def score(b):
            return _regularity([(x0 + x1) / 2.0 for x0, x1 in b]) if len(b) >= 2 else 0.0
        bounds, how = max(cands, key=lambda c: score(c[0]))
        warn = lane_layout_warning(bounds)
        if warn and pitch:
            # Uneven result: fit the lane count implied by the lane pitch instead, and have
            # the caller confirm that count with the user.
            n_est = int(round(W / pitch))
            if 2 <= n_est <= 40 and abs(n_est - len(bounds)) <= max(1, 0.3 * len(bounds)):
                return {"bounds": _grid_lanes(sig, n_est), "estimated_count": n_est,
                        "method": "%d lanes estimated from the lane pitch (%.0f px); peak "
                                  "detection gave %d uneven lanes" % (n_est, pitch, len(bounds))}
        return {"bounds": bounds, "method": how, "warning": warn}

    expected = int(expected)
    pitch = W / float(max(1, expected))
    try:
        grid = fit_target_lanes(sig, expected)["bounds"]
        grid_how = "%d-lane comb fit (equal spacing, borders snapped to the gaps between lanes)" % expected
    except Exception:
        grid = _grid_lanes(sig, expected)
        grid_how = "%d-lane grid snapped to the gaps between lanes" % expected
    reg = lambda b: _regularity([(x0 + x1) / 2.0 for x0, x1 in b]) if len(b) >= 2 else 0.0
    found = None
    for d in sorted({dist, max(3, int(pitch * 0.5)), max(3, int(pitch * 0.7))}):
        for prom in (0.25, 0.15, 0.1, 0.07, 0.05, 0.035, 0.025, 0.015, 0.01):
            bounds = run(prom, d)
            if len(bounds) == expected and (found is None or reg(bounds) > reg(found)):
                found = bounds
    def even_widths(b):
        # every lane (the outer ones too) within 0.6-1.6x the median lane width
        w = np.array([x1 - x0 for x0, x1 in b], dtype=float)
        med = float(np.median(w)) if len(w) else 0.0
        return med > 0 and float(w.min()) >= 0.6 * med and float(w.max()) <= 1.6 * med
    if found is not None and even_widths(found) and reg(found) >= 0.9 * reg(grid):
        return {"bounds": found, "method": "peak detection (matched expected count)"}
    return {"bounds": grid, "method": grid_how}


# ============================================================================ bands
def lane_profile(sig, x0, x1, y0=0, y1=None):
    """Mean band signal per row over the central 60 % of a lane (edges excluded so a
    neighbour's smile/bleed does not leak in)."""
    sig = np.asarray(sig, dtype=float)
    y1 = sig.shape[0] if y1 is None else y1
    w = max(1, x1 - x0)
    a = int(round(x0 + 0.2 * w))
    b = max(a + 1, int(round(x1 - 0.2 * w)))
    return sig[y0:y1, a:b].mean(axis=1)


def detect_bands(profile, snr_min=DEFAULT_SNR_MIN, rel_min=DEFAULT_REL_MIN,
                 min_width=DEFAULT_MIN_WIDTH, is_ladder=False, abs_floor=0.0, local_noise=False):
    """True bands in one lane profile (high = band). Returns (bands, noise_sigma).

    A peak is kept only if it is (1) >= snr_min x the lane's noise sigma above the local
    baseline, (2) at least min_width px wide at half height, (3) for sample lanes at least
    rel_min of the lane's strongest band, and (4) above `abs_floor` (gel-wide floor)."""
    p = np.asarray(profile, dtype=float)
    n = p.size
    if n < 8:
        return [], 0.0
    raw = median_filter(p, size=3)
    sm = gaussian_filter1d(raw, sigma=max(0.8, n / 600.0))
    bg = baseline(sm, size=max(15, int(n * 0.12)))
    net = sm - bg
    sigma = max(robust_noise_sigma(raw), background_sigma(net))
    if local_noise and n >= 160:
        # Median of the noise in 8 sections: one high-contrast artefact (comb wells clipped white in
        # an 8-bit export, a gel edge) cannot raise the noise of the whole strip and hide faint
        # bands. Used only to FIND the lanes region (suggest_gel_region), never for densitometry.
        k = n // 8
        parts = [max(robust_noise_sigma(raw[i:i + k]), background_sigma(net[i:i + k])) for i in range(0, 8 * k, k)]
        sigma = min(sigma, float(np.median(parts)))
    prom = max(snr_min * sigma, 1e-12)
    pk, props = find_peaks(net, prominence=prom, height=max(prom, abs_floor),
                           distance=max(2, n // 200), width=max(1.0, min_width * 0.5))
    if len(pk) == 0:
        return [], sigma
    w, _, lips, rips = peak_widths(net, pk, rel_height=0.5)
    heights = net[pk]
    keep = (w >= min_width) & (heights >= snr_min * sigma)
    if not is_ladder and keep.any():
        keep &= heights >= rel_min * float(np.max(heights[keep]))
    bands = []
    for i in np.nonzero(keep)[0]:
        lo = int(max(0, np.floor(lips[i] - 0.5 * w[i])))
        hi = int(min(n - 1, np.ceil(rips[i] + 0.5 * w[i])))
        bands.append({"y": int(pk[i]), "height": float(heights[i]),
                      "snr": float(heights[i] / sigma), "fwhm": float(w[i]),
                      "area": float(np.sum(np.clip(net[lo:hi + 1], 0, None)))})
    return bands, sigma


# ============================================================================ ladder & standards
def pick_ladder_lanes(lanes, ladder_count=None):
    """Indices (0-based) of lanes that look like a molecular-weight ladder: many bands
    spread over most of the lane, ideally at the gel's edge. Returns (indices, scores)."""
    if not lanes:
        return [], []
    H = max(1, max((ln["height_px"] for ln in lanes), default=1))
    scores = []
    for i, ln in enumerate(lanes):
        b = ln["bands"]
        if len(b) < 4:
            scores.append(0.0)
            continue
        ys = [x["y_rel"] for x in b]
        spread = (max(ys) - min(ys)) / float(H)
        s = len(b) * max(0.0, spread)
        if ladder_count:
            s *= np.exp(-abs(len(b) - ladder_count) / max(2.0, 0.3 * ladder_count))
        if i in (0, len(lanes) - 1):
            s *= 1.25                                   # ladders usually flank the gel
        scores.append(float(s))
    best = max(scores)
    if best <= 0:
        return [], scores
    # a ladder must clearly beat the typical sample lane
    med = float(np.median([s for s in scores])) if len(scores) > 2 else 0.0
    picks = [i for i, s in enumerate(scores) if s >= 0.7 * best and s > 1.5 * med]
    return picks, scores


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def find_standard_series(lanes, exclude=(), height_px=1):
    """Look for a band at the SAME position and of SIMILAR size in >= 3 neighbouring lanes
    whose INTENSITY differs (typically a dilution series of a known standard).

    Returns a list of candidates (best first): lanes (1-based), y (image px), areas,
    ratio_to_weakest, trend ('increasing'/'decreasing'/'mixed'), confidence."""
    pts = []
    edge = 0.04 * height_px          # wells / dye front are not standards
    for i, ln in enumerate(lanes):
        if i in exclude:
            continue
        for b in ln["bands"]:
            yr = b.get("y_rel", b["y"])
            if edge <= yr <= height_px - edge:
                pts.append((b["y"], i, b))
    if len(pts) < 3:
        return []
    fw = np.median([p[2]["fwhm"] for p in pts]) if pts else 5.0
    tol = max(0.012 * height_px, 0.6 * fw, 3.0)
    pts.sort(key=lambda t: t[0])
    clusters = []
    for y, i, b in pts:
        for c in clusters:
            if abs(y - c["y"]) <= tol and i not in c["lanes"]:
                c["lanes"][i] = b
                c["y"] = float(np.mean([bb["y"] for bb in c["lanes"].values()]))
                break
        else:
            clusters.append({"y": float(y), "lanes": {i: b}})
    cands = []
    order = [i for i in range(len(lanes)) if i not in exclude]
    for c in clusters:
        idx = [i for i in order if i in c["lanes"]]
        if len(idx) < 3:
            continue
        # maximal runs of neighbouring (non-ladder) lanes
        runs, cur = [], [idx[0]]
        for a, b in zip(idx, idx[1:]):
            if order.index(b) - order.index(a) == 1:
                cur.append(b)
            else:
                runs.append(cur)
                cur = [b]
        runs.append(cur)
        for run in runs:
            if len(run) < 3:
                continue
            bands = [c["lanes"][i] for i in run]
            areas = np.array([b["area"] for b in bands])
            widths = np.array([b["fwhm"] for b in bands])
            if areas.min() <= 0:
                continue
            width_ok = widths.max() / max(1e-9, widths.min()) <= 2.0
            dyn = float(areas.max() / areas.min())
            rho = _spearman(np.arange(len(run)), areas)
            if not width_ok or dyn < 1.8:
                continue
            conf = min(1.0, 0.35 + 0.4 * abs(rho) + 0.05 * len(run) + 0.05 * min(dyn, 6.0))
            # Standards are usually purified protein / DNA: few bands per lane. A band
            # shared by busy multi-band lanes is more likely a common contaminant.
            busy = float(np.mean([len(lanes[i]["bands"]) for i in run]))
            if busy > 4:
                conf *= 0.6
            cands.append({
                "lanes": [i + 1 for i in run],
                "y": int(round(c["y"])),
                "areas": [round(float(a), 2) for a in areas],
                "ratio_to_weakest": [round(float(a / areas.min()), 2) for a in areas],
                "trend": "increasing" if rho >= 0.9 else "decreasing" if rho <= -0.9 else "mixed",
                "confidence": round(conf if abs(rho) >= 0.9 else conf * 0.6, 2),
            })
    cands.sort(key=lambda d: (-d["confidence"], -len(d["lanes"])))
    return cands[:3]


# ============================================================================ one call
def analyze(gray, max_val, origin=(0, 0), gel_type="auto", expected_lanes=None,
            ladder_count=None, snr_min=DEFAULT_SNR_MIN, rel_min=DEFAULT_REL_MIN,
            min_width=DEFAULT_MIN_WIDTH, assume_dark_bands=None):
    """Full read of a gel region. `gray` is the analysis image cropped to the region,
    `origin` its top-left in image pixels. Returns a JSON-able dict."""
    gray = np.asarray(gray, dtype=float)
    H, W = gray.shape
    ox, oy = origin
    pol = band_polarity(gray, max_val)
    if assume_dark_bands is None:
        dark = pol["polarity"] != "light_bands"
    else:
        dark = bool(assume_dark_bands)
    sig = band_signal(gray, max_val, dark_bands=dark)
    lane_res = detect_lanes(sig, expected=expected_lanes)
    lanes = []
    sigmas = []
    profiles = []
    for (x0, x1) in lane_res["bounds"]:
        prof = lane_profile(sig, x0, x1)
        profiles.append(prof)
    # gel-wide floor: 1 % of the strongest band anywhere (kills ripples in empty lanes)
    peak_max = 0.0
    for prof in profiles:
        raw = median_filter(prof, size=3)
        sm = gaussian_filter1d(raw, sigma=max(0.8, len(prof) / 600.0))
        peak_max = max(peak_max, float(np.max(sm - baseline(sm, max(15, int(len(sm) * 0.12))))))
    abs_floor = 0.01 * peak_max
    for li, ((x0, x1), prof) in enumerate(zip(lane_res["bounds"], profiles)):
        bands, s = detect_bands(prof, snr_min, rel_min, min_width, is_ladder=False,
                                abs_floor=abs_floor)
        sigmas.append(s)
        lanes.append({"lane": li + 1, "x0": int(ox + x0), "x1": int(ox + x1),
                      "center_x": int(ox + (x0 + x1) / 2), "height_px": H,
                      "bands": [dict(b, y_rel=b["y"], y=int(oy + b["y"])) for b in bands]})
    ladder_idx, scores = pick_ladder_lanes(lanes, ladder_count)
    # Re-detect ladder lanes without the relative-intensity gate (ladder bands vary a lot)
    for i in ladder_idx:
        x0, x1 = lane_res["bounds"][i]
        bands, _ = detect_bands(profiles[i], snr_min, rel_min, min_width, is_ladder=True,
                                abs_floor=abs_floor)
        lanes[i]["bands"] = [dict(b, y_rel=b["y"], y=int(oy + b["y"])) for b in bands]
    series = find_standard_series(lanes, exclude=set(ladder_idx), height_px=H)
    total = max([sum(b["area"] for b in ln["bands"]) for ln in lanes] or [0.0])
    out_lanes = []
    for i, ln in enumerate(lanes):
        lane_total = sum(b["area"] for b in ln["bands"])
        out_lanes.append({
            "lane": ln["lane"], "x0": ln["x0"], "x1": ln["x1"], "center_x": ln["center_x"],
            "role_guess": "ladder" if i in ladder_idx else ("empty" if not ln["bands"] else "sample"),
            "n_bands": len(ln["bands"]),
            "relative_load": round(lane_total / total, 3) if total > 0 else 0.0,
            "bands": [{"y": b["y"], "snr": round(b["snr"], 1), "fwhm_px": round(b["fwhm"], 1),
                       "rel_intensity": round(b["height"] / max(1e-9, max(bb["height"] for bb in ln["bands"])), 3)}
                      for b in ln["bands"]],
        })
    return {
        "region": {"x": int(ox), "y": int(oy), "width": int(W), "height": int(H)},
        "polarity": pol,
        "bands_are_dark": dark,
        "lane_detection": lane_res["method"],
        "lane_warning": None if expected_lanes else lane_res.get("warning"),
        "lane_count_estimated": lane_res.get("estimated_count"),
        "n_lanes": len(out_lanes),
        "lanes": out_lanes,
        "ladder_lanes": [i + 1 for i in ladder_idx],
        "standard_series_candidates": series,
        "noise": {"snr_min": snr_min, "min_relative_intensity": rel_min,
                  "min_band_width_px": min_width,
                  "median_lane_noise_sigma": round(float(np.median(sigmas)), 4) if sigmas else None},
    }


# ============================================================================ ladder fit
def _mw_number(v):
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(v))
    return float(m.group(0)) if m else None


def choose_ladder_bands_by_reference(positions, reference, max_combos=250_000):
    """Two ladders on one gel: choose, from more bands than labels, the subset (in order) whose
    positions best match the reference ladder's labeled positions after a linear map
    (offset + scale, which absorbs a small tilt or lane-height difference). Returns
    (chosen positions, rms residual in px) or (None, None)."""
    pos = sorted(int(p) for p in positions)
    ref = np.array(sorted(float(r) for r in reference), dtype=float)
    n = len(ref)
    if len(pos) <= n or n < 3:
        return None, None
    try:
        from math import comb
        if comb(len(pos), n) > max_combos:
            return None, None
    except Exception:
        return None, None
    ys = np.array(pos, dtype=float)
    A = np.vstack([ref, np.ones(n)]).T
    best, best_r = None, None
    for c in itertools.combinations(range(len(ys)), n):
        yy = ys[list(c)]
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
        if coef[0] <= 0:
            continue
        r = float(np.sqrt(np.mean((A @ coef - yy) ** 2)))
        if best_r is None or r < best_r:
            best, best_r = c, r
    if best is None:
        return None, None
    return [int(ys[i]) for i in best], best_r


def check_ladder_against_reference(chosen, reference, found=None, min_px=10.0):
    """After the bands of a ladder were matched to the other ladder of the gel (one band per
    label, in order): a band that does not follow the others -- more than max(min_px, 4x the
    typical residual) from a smooth fit (quadratic with >= 6 bands, else linear) of the other
    bands against the reference -- is replaced by an unused found band at the predicted place
    if there is one, else left without a label. Returns (positions with None for a label left
    off, [(index, old, new or None), ...])."""
    ys = [float(v) for v in chosen]
    ref = np.asarray(sorted(float(r) for r in reference), dtype=float)
    n = len(ys)
    if n != len(ref) or n < 5:
        return list(chosen), []
    deg = 2 if n >= 6 else 1
    out = list(ys); changes = []
    for _round in range(2):
        idx = [i for i in range(n) if out[i] is not None]
        if len(idx) < 5:
            break
        res = []
        span = float(max(out[j] for j in idx) - min(out[j] for j in idx))
        for i in idx[1:-1]:          # end bands are extrapolated: not judged
            others = [j for j in idx if j != i]
            co = np.polyfit(ref[others], [out[j] for j in others], deg)
            res.append((abs(out[i] - float(np.polyval(co, ref[i]))), i, float(np.polyval(co, ref[i]))))
        if not res:
            break
        typ = float(np.median([r for r, _i, _p in res]))
        worst = max(res)
        lim = max(min_px, 4.0 * typ, 0.03 * span)
        if worst[0] <= lim:
            break
        _r, i, pred = worst
        used = {round(v) for v in out if v is not None}
        alt = None
        for f in (found or []):
            f = float(f)
            if round(f) in used:
                continue
            if abs(f - pred) <= lim and (alt is None or abs(f - pred) < abs(alt - pred)):
                alt = f
        lo = max([out[j] for j in range(i) if out[j] is not None] or [-1e9])
        hi = min([out[j] for j in range(i + 1, n) if out[j] is not None] or [1e9])
        if alt is not None and not (lo < alt < hi):
            alt = None
        changes.append((i, out[i], alt))
        out[i] = alt
    return [None if v is None else (int(round(v)) if isinstance(chosen[0], (int, np.integer)) else v)
            for v in out], changes


def _labels_by_shape(positions, labels, need_all=True):
    """label_ladder for the Auto Gel choosers: {found position: label} when the ladder's shape
    names every found band (need_all) -- else None (the caller's own method then decides)."""
    try:
        mw = [_mw_number(v) for v in labels]
        if len(labels) < 3 or any(m is None or m <= 0 for m in mw):
            return None
        if any(b >= a for a, b in zip(mw, mw[1:])):
            return None
        # the shape is known for protein ladders (kDa); other ladders (DNA in bp) keep the
        # caller's own method
        if max(mw) > 1.12 * max(_LADDER_REF_MW) or min(mw) < 0.89 * min(_LADDER_REF_MW):
            return None
        pos = sorted(float(p) for p in positions)
        r = label_ladder(pos, mw)
        if r is None:
            return None
        _sc, m, rmsf = r
        if rmsf > 0.035:
            return None                    # the bands do not fit the ladder's shape
        got = {pos_: None for pos_ in pos}
        for i, y in m.items():
            got[y] = labels[i]
        if need_all and any(v is None for v in got.values()):
            return None
        return got
    except Exception:
        return None


def choose_ladder_labels(positions, labels, reference=None, max_combos=250_000):
    """Fewer ladder bands found than the preset has labels (faint bands missed): decide WHICH
    labels the found bands carry, instead of assigning them top->bottom (which slides every
    label when a top band is missing). With `reference` = {label: position} from a complete
    ladder on the same gel, the labels whose reference positions map linearly onto the found
    bands win; otherwise the labels that give the smoothest log10(MW)-vs-migration curve
    (quadratic, monotonic). Returns (labels per found band, method) or (None, None)."""
    pos = sorted(float(p) for p in positions)
    n = len(pos)
    mw = [_mw_number(v) for v in labels]
    if n < 3 or n >= len(labels) or any(m is None or m <= 0 for m in mw):
        return None, None
    if not reference:
        # the ladder's shape first (benchmarked: a missing top band no longer slides the labels)
        got = _labels_by_shape(pos, labels)
        if got:
            return [got[p_] for p_ in pos], "labels fitting the ladder's shape"
    try:
        from math import comb
        if comb(len(labels), n) > max_combos:
            return None, None
    except Exception:
        return None, None
    ys = np.array(pos)
    span = max(1e-9, float(ys[-1] - ys[0]))
    x = (ys - ys[0]) / span
    lm_all = np.log10(np.array(mw, dtype=float))
    best, best_s, how = None, None, None
    ref = None
    if reference:
        ref = {str(k).strip(): float(v) for k, v in reference.items()}
    for c in itertools.combinations(range(len(labels)), n):
        if ref is not None:
            rp = [ref.get(str(labels[i]).strip()) for i in c]
            if any(v is None for v in rp):
                continue
            A = np.vstack([np.array(rp), np.ones(n)]).T
            coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
            if coef[0] <= 0:
                continue
            sc = float(np.sqrt(np.mean((A @ coef - ys) ** 2))) / span
            h = "labels matching the other ladder on this gel"
        else:
            lm = lm_all[list(c)]
            coef = np.polyfit(x, lm, 2)
            d = np.polyval(np.polyder(coef), np.linspace(0, 1, 21))
            if np.any(d >= 0):                  # log(MW) must fall all the way down the lane
                continue
            sc = float(np.sqrt(np.mean((np.polyval(coef, x) - lm) ** 2))) / max(1e-9, float(np.ptp(lm)))
            h = "labels giving the smoothest log(MW) curve"
        if best_s is None or sc < best_s:
            best, best_s, how = c, sc, h
    if best is None:
        return None, None
    return [labels[i] for i in best], how


def choose_two_ladder_labels(pos_a, pos_b, labels, max_combos=250_000):
    """Two ladders on one gel, each with fewer bands found than labels: choose the labels of
    both together. Each ladder must give a smooth, falling log10(MW) curve, and every label
    used on both ladders must sit at matching heights (a linear map between the two ladders,
    which absorbs tilt and smiling). Noise peaks rarely satisfy both. Returns
    (labels_a, labels_b, score) or (None, None, None)."""
    A_ = sorted(float(p) for p in pos_a); B_ = sorted(float(p) for p in pos_b)
    mw = [_mw_number(v) for v in labels]
    if min(len(A_), len(B_)) < 3 or any(m is None or m <= 0 for m in mw):
        return None, None, None
    # the ladder's shape first, kept when the two ladders agree
    ga, gb = _labels_by_shape(A_, labels), _labels_by_shape(B_, labels)
    if ga and gb:
        ma = {l: p for p, l in ga.items()}; mb = {l: p for p, l in gb.items()}
        common = [l for l in labels if l in ma and l in mb]
        if len(common) >= 3:
            xa = np.array([ma[l] for l in common]); xb = np.array([mb[l] for l in common])
            M = np.vstack([xa, np.ones(len(xa))]).T
            coef, *_ = np.linalg.lstsq(M, xb, rcond=None)
            span = max(1e-9, max(A_[-1] - A_[0], B_[-1] - B_[0]))
            cons = float(np.sqrt(np.mean((M @ coef - xb) ** 2))) / span
            if coef[0] > 0 and cons <= 0.03:
                return [ga[p] for p in A_], [gb[p] for p in B_], cons
    lm_all = np.log10(np.array(mw, dtype=float))

    def cands(ys):
        ys = np.array(ys); n = len(ys)
        span = max(1e-9, float(ys[-1] - ys[0])); x = (ys - ys[0]) / span
        out = []
        for c in itertools.combinations(range(len(labels)), min(n, len(labels))):
            lm = lm_all[list(c)]
            coef = np.polyfit(x, lm, 2)
            d = np.polyval(np.polyder(coef), np.linspace(0, 1, 21))
            if np.any(d >= 0):
                continue
            r = float(np.sqrt(np.mean((np.polyval(coef, x) - lm) ** 2))) / max(1e-9, float(np.ptp(lm)))
            out.append((r, c))
        out.sort()
        return out[:60]
    try:
        from math import comb
        if comb(len(labels), min(len(A_), len(labels))) > max_combos or comb(len(labels), min(len(B_), len(labels))) > max_combos:
            return None, None, None
    except Exception:
        return None, None, None
    ca, cb = cands(A_), cands(B_)
    span = max(1e-9, max(A_[-1] - A_[0], B_[-1] - B_[0]))
    best = None
    for ra, a in ca:
        ma = {labels[i]: A_[k] for k, i in enumerate(a)}
        for rb, b in cb:
            mb = {labels[i]: B_[k] for k, i in enumerate(b)}
            common = [l for l in labels if l in ma and l in mb]
            if len(common) < 3:
                continue
            xa = np.array([ma[l] for l in common]); xb = np.array([mb[l] for l in common])
            M = np.vstack([xa, np.ones(len(xa))]).T
            coef, *_ = np.linalg.lstsq(M, xb, rcond=None)
            if coef[0] <= 0:
                continue
            cons = float(np.sqrt(np.mean((M @ coef - xb) ** 2))) / span
            # prefer explaining more bands with shared labels
            sc = ra + rb + 4.0 * cons - 0.01 * len(common)
            if best is None or sc < best[0]:
                best = (sc, a, b)
    if best is None:
        return None, None, None
    return [labels[i] for i in best[1]], [labels[i] for i in best[2]], best[0]


def choose_ladder_bands(positions, heights, labels, max_combos=250_000):
    """More ladder bands detected than the preset has labels: choose the subset (in order)
    whose positions best follow a smooth log10(MW)-vs-migration curve (quadratic), with a
    small preference for strong bands. Falls back to the strongest bands when the labels
    are not numbers or there are too many combinations. Returns (chosen positions, method)."""
    pos = [int(p) for p in positions]
    n_lab = len(labels)
    if len(pos) <= n_lab:
        return pos, "all"
    # the ladder's shape first: the bands where the sizes fall (all of them found)
    got = _labels_by_shape(pos, labels, need_all=False)
    if got and sum(1 for v in got.values() if v is not None) == n_lab:
        return sorted(int(round(p_)) for p_, v in got.items() if v is not None), "bands fitting the ladder's shape"
    mw = [_mw_number(v) for v in labels]
    h = np.array([float(heights.get(p, 0.0)) for p in pos])

    def strongest():
        idx = sorted(np.argsort(-h)[:n_lab])
        return [pos[i] for i in idx], "strongest bands"
    if any(m is None or m <= 0 for m in mw) or n_lab < 3:
        return strongest()
    try:
        from math import comb
        if comb(len(pos), n_lab) > max_combos:
            return strongest()
    except Exception:
        return strongest()
    lm = np.log10(np.array(mw, dtype=float))
    order = np.argsort(pos)
    ys = np.array(pos, dtype=float)[order]
    hs = h[order]
    hmax = max(1e-12, float(hs.max()))
    rng = max(1e-9, float(np.ptp(lm)))
    best, best_s = None, None
    for c in itertools.combinations(range(len(ys)), n_lab):
        yy = ys[list(c)]
        coef = np.polyfit(yy, lm, 2)
        r = float(np.sqrt(np.mean((np.polyval(coef, yy) - lm) ** 2))) / rng
        pen = float(np.mean(-np.log(np.maximum(hs[list(c)] / hmax, 1e-6))))
        sc = r + 0.02 * pen
        if best_s is None or sc < best_s:
            best, best_s = c, sc
    return [int(ys[i]) for i in best], "best fit to a smooth log(MW) curve"


# ---------------------------------------------------------------------------------------
# Gel understanding for WHOLE-gel images (v9.9.1): lanes from the comb wells.
#
# On a raw imager file the picture shows the whole gel: the comb wells at the top, the gel
# walls, the dye front and empty surround. A column profile over all of that finds "lanes"
# in the surround and merges real lanes. The wells, however, mark every lane exactly: the
# posts between the wells form an evenly spaced row of marks at the top of the gel.
#   1. Comb: the row strip (top 65 % of the image) whose peak pattern is the longest,
#      most evenly spaced run -- that run gives the post positions and the lane pitch.
#      Hollow posts (outlined, as in stain-free gels) give two edges per post: an
#      alternating small/large gap pattern is merged back to one mark per post.
#   2. The post grid is extended over the gel body (columns that contain gel just below
#      the wells); lanes are the cells between neighbouring posts inside the body.
#   3. Height: from just above the highest-molecular-weight ladder band (top) to above the
#      dye front -- or just below the lowest ladder band (bottom).
#   4. Tilt: each lane's band centroid is followed down the gel; the lean is fitted as a
#      straight function of x (lanes fan out smoothly), so the lane outlines follow it.
# Returns None when no comb is found (an already-cropped figure), so callers keep their
# usual lane detection.
# ---------------------------------------------------------------------------------------
def _even_run(pk, tol=0.35):
    """Longest run of consecutive peaks with even spacing: (score, run)."""
    pk = np.asarray(pk, dtype=float)
    best = (0.0, [])
    n = len(pk)
    for i in range(n):
        for j in range(i + 3, n + 1):
            run = pk[i:j]
            sp = np.diff(run)
            m = float(np.median(sp))
            if m <= 0 or np.any(np.abs(sp - m) > tol * m):
                break
            cv = float(np.std(sp) / m)
            sc = len(run) * float(np.exp(-3.0 * cv))
            if sc > best[0]:
                best = (sc, list(run))
    return best


def _merge_post_edges(pk):
    """Peaks whose gaps alternate small/large are the two edges of hollow posts: return
    one mark per post (the midpoint of each close pair)."""
    pk = np.asarray(sorted(pk), dtype=float)
    if len(pk) < 6:
        return pk
    gaps = np.diff(pk)
    for off in (0, 1):
        small = gaps[off::2]; large = gaps[1 - off::2]
        if len(small) >= 2 and len(large) >= 2 and np.median(small) < 0.8 * np.median(large):
            out, i = [], 0
            while i < len(pk):
                if i + 1 < len(pk) and (pk[i + 1] - pk[i]) <= 0.5 * (np.median(small) + np.median(large)):
                    out.append(0.5 * (pk[i] + pk[i + 1])); i += 2
                else:
                    out.append(pk[i]); i += 1
            return np.asarray(out)
    return pk


def detect_comb_lanes(sig, min_lanes=3):
    """Lanes of a whole-gel image from its comb wells (see the block comment above).
    sig: 2-D band signal, HIGH where the image is dark (bands, gel material).
    Returns {"quads": [[(x, y) TL, TR, BR, BL], ...], "bounds": [[x0, x1], ...] (at the top),
    "posts": [...], "pitch", "well_y", "top", "bottom", "ladder_lanes" (0-based),
    "tilt_per_px", "score"} in sig pixels, or None."""
    import cv2
    sig = np.asarray(sig, dtype=np.float32)
    H, W = sig.shape
    if H < 60 or W < 60:
        return None
    lo, hi = np.percentile(sig, 1), np.percentile(sig, 99.5)
    if hi - lo <= 1e-9:
        return None
    nsig = np.clip((sig - lo) / (hi - lo), 0.0, 1.0)
    s = min(1.0, 1000.0 / W)
    sm = cv2.resize(nsig, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else nsig
    h, w = sm.shape
    win = max(4, int(0.03 * h))

    def row_peaks(y0, y1):
        p = sm[y0:y1].mean(axis=0).astype(float)
        p = np.minimum(p, np.percentile(p, 95))
        p = gaussian_filter1d(p, 1.5)
        d = p - gaussian_filter1d(p, w / 25.0)
        sd = float(np.std(d)) + 1e-9
        pk, _ = find_peaks(d, prominence=0.5 * sd, distance=max(3, w // 80))
        return pk

    best = (0.0, 0, [])
    # The wells are at the TOP of the gel: when the gel stands out from its surround, search
    # only the rows around its upper edge (a row of bands further down cannot win then).
    y_lo_s, y_hi_s = 0, int(0.65 * h) - win
    try:
        body_ = find_gel_body(nsig)
    except Exception:
        body_ = None
    has_body = bool(body_ and body_.get("fill", 0) >= 0.6 and body_["width"] * body_["height"] < 0.85 * H * W)
    # The gel FILLS the frame (cropped to the gel) when the image border looks like the gel's
    # interior, not like an empty surround.
    _b = max(2, int(0.02 * min(H, W)))
    _border = float(np.median(np.concatenate([nsig[:_b].ravel(), nsig[-_b:].ravel(),
                                              nsig[:, :_b].ravel(), nsig[:, -_b:].ravel()])))
    _inner = float(np.median(nsig[H // 4:3 * H // 4, W // 4:3 * W // 4]))
    _span = float(np.percentile(nsig, 95) - np.percentile(nsig, 5)) + 1e-9
    _p5 = float(np.percentile(nsig, 5))
    # ...and the border is not simply the darkest part of the picture (an empty surround)
    fills = (not has_body) and abs(_inner - _border) < 0.15 * _span and (_border - _p5) > 0.1 * _span
    if os.environ.get("GBA_COMB_DEBUG"):
        print("frame: body %s fills %s (inner %.3f border %.3f span %.3f)" % (has_body, fills, _inner, _border, _span))
    if has_body:
        y_lo_s = max(0, int((body_["y"] - 0.08 * H) * s))
        y_hi_s = max(y_lo_s + win + 2, min(int(0.65 * h) - win, int((body_["y"] + 0.3 * body_["height"]) * s)))
    else:
        # the gel fills the frame (cropped to the gel): wells can only be at the very top
        y_hi_s = max(win + 2, int(0.3 * h) - win)
    cands_ = []
    for y in range(y_lo_s, y_hi_s, max(1, win // 4)):
        pk = _merge_post_edges(row_peaks(y, y + win))
        sc, run = _even_run(pk)
        if len(run) >= 4:
            cands_.append((sc, y, run))
        if sc > best[0]:
            best = (sc, y, run)
    # faint wells: a run over every 2nd / 3rd post can score about as well as the posts
    # themselves -> among the near-best rows take the smallest pitch (the fundamental)
    if cands_:
        top_sc = max(c[0] for c in cands_)
        near = [c for c in cands_ if c[0] >= 0.8 * top_sc]
        best = min(near, key=lambda c: (float(np.median(np.diff(c[2]))), -c[0]))
    score, yb, run = best
    if score < 4.0 or len(run) < 4:
        return None
    pitch = float(np.median(np.diff(run)))
    if pitch < 0.02 * w or pitch > 0.25 * w:
        return None
    # lowest strip that still shows the posts = bottom of the wells
    y_end = yb + win
    for y in range(yb + win // 2, int(0.8 * h) - win, max(2, win // 2)):
        pk = _merge_post_edges(row_peaks(y, y + win))
        sc, r2 = _even_run(pk)
        if sc >= 0.6 * score and r2 and abs(float(np.median(np.diff(r2))) - pitch) <= 0.2 * pitch:
            y_end = y + win
        else:
            break
    # and the highest one: the comb is TALL (wells are deep), unlike a row of bands
    y_start = yb
    for y in range(yb - win // 2, -1, -max(2, win // 2)):
        pk = _merge_post_edges(row_peaks(y, y + win))
        sc, r2 = _even_run(pk)
        if sc >= 0.6 * score and r2 and abs(float(np.median(np.diff(r2))) - pitch) <= 0.2 * pitch:
            y_start = y
        else:
            break
    depth = (y_end - y_start) / float(h)
    # Comb posts are narrow marks (a small part of the lane pitch); in a row of BANDS (a
    # figure already cropped to its lanes) every "post" is a band almost a lane wide.
    p_ = sm[yb:yb + win].mean(axis=0).astype(float)
    p_ = np.minimum(p_, np.percentile(p_, 95))
    d_ = gaussian_filter1d(p_, 1.5) - gaussian_filter1d(p_, w / 25.0)
    try:
        pk_all, _ = find_peaks(d_, prominence=0.5 * (float(np.std(d_)) + 1e-9), distance=max(3, w // 80))
        use = [int(round(x)) for x in run if int(round(x)) in set(pk_all.tolist())]
        if not use:                    # merged (hollow) posts: their edges are narrow anyway
            duty = 0.0
        else:
            wd = peak_widths(d_, np.asarray(use), rel_height=0.5)[0]
            duty = float(np.median(wd)) / pitch
    except Exception:
        duty = 0.0
    if os.environ.get("GBA_COMB_DEBUG"):
        print("comb depth", round(depth, 3), "duty", round(duty, 2), "score", round(score, 2), "posts", len(run))

    posts = np.asarray(run, dtype=float) / s
    pitch_f = pitch / s
    well_y = float(y_end / s)
    # gel body below the wells: columns that contain gel material
    y_a = min(H - 2, int(well_y + 0.02 * H)); y_b = min(H, int(well_y + 0.25 * H))
    # gel material per column = the column's MEDIAN (its background), so bright bands do not
    # decide where the gel is -- empty lanes count as gel too
    colp = gaussian_filter1d(np.median(nsig[y_a:y_b], axis=0).astype(float), max(2.0, pitch_f / 10.0))
    bg = float(np.median(np.concatenate([colp[: max(3, W // 50)], colp[-max(3, W // 50):]])))
    ref_ = float(np.median(colp[int(posts[0]):int(posts[-1]) + 1])) if posts[-1] > posts[0] else float(np.percentile(colp, 75))
    inside = colp > bg + 0.4 * (ref_ - bg)
    idx = np.flatnonzero(inside)
    if idx.size < 3:
        return None
    bx0, bx1 = float(idx[0]), float(idx[-1])
    # A whole-gel picture shows the surround (the gel does not fill the width) or has its
    # wells right at the top. A figure already cropped to its lanes is all gel, and a row
    # of evenly spaced bands lower down can mimic a comb -- not a comb.
    if has_body and (well_y - body_["y"]) > 0.27 * body_["height"]:
        if os.environ.get("GBA_COMB_DEBUG"):
            print("comb rejected: the 'wells' are %.0f%% down the gel body" % (100.0 * (well_y - body_["y"]) / body_["height"]))
        return None
    if fills and well_y > 0.25 * H:
        if os.environ.get("GBA_COMB_DEBUG"):
            print("comb rejected: the gel fills the frame and the 'wells' are not at the top")
        return None
    if fills:
        bx0, bx1 = 0.0, float(W - 1)          # cropped to the gel: every column is gel
    if (bx1 - bx0) > 0.88 * W and well_y > 0.2 * H:
        if os.environ.get("GBA_COMB_DEBUG"):
            print("comb rejected: gel fills the width and the 'wells' are not at the top")
        return None
    # Phase check against the lanes themselves: just below the wells the band columns are
    # the lane centres and the gaps between them the borders. Outlined (hollow) wells make
    # "which marks are posts" ambiguous, so slide the post grid (up to half a pitch) to where
    # cell centres sit on band columns and borders on gaps.
    y_c0 = min(H - 2, int(well_y + 0.02 * H)); y_c1 = min(H, int(well_y + 0.30 * (H - well_y)))
    bandcol = nsig[y_c0:y_c1].astype(float)
    k_top = max(1, int(0.15 * bandcol.shape[0]))
    bandcol = np.partition(bandcol, bandcol.shape[0] - k_top, axis=0)[-k_top:].mean(axis=0)
    bandcol = bandcol - gaussian_filter1d(bandcol, 2.0 * pitch_f)
    bandcol = gaussian_filter1d(bandcol, max(1.0, pitch_f / 12.0))
    xs_in = lambda v: int(np.clip(round(v), 0, W - 1))
    best_sh, best_val = 0.0, None
    # evaluate over the post grid extended across the whole width: the detected run can be
    # a stretch of empty lanes, which says nothing about the phase
    if fills:      # cropped to the gel: judge the phase over every lane of the frame
        _k0 = int(np.floor(posts[0] / pitch_f)); _k1 = int(np.floor((W - 1 - posts[0]) / pitch_f))
        ext_posts = [posts[0] + k * pitch_f for k in range(-_k0, _k1 + 1)]
    else:
        ext_posts = list(posts)
    for sh in np.linspace(-0.5 * pitch_f, 0.5 * pitch_f, 21):
        cen = [0.5 * (a + b) + sh for a, b in zip(ext_posts[:-1], ext_posts[1:])]
        brd = [p_ + sh for p_ in ext_posts]
        val = float(np.mean([bandcol[xs_in(c)] for c in cen]) - np.mean([bandcol[xs_in(b)] for b in brd]))
        if best_val is None or val > best_val + 1e-9 or (abs(val - best_val) <= 1e-9 and abs(sh) < abs(best_sh)):
            best_val, best_sh = val, float(sh)
    if os.environ.get("GBA_COMB_DEBUG"):
        print("phase", round(best_sh, 1), best_val, "posts0", [round(float(p_)) for p_ in posts])
    if best_val is not None and best_val > 0:
        posts = posts + best_sh
    # comb strip: wells (openings) are low, posts high -- an extra cell outside the detected
    # posts is a lane only if the strip shows a well opening in it (not a solid gel wall)
    strip = gaussian_filter1d(nsig[int(yb / s):int(max(yb / s + 2, well_y))].mean(axis=0).astype(float), 1.5)
    post_lv = float(np.median([strip[xs_in(p_ - best_sh)] for p_ in posts]))
    open_lv = float(np.median([strip[xs_in(0.5 * (a + b) - best_sh)] for a, b in zip(posts[:-1], posts[1:])]))

    def _has_well(a, b):
        """An extra cell outside the detected posts is a lane only if it looks like one:
        bands in its centre, clearly more than on its borders (a gel wall or the empty
        margin is flat across)."""
        c = bandcol[xs_in(0.5 * (a + b))]
        e = 0.5 * (bandcol[xs_in(a)] + bandcol[xs_in(b)])
        lane_c = [bandcol[xs_in(0.5 * (p_ + q_))] - 0.5 * (bandcol[xs_in(p_)] + bandcol[xs_in(q_)])
                  for p_, q_ in zip(posts[:-1], posts[1:])]
        ref = float(np.median(lane_c)) if lane_c else 0.0
        return (c - e) >= 0.15 * ref and ref > 0
    # Real wells are OPEN: just above the comb row, between the posts, the picture looks like
    # the surround. A row of evenly spaced bands on a gel with no visible wells mimics a comb,
    # but above it is solid gel. Compare the level above the row with the gel level below it.
    xs_cells = [int(0.5 * (a + b)) for a, b in zip(posts[:-1], posts[1:])]
    if xs_cells:
        ya1 = int(yb / s); ya0 = max(0, ya1 - int(0.06 * H))
        yg0 = min(H - 1, int(well_y + 0.08 * H)); yg1 = min(H, int(well_y + 0.25 * H))
        half_ = max(2, int(0.15 * pitch_f))
        def _lvl(y0_, y1_):
            vals = [float(np.median(nsig[y0_:y1_, max(0, x - half_):min(W, x + half_)])) for x in xs_cells]
            return float(np.median(vals))
        closed_above = False
        if ya1 - ya0 >= 4 and yg1 - yg0 >= 4:
            above, gel_lv = _lvl(ya0, ya1), _lvl(yg0, yg1)
            f_open = (above - bg) / (gel_lv - bg) if abs(gel_lv - bg) > 1e-6 else 1.0
            if os.environ.get("GBA_COMB_DEBUG"):
                print("comb openness: above %.3f gel %.3f surround %.3f -> fraction %.2f" % (above, gel_lv, bg, f_open))
            closed_above = f_open > 0.6
    else:
        closed_above = False
    # all post marks along the comb strip (full resolution): the grid may continue over
    # wells whose lanes are empty -- a post where the next one is expected keeps it going
    try:
        _pk_s = row_peaks(yb, yb + win)
        post_marks = [float(x) / s + best_sh for x in _merge_post_edges(_pk_s)]
    except Exception:
        post_marks = []

    def _post_near(x_):
        return any(abs(m_ - x_) <= 0.25 * pitch_f for m_ in post_marks)
    # extend the post grid across the body
    grid = list(posts)
    x = posts[0] - pitch_f
    while x > bx0 - 0.5 * pitch_f and (fills or _has_well(x, x + pitch_f) or _post_near(x)):
        grid.insert(0, x); x -= pitch_f
    x = posts[-1] + pitch_f
    while x < bx1 + 0.5 * pitch_f and (fills or _has_well(x - pitch_f, x) or _post_near(x)):
        grid.append(x); x += pitch_f
    cells = [(a, b) for a, b in zip(grid[:-1], grid[1:])
             if bx0 + 0.3 * pitch_f <= 0.5 * (a + b) <= bx1 - 0.3 * pitch_f]
    if len(cells) < min_lanes:
        return None
    cells = [(max(0.0, a), min(float(W - 1), b)) for a, b in cells]

    y0s = int(min(H - 2, well_y + 0.01 * H))

    def _reject(lane_bands, counts):
        # ...and the ladder confirms it: above a real comb the ladder has (almost) no bands.
        if closed_above and counts and max(counts) >= 4:
            # only the gel between its top edge and the comb counts: the wells' own edges and the
            # gel's top edge (DNA gels: wells cut into the gel) are not ladder bands
            y_top_comb = int(y_start / s - 0.5 * pitch_f)
            y_from = int(body_["y"] + 0.04 * H) if has_body else 0
            for i in [k for k, c in enumerate(counts) if c >= 0.8 * max(counts)]:
                a_, b_ = cells[i]
                if y_top_comb - y_from < 20:
                    break
                try:
                    up, _ = detect_bands(lane_profile(nsig, int(a_), int(b_), y_from, y_top_comb), is_ladder=True)
                except Exception:
                    up = []
                if len(up) >= 3 and len(up) >= 0.5 * counts[i]:
                    if os.environ.get("GBA_COMB_DEBUG"):
                        print("comb rejected: closed above and ladder lane %d has %d bands above, %d below"
                              % (i + 1, len(up), counts[i]))
                    return True
        return False

    fin = _finish_lanes(nsig, cells, y0s, pitch_f, bx0, bx1, anchor_y=well_y, reject=_reject)
    if fin is None:
        return None
    fin.update({"posts": [float(p) for p in grid], "well_y": well_y, "score": float(score),
                "source": "comb wells"})
    return fin


def _lane_lean(nsig, cells, top, bottom, pitch):
    """How the lanes lean (x shift per px of height), measured directly: for every lane the
    band pattern of the upper half is cross-correlated with that of the lower half within the
    lane's neighbourhood. lean(x) = a + b*x, fitted robustly; 0 when the lanes do not agree
    (straight lanes stay straight)."""
    H, W = nsig.shape
    t, b = int(top), int(bottom)
    if b - t < 40:
        return 0.0, 0.0
    mid = (t + b) // 2
    up = nsig[t:mid].astype(float); lo = nsig[mid:b].astype(float)
    def colprof(blk):
        k = max(1, int(0.2 * blk.shape[0]))
        c = np.partition(blk, blk.shape[0] - k, axis=0)[-k:].mean(axis=0)
        return gaussian_filter1d(c - gaussian_filter1d(c, 2.0 * pitch), max(1.0, pitch / 15.0))
    pu, pl = colprof(up), colprof(lo)
    dy = float((b + mid) / 2.0 - (mid + t) / 2.0)
    xs, leans, wts = [], [], []
    for a_, b_ in cells:
        cx = 0.5 * (a_ + b_); wdt = b_ - a_
        lo_i = int(max(0, cx - 0.8 * wdt)); hi_i = int(min(W, cx + 0.8 * wdt))
        u = pu[lo_i:hi_i]; l_ = pl[lo_i:hi_i]
        if len(u) < 8 or np.std(u) < 1e-4 or np.std(l_) < 1e-4:
            continue
        u = (u - u.mean()) / u.std(); l_ = (l_ - l_.mean()) / l_.std()
        maxs = int(0.35 * wdt); best = (-9.0, 0)
        for sh in range(-maxs, maxs + 1):
            if sh >= 0:
                c = float(np.mean(u[:len(u) - sh] * l_[sh:])) if len(u) - sh > 4 else -9
            else:
                c = float(np.mean(u[-sh:] * l_[:len(l_) + sh])) if len(u) + sh > 4 else -9
            if c > best[0]:
                best = (c, sh)
        if best[0] > 0.5:
            xs.append(cx); leans.append(best[1] / dy); wts.append(best[0])
    if len(leans) < 4:
        return 0.0, 0.0
    xs = np.asarray(xs); ln = np.asarray(leans); wv = np.asarray(wts)
    med = float(np.median(ln)); mad = float(np.median(np.abs(ln - med))) + 1e-4
    keep = np.abs(ln - med) <= 3.0 * mad + 0.01
    if keep.sum() < 4:
        return 0.0, 0.0
    # one common lean (a tilted gel); the x-dependent part was too noisy to trust -- fanning
    # lanes are handled by the ladder refinement instead
    lean0 = float(np.median(ln[keep]))
    spread = float(np.median(np.abs(ln[keep] - lean0)))
    # straight lanes, or lanes that disagree: keep them upright
    if abs(lean0) * dy * 2 < 0.06 * pitch or spread > 0.6 * abs(lean0):
        return 0.0, 0.0
    return lean0, 0.0


def _finish_lanes(nsig, cells, y0s, pitch_f, bx0, bx1, anchor_y=None, reject=None):
    """Shared by the comb and the gel-body routes: ladders, lane height (top ladder band to the
    dye front), ladder refinement between end ladders, lean, outlines."""
    H, W = nsig.shape
    lane_bands = []
    for a, b in cells:
        prof = lane_profile(nsig, int(a), int(b), y0s, H)
        try:
            bands, _ = detect_bands(prof, is_ladder=True)
        except Exception:
            bands = []
        lane_bands.append(sorted(y0s + bb["y"] for bb in bands))
    counts = [len(bb) for bb in lane_bands]
    if reject is not None and reject(lane_bands, counts):
        return None
    if not counts or max(counts) < 3:
        top, bottom, ladders = y0s, H - 1, []
    else:
        mx = max(counts)
        ladders = [i for i, c in enumerate(counts) if c >= max(4, 0.8 * mx)]
        if len(ladders) > 2:
            # Dense sample lanes can have nearly as many bands as a ladder. Ladders usually
            # sit at the ends of the gel: keep the end lanes among the candidates, else the two
            # richest band patterns.
            n_c = len(cells)
            ends = [i for i in ladders if i in (0, n_c - 1)]
            if ends:
                ladders = sorted(ends)
            else:
                ladders = sorted(sorted(ladders, key=lambda i: -counts[i])[:2])
        lad = [lane_bands[i] for i in ladders]
        sp = float(np.median(np.concatenate([np.diff(l_) for l_ in lad if len(l_) > 1]))) if lad else 20.0
        def _run(ys_):
            ys_ = sorted(ys_)
            if len(ys_) < 3:
                return ys_
            typ = float(np.median(np.diff(ys_)))
            runs, cur = [], [ys_[0]]
            for a_, b_ in zip(ys_[:-1], ys_[1:]):
                if b_ - a_ > 5.0 * typ:     # only a really isolated mark (gel edge) is cut off
                    runs.append(cur); cur = []
                cur.append(b_)
            runs.append(cur)
            return max(runs, key=len)
        samples = [i for i in range(len(cells)) if i not in ladders]
        # dye front: a band row in the lower gel shared by most SAMPLE lanes
        dye = None
        low = sorted(y for i in samples for y in lane_bands[i] if y > y0s + 0.55 * (H - y0s))
        tol = max(8.0, 0.01 * H)
        for y in low:
            n_with = sum(1 for i in samples if any(abs(v - y) <= 2 * tol for v in lane_bands[i]))
            if samples and n_with >= max(3, int(0.7 * len(samples))):
                dye = y; break
        lad = [_run([v for v in lane_bands[i] if dye is None or v < dye - tol]) for i in ladders]
        lad = [l_ for l_ in lad if l_]
        if not lad:
            lad = [lane_bands[i] for i in ladders if len(lane_bands[i])]
        if lad:
            first = min(l_[0] for l_ in lad)
            top = max(float(y0s), first - 0.8 * sp)
            last = max(l_[-1] for l_ in lad)
            bottom = min(float(H - 1), (0.5 * (dye + last)) if dye is not None else last + 0.8 * sp)
            if bottom - top < 0.2 * H:
                top, bottom = float(y0s), float(H - 1)
        else:                       # ladder lanes without any band: keep the whole gel height
            top, bottom = float(y0s), float(H - 1)

    # Refinement from the ladders (band level): lanes often fan out below the wells, so
    # the comb pitch alone can add or drop a lane. With a ladder at each end of the gel,
    # the lanes are the band columns between the two ladders (gaps of two spacings are
    # empty lanes), measured where the bands are.
    refined = False
    lad_cols = []
    try:
        y_t, y_b = int(top), int(bottom)
        raw_cols = [c for c in find_ladder_columns(nsig[y_t:y_b])
                    if bx0 - 0.3 * pitch_f <= c["x"] <= bx1 + 0.3 * pitch_f]
        merged_ = []
        cmid = 0.5 * (bx0 + bx1)
        for c in sorted(raw_cols, key=lambda c: c["x"]):     # one ladder = one column
            if merged_ and c["x"] - merged_[-1]["x"] < 1.0 * pitch_f:
                # two "ladders" within one lane: the outer one is the gel wall -> keep the inner
                if abs(c["x"] - cmid) < abs(merged_[-1]["x"] - cmid):
                    merged_[-1] = c
            else:
                merged_.append(c)
        mxb = max([c["bands"] for c in merged_] or [0])
        lad_cols = [c["x"] for c in merged_ if c["bands"] >= 0.85 * mxb]
        cols_ = [c["x"] for c in merged_]
        span_ = bx1 - bx0
        if os.environ.get("GBA_COMB_DEBUG"):
            print("refine: body", int(bx0), int(bx1), "ladder cols", cols_, "cells", len(cells))
        if len(lad_cols) >= 2 and lad_cols[0] <= bx0 + 0.3 * span_ and lad_cols[-1] >= bx1 - 0.3 * span_:
            xl_, xr_ = float(lad_cols[0]), float(lad_cols[-1])
            # The lanes between (and including) the two ladders, found where the bands are,
            # with the application's own lane detector (Supplementary Note 1). Used when its
            # layout is regular and agrees with the comb within one lane; else the comb stays.
            a0 = int(max(0, xl_ - 0.6 * pitch_f)); a1 = int(min(W, xr_ + 0.6 * pitch_f))
            res_ = detect_lanes(nsig[y_t:y_b, a0:a1])
            bnds = [[float(u) + a0, float(v) + a0] for u, v in (res_.get("bounds") or [])]
            if os.environ.get("GBA_COMB_DEBUG"):
                print("refine: detect_lanes", len(bnds), res_.get("method"), "comb cells", len(cells))
            harmonic = any(abs(len(bnds) - k * len(cells)) <= 1 for k in (2, 3))
            if (len(bnds) >= 3 and not lane_layout_warning(bnds)
                    and (abs(len(bnds) - len(cells)) <= 1 or harmonic)):
                cells = [(max(0.0, u), min(float(W - 1), v)) for u, v in bnds]
                ladders = sorted(set(int(np.argmin([abs(0.5 * (u + v) - c_) for u, v in cells]))
                                     for c_ in lad_cols))
                refined = True
        if not refined and len(cells) <= 6:
            # few, wide "lanes": the comb may have locked onto every 2nd / 3rd post -- check
            # the band columns across the whole gel body
            a0 = int(max(0, bx0)); a1 = int(min(W, bx1))
            res_ = detect_lanes(nsig[y_t:y_b, a0:a1])
            bnds = [[float(u) + a0, float(v) + a0] for u, v in (res_.get("bounds") or [])]
            if (len(bnds) >= 3 and not lane_layout_warning(bnds)
                    and any(abs(len(bnds) - k * len(cells)) <= 1 for k in (2, 3))):
                cells = [(max(0.0, u), min(float(W - 1), v)) for u, v in bnds]
                refined = True
                lane_bands = []
    except Exception:
        pass

    # Lean (the first method, which the user prefers): follow each lane's band centroid down
    # the gel and fit lean = alpha + beta * x, so the lane outlines bend with a tilted or fanning gel.
    ys = np.linspace(top, bottom, 9)
    xs_c, slopes, wts = [], [], []
    for a, b in cells:
        cx = 0.5 * (a + b); half = 0.7 * (b - a)
        py, px, pw = [], [], []
        for y_lo, y_hi in zip(ys[:-1], ys[1:]):
            lo_ = int(max(0, cx - half)); hi_ = int(min(W, cx + half + 1))
            prof = nsig[int(y_lo):int(y_hi), lo_:hi_].mean(axis=0)
            prof = prof - prof.min()
            t_ = float(prof.sum())
            if t_ <= 1e-6:
                continue
            py.append(0.5 * (y_lo + y_hi)); px.append(float((np.arange(lo_, hi_) * prof).sum() / t_)); pw.append(t_)
        if len(py) >= 4:
            try:
                m_, _c = np.polyfit(py, px, 1, w=np.sqrt(pw))
                slopes.append(float(m_)); xs_c.append(cx); wts.append(float(np.sum(pw)))
            except Exception:
                pass
    alpha = beta = 0.0
    if len(slopes) >= 3:
        sl = np.clip(np.asarray(slopes), -0.15, 0.15)
        xc = np.asarray(xs_c); wv = np.asarray(wts)
        try:
            beta, alpha = np.polyfit(xc, sl, 1, w=np.sqrt(wv))
            res = sl - (alpha + beta * xc)
            keep = np.abs(res) <= max(0.01, 2.5 * float(np.median(np.abs(res))))
            if keep.sum() >= 3:
                beta, alpha = np.polyfit(xc[keep], sl[keep], 1, w=np.sqrt(wv[keep]))
        except Exception:
            alpha = beta = 0.0
    lean = lambda x_: float(np.clip(alpha + beta * x_, -0.12, 0.12))

    y_anchor = 0.5 * (top + bottom) if (refined or anchor_y is None) else anchor_y

    def bx(x_, y_):                     # a lane border at height y_ (anchored at the wells,
        return float(np.clip(x_ + lean(x_) * (y_ - y_anchor), 0, W - 1))   # or mid-gel)
    quads = [[(bx(a, top), top), (bx(b, top), top), (bx(b, bottom), bottom), (bx(a, bottom), bottom)]
             for a, b in cells]
    return {"quads": quads, "bounds": [[q[0][0], q[1][0]] for q in quads], "pitch": pitch_f,
            "top": float(top), "bottom": float(bottom), "ladder_lanes": ladders,
            "tilt_per_px": [float(alpha), float(beta)], "refined_by_ladders": bool(refined),
            "body_x": [bx0, bx1]}


def _detect_gel_lanes_wells(sig, min_lanes=3):
    """Lanes of a WHOLE-gel image. 1) From the comb wells (detect_comb_lanes). 2) If no comb
    is visible (faint wells, blots, DNA gels with no well row), from the gel body: the gel is
    found against its surround and the lanes are detected inside it with the application's
    lane detector, then given the same height (top ladder band to dye front) and lean.
    Returns the detect_comb_lanes dict (with "source") or None for an image that is already
    cropped to its lanes / no clear gel."""
    r = detect_comb_lanes(sig, min_lanes=min_lanes)
    if r:
        return r
    sig = np.asarray(sig, dtype=np.float32)
    H, W = sig.shape
    lo, hi = np.percentile(sig, 1), np.percentile(sig, 99.5)
    if hi - lo <= 1e-9:
        return None
    nsig = np.clip((sig - lo) / (hi - lo), 0.0, 1.0)
    body = find_gel_body(nsig)
    if not body or body.get("fill", 0) < 0.6 or body["width"] * body["height"] > 0.8 * H * W:
        if os.environ.get("GBA_COMB_DEBUG"):
            print("body route: no separate gel body", body)
        return None
    x0, y0 = int(body["x"]), int(body["y"]); x1 = min(W, x0 + int(body["width"])); y1 = min(H, y0 + int(body["height"]))
    # keep the band area: the rows of the body that carry band signal (no comb, no gel foot)
    res = detect_lanes(nsig[y0:y1, x0:x1])
    bnds = [[float(u) + x0, float(v) + x0] for u, v in (res.get("bounds") or [])]
    if os.environ.get("GBA_COMB_DEBUG"):
        print("body route: body", body, "lanes", len(bnds), res.get("method"), "warn", lane_layout_warning(bnds) if bnds else None)
    if len(bnds) < min_lanes or lane_layout_warning(bnds):
        return None
    pitch = float(np.median([v - u for u, v in bnds]))
    fin = _finish_lanes(nsig, [(u, v) for u, v in bnds], y0 + int(0.01 * H), pitch, float(x0), float(x1))
    if fin is None:
        return None
    fin.update({"source": "gel body", "well_y": float(y0), "score": 0.0, "posts": []})
    return fin


# ---------------------------------------------------------------------------------------
# Whole-gel lanes from the BANDS themselves (v9.9.1, final). Every band is a short horizontal
# stroke (a ridge of the band signal down the column, so vertical smears and the ladder's
# continuous signal do not join strokes; strokes spanning several lanes are split at their
# gaps). Junk is dropped by shape (bands are wide and flat, about one lane wide), strokes are
# sheared by the lean that stacks them into the sharpest columns, the columns are the lanes
# (empty lanes fill wide gaps), and the lanes run over the band zone. The result is compared
# with the comb-wells / gel-body layout and the layout that holds the bands better is used.
# ---------------------------------------------------------------------------------------

def band_blobs(nsig):
    """Band strokes: (cx, cy, x0, x1, y0, y1, w, strength). Bands are horizontal RIDGES of the
    band signal (a peak down each column), so vertical smears and ladders' continuous signal do
    not join strokes; a stroke spanning several lanes is split at its column minima."""
    import cv2
    from scipy.ndimage import gaussian_filter
    from scipy.signal import find_peaks
    H, W = nsig.shape
    s = min(1.0, 1200.0 / max(H, W))
    sm = cv2.resize(nsig.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else nsig.astype(np.float32)
    h, w = sm.shape
    sg = max(1.5, 0.004 * h)
    rid = -gaussian_filter(sm, sigma=(sg, 1.0), order=(2, 0))
    rid[rid < 0] = 0
    v = rid[rid > 0]
    if v.size < 100:
        return [], s
    med = float(np.median(v)); mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-9
    m = (rid > med + 4.0 * mad).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    raw = []
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if bw < max(6, 0.012 * w) or bh > 0.08 * h:
            continue
        raw.append((x, y, bw, bh, i))
    if not raw:
        return [], s
    wmed0 = float(np.median([r[2] for r in raw]))
    out = []
    for x, y, bw, bh, i in raw:
        msk = lab[y:y + bh, x:x + bw] == i
        colw = (rid[y:y + bh, x:x + bw] * msk).sum(axis=0)
        pieces = [(0, bw)]
        if bw > 1.6 * wmed0:
            c = gaussian_filter1d(colw, 1.5)
            pk, _ = find_peaks(-c, distance=max(3, int(0.6 * wmed0)), prominence=0.15 * float(c.max()))
            cuts = [0] + [int(p_) for p_ in pk] + [bw]
            pieces = [(a, b_) for a, b_ in zip(cuts[:-1], cuts[1:]) if b_ - a >= max(6, 0.4 * wmed0)]
        for a, b_ in pieces:
            sub = msk[:, a:b_]; ys, xs = np.nonzero(sub)
            if xs.size == 0: continue
            wt = rid[y + ys, x + a + xs]
            cx = float((xs + x + a) @ wt / wt.sum()); cy = float((ys + y) @ wt / wt.sum())
            out.append((cx / s, cy / s, (x + a) / s, (x + b_) / s, (y + ys.min()) / s, (y + ys.max() + 1) / s,
                        (b_ - a) / s, float(wt.sum())))
    return out, s

def detect_band_lanes(sig, min_lanes=3):

    import cv2
    sig = np.asarray(sig, np.float32); H, W = sig.shape
    lo, hi = np.percentile(sig, 1), np.percentile(sig, 99.5)
    if hi - lo < 1e-9: return None
    ns = np.clip((sig - lo) / (hi - lo), 0, 1)
    blobs, _ = band_blobs(ns)
    if len(blobs) < 6: return None
    b = np.array(blobs)
    hgt = np.maximum(1.0, b[:, 5] - b[:, 4])
    asp = b[:, 6] / hgt
    flat = asp >= 3.0
    if flat.sum() < 6: return None
    # typical band width from the strongest flat strokes
    strong = flat & (b[:, 7] >= np.percentile(b[flat, 7], 50))
    wmed = float(np.median(b[strong, 6]))
    keep = (asp >= 2.5) & (b[:, 6] >= 0.4 * wmed) & (b[:, 6] <= 1.7 * wmed)
    keep &= (b[:, 1] > 0.05 * H) & (b[:, 1] < 0.97 * H)       # not the frame edge / comb strip
    keep &= (b[:, 0] > 0.02 * W) & (b[:, 0] < 0.98 * W)
    b = b[keep]
    if len(b) < 6: return None
    wmed = float(np.median(b[:, 6])); ymid = float(np.median(b[:, 1]))
    # lean: the shear that stacks the strokes into the sharpest columns
    bins = max(2.0, wmed / 6.0)
    best = (-1, 0.0)
    for ln in np.arange(-0.15, 0.1501, 0.0025):
        xs = b[:, 0] - ln * (b[:, 1] - ymid)
        hst, _ = np.histogram(xs, bins=np.arange(0, W + bins, bins), weights=np.sqrt(b[:, 7]))
        hst = gaussian_filter1d(hst.astype(float), 1.0)
        sc = float(np.sum(hst ** 2))
        if sc > best[0] * 1.0005: best = (sc, float(ln))
    lean = best[1]
    xs = b[:, 0] - lean * (b[:, 1] - ymid)
    order = np.argsort(xs); xs_s = xs[order]; bs = b[order]
    clusters = [[0]]
    for i in range(1, len(xs_s)):
        if xs_s[i] - xs_s[clusters[-1][-1]] <= 0.45 * wmed: clusters[-1].append(i)
        else: clusters.append([i])
    cents = []
    cl_str = [float(np.sum(np.sqrt(bs[c, 7]))) for c in clusters]
    ref = float(np.median([v for v, c in zip(cl_str, clusters) if len(c) >= 2] or [max(cl_str)]))
    for c, v in zip(clusters, cl_str):
        if len(c) < 2 or v < 0.12 * ref:
            continue                                   # a lone speck / a few faint marks
        wts = np.sqrt(bs[c, 7]); cents.append((float(np.average(xs_s[c], weights=wts)), len(c), c))
    if len(cents) < min_lanes: return None
    cx = [c[0] for c in cents]
    pitch = float(np.median(np.diff(cx)))
    if pitch < 0.6 * wmed: return None
    full = [cx[0]]; nb = [cents[0][1]]
    for c, (x_, n_, _) in zip(cx[1:], cents[1:]):
        k = int(round((c - full[-1]) / pitch))
        for j in range(1, k): full.append(full[-1] + (c - full[-1]) / (k - j + 1)); nb.append(0)
        full.append(c); nb.append(n_)
    half = min(0.5 * pitch, 0.6 * wmed + 0.1 * pitch)
    mids = [0.5 * (u + v) for u, v in zip(full[:-1], full[1:])]
    edges = [full[0] - max(half, 0.5 * pitch)] + mids + [full[-1] + max(half, 0.5 * pitch)]
    cells = [(max(0.0, u), min(W - 1.0, v)) for u, v in zip(edges[:-1], edges[1:])]
    # vertical extent: where the strokes of the lanes are, ignoring stray marks far from them
    in_lane = np.zeros(len(bs), bool)
    for _x, _n, c in cents:
        in_lane[c] = True
    yy = np.sort(bs[in_lane, 1]); gaps = np.diff(yy) if len(yy) > 1 else np.array([])
    typ = float(np.median(gaps)) if gaps.size else 0.0
    # cut off isolated stragglers at either end (gap > 6x the typical stroke spacing)
    lo_i, hi_i = 0, len(yy) - 1
    while lo_i < hi_i and gaps.size and yy[lo_i + 1] - yy[lo_i] > max(6 * typ, 0.12 * H):
        lo_i += 1
    while hi_i > lo_i and gaps.size and yy[hi_i] - yy[hi_i - 1] > max(6 * typ, 0.12 * H):
        hi_i -= 1
    y_lo, y_hi = float(yy[lo_i]), float(yy[hi_i])
    sel = in_lane & (bs[:, 1] >= y_lo) & (bs[:, 1] <= y_hi)
    top = max(0.0, float(np.min(bs[sel, 4])) - 0.25 * wmed)
    bot = min(H - 1.0, float(np.max(bs[sel, 5])) + 0.25 * wmed)
    # lanes with no stroke inside the band zone at the outer edges are not lanes
    while len(full) > min_lanes and nb[-1] == 0: full.pop(); nb.pop()
    while len(full) > min_lanes and nb[0] == 0: full.pop(0); nb.pop(0)
    # ladder: many strokes spread over the lane height; ladders sit at the ends of the gel
    spread = []
    yrng = max(1.0, float(np.max(b[:, 1]) - np.min(b[:, 1])))
    lane_of = np.array([int(np.argmin([abs(x_ - f) for f in full])) for x_ in xs])
    for i in range(len(full)):
        ys_ = np.sort(b[lane_of == i, 1])
        distinct = len(ys_) if len(ys_) < 2 else 1 + int(np.sum(np.diff(ys_) > 0.012 * yrng))
        cover = (ys_[-1] - ys_[0]) / yrng if len(ys_) > 1 else 0.0
        spread.append(distinct * (0.5 + cover))
    mx = max(spread)
    lad = [i for i, v in enumerate(spread) if v >= 0.6 * mx and v >= 4]
    ends = [i for i in lad if i in (0, len(full) - 1)]
    if ends:
        lad = ends
    elif len(lad) > 2:
        lad = sorted(sorted(lad, key=lambda i: -spread[i])[:2])
    # ladder lanes: the most bands down the lane (the app's band detector), at the ends preferred
    try:
        y0b, y1b = int(top), int(bot) + 1
        cnt = []
        for a_, c_ in cells:
            m_ = 0.5 * (a_ + c_)
            prof = lane_profile(ns, int(m_ - 0.3 * (c_ - a_)), int(m_ + 0.3 * (c_ - a_)) + 1, y0b, y1b)
            bnd, _ = detect_bands(prof, is_ladder=True)
            cnt.append(len(bnd))
        mxc = max(cnt)
        cand = [i for i, v in enumerate(cnt) if v >= max(4, 0.75 * mxc)]
        ends = [i for i in cand if i in (0, len(cells) - 1)]
        lad = ends if ends else sorted(sorted(cand, key=lambda i: -cnt[i])[:2])
    except Exception:
        pass
    bx = lambda x_, y_: float(np.clip(x_ + lean * (y_ - ymid), 0, W - 1))
    quads = [[(bx(a, top), top), (bx(c, top), top), (bx(c, bot), bot), (bx(a, bot), bot)] for a, c in cells]
    return {"quads": quads, "bounds": [[q[0][0], q[1][0]] for q in quads], "pitch": pitch, "top": top,
            "bottom": bot, "ladder_lanes": lad, "tilt_per_px": [lean, 0.0], "source": "bands",
            "well_y": top, "score": 0.0, "posts": [], "n_blobs": int(len(b)),
            "strokes": [tuple(map(float, r)) for r in b], "band_width": wmed,
            "empty_lanes": int(sum(1 for n_ in nb if n_ == 0))}


def detect_band_lanes_in_gel(sig, find_gel_body=None, min_lanes=3):
    """Run detect_band_lanes inside the gel body when the image shows a surround."""
    sig = np.asarray(sig, np.float32); H, W = sig.shape
    x0 = y0 = 0; sub = sig
    if find_gel_body is not None:
        lo, hi = np.percentile(sig, 1), np.percentile(sig, 99.5)
        ns = np.clip((sig - lo) / max(hi - lo, 1e-9), 0, 1)
        try:
            body = find_gel_body(ns)
        except Exception:
            body = None
        if body and body.get("fill", 0) >= 0.6 and body["width"] * body["height"] < 0.85 * H * W:
            x0, y0 = int(body["x"]), int(body["y"])
            sub = sig[y0:min(H, y0 + int(body["height"])), x0:min(W, x0 + int(body["width"]))]
    r = detect_band_lanes(sub, min_lanes=min_lanes)
    if r is None or (x0 == 0 and y0 == 0):
        return r
    r["quads"] = [[(x + x0, y + y0) for x, y in q] for q in r["quads"]]
    r["bounds"] = [[q[0][0], q[1][0]] for q in r["quads"]]
    r["top"] += y0; r["bottom"] += y0; r["well_y"] += y0
    r["strokes"] = [(cx + x0, cy + y0, a + x0, c + x0, d + y0, e + y0, w, st)
                    for cx, cy, a, c, d, e, w, st in r["strokes"]]
    return r


def lane_fit_score(result, blobs):
    """How well a lane layout explains the band strokes: weighted share of strokes whose centre
    sits in the middle 70 % of a lane (at its own height, lean included), minus a penalty for
    lanes without strokes and for strokes cut by a border."""
    if not result or not blobs:
        return -1.0
    tot = 0.0; good = 0.0
    quads = result["quads"]
    has = [0] * len(quads)
    for cx, cy, x0, x1, y0, y1, w, st in blobs:
        wt = np.sqrt(st); tot += wt
        for k, q in enumerate(quads):
            (tlx, ty), (trx, _), (brx, by), (blx, _) = q
            if not (ty - 5 <= cy <= by + 5):
                continue
            f = 0.0 if by == ty else (cy - ty) / (by - ty)
            L = tlx + (blx - tlx) * f; R = trx + (brx - trx) * f
            if L <= cx <= R:
                wid = max(1.0, R - L)
                if abs(cx - 0.5 * (L + R)) <= 0.35 * wid:
                    good += wt
                has[k] += 1
                break
    if tot <= 0:
        return -1.0
    empty = sum(1 for h in has if h == 0)
    return good / tot - 0.04 * empty


def band_lanes_plausible(r):
    """A band-stroke layout is usable: >= 3 lanes, lane pitch 0.9-2.3 band widths, few empty lanes."""
    return bool(r) and len(r["quads"]) >= 3 and 0.9 <= r["pitch"] / max(1.0, r["band_width"]) <= 2.3 \
        and r["empty_lanes"] <= max(1, 0.3 * len(r["quads"]))


def choose_lanes(sig, comb_fn=None, body_fn=None):
    """Best whole-gel lane layout: the band-stroke layout or the wells / gel-body layout."""
    B_ = detect_band_lanes_in_gel(sig, body_fn or find_gel_body)
    C_ = (comb_fn or _detect_gel_lanes_wells)(sig)
    okB = bool(B_) and len(B_["quads"]) >= 3 and 0.9 <= B_["pitch"] / max(1.0, B_["band_width"]) <= 2.3 \
        and B_["empty_lanes"] <= max(1, 0.3 * len(B_["quads"]))
    if not okB:
        return C_, ("wells/body" if C_ else None), None
    if C_ and C_.get("body_x"):
        bx0_, bx1_ = C_["body_x"]; p_ = B_["pitch"]
        keepq = [k for k, q in enumerate(B_["quads"])
                 if bx0_ - 0.5 * p_ <= 0.25 * (q[0][0] + q[1][0] + q[2][0] + q[3][0]) <= bx1_ + 0.5 * p_]
        if len(keepq) >= 3 and len(keepq) < len(B_["quads"]):
            B_["quads"] = [B_["quads"][k] for k in keepq]
            B_["bounds"] = [[q[0][0], q[1][0]] for q in B_["quads"]]
            B_["ladder_lanes"] = [keepq.index(k) for k in B_["ladder_lanes"] if k in keepq]
    if not C_:
        return B_, "bands", None
    st = B_["strokes"]
    sb, sc = lane_fit_score(B_, st), lane_fit_score(C_, st)
    return (B_, "bands", (sb, sc)) if sb >= sc else (C_, "wells/body", (sb, sc))



def detect_gel_lanes(sig, min_lanes=3):
    r, src, _sc = choose_lanes(sig)
    if r is not None:
        r["source"] = "bands" if src == "bands" else r.get("source", "comb wells")
    return r
