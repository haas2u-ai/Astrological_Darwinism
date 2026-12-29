#!/usr/bin/env python3
"""
Two waves out of Africa on the Great Year clock, 140,000 years ago to
30,000 years from now (version 6, the model of the film "Two waves out of
Africa on the Great Year clock - 140 ky to +30 ky.mp4" of 19 December 2026).

One self-contained file: the precession model, the out-of-Africa front model
and Paul de Haas's two-wave scenario, merged from precession_model.py,
out_of_africa_model.py, great_years_timeline.py and
two_wave_out_of_africa_great_years.py. The crop drawings are built in.

The cycle
---------
The Great Year is the vernal point's circle on the ecliptic (precession
50.29"/yr, IAU 2006; one turn 25,772 years), divided into 12 equal parts of
30 degrees. The parts are anchored on the Dendera zodiac (Louvre), dated by
its eclipses to about 50 BC: then the vernal point stands at 0 degrees of
equal Aries. Peak Leo is the middle of the equal Leo part (89.1, 63.3, 37.5,
11.7 ky BP), peak Aquarius the middle of the equal Aquarius part (76.2,
50.4, 24.6 ky BP; 1.1 ky from now). The IAU constellations are shown as the
projection of the same circle on today's sky. The phase dates (86.5, 74,
62, 55, 40, 30, 15, 5 ky BP) are Paul de Haas's.

The map
-------
A 0.5-degree land grid. Each land cell belongs to a zone that opens when its
barrier is crossed and has a travel speed; the front is a shortest-path
calculation from the African refugia (140 ky BP), along coasts from 60 ky BP
and across the open sea from 3.5 ky BP. Each region keeps the colour of the
phase in which it was first reached.
  * Wave 1, a small coastal forerunner, leaves the Bab-el-Mandeb at peak
    Aquarius 74 ky BP and follows the coasts to Wallacea (Muna, ~67.5) and
    Sahul (Madjedbebe, ~65). Wave 2, the lasting one, displaces it.
  * Wave 2: Levant and Persia ~60 (Neanderthal mixing), expansions 55-40.
  * Europe: pioneers 47-40 ky BP (faint layer) die out by the Campanian
    Ignimbrite eruption (~39.8); lasting settlement from ~38.
  * Siberia: north of ~55 N from ~45 (Ust'-Ishim), Arctic hunting forays,
    Arctic Siberia from ~33 (Yana); the far north is left in the ice-age
    peak from 26 ky BP and resettled from ~16.
  * Americas: Beringia ~24, a standstill to ~16, pioneers south of the ice
    ~22-21 (White Sands) who fade, then down the Pacific coast from ~16
    (Chile ~14) and through the ice-free corridor from ~13.5.
  * Farming: wheat 11.5, rice and maize 9, potatoes 8 ky BP (drawings from
    Fig 18 of "Astrological Darwinism"); the high Arctic ~5; the remote
    Pacific from 3.2; Madagascar ~1.5; Polynesian contact with South
    America ~AD 1150-1200 brings the sweet potato (kumara) to New Zealand
    (~AD 1300).

Usage
-----
    python two_waves_v6.py -o film.mp4                 # the film (~3 min with 4 cores)
    python two_waves_v6.py --still -60 -o frame.png    # one frame, ky from present
    python two_waves_v6.py --report                    # model dates against site dates
    python two_waves_v6.py --rebuild --report          # recompute the map caches
Needs Python 3, numpy, matplotlib and ffmpeg on the PATH. The first run
downloads the Natural Earth coastline (ne_50m_land.geojson, ~1.6 MB) and
computes the map model (about half a minute); both are cached next to this
file (two_waves_v6_*.npz).
"""

import argparse
import base64
import heapq
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import urllib.request
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ===========================================================================
# 1. Precession of the equinoxes (from precession_model.py)
# ===========================================================================
# Earth's axis turns westward round the ecliptic pole at the IAU 2006 rate in
# longitude, 5028.796195" per Julian century (~50.29"/yr): one Great Year is
# ~25,772 years. Stars are fixed in the J2000 ecliptic frame, so the vernal
# point (the Sun's place at the March equinox) stands at longitude -p*t.
P_ARCSEC_PER_YEAR = 5028.796195 / 100.0
P_DEG_PER_YEAR = P_ARCSEC_PER_YEAR / 3600.0
GREAT_YEAR = 360.0 / P_DEG_PER_YEAR              # ~25,772 years
J2000 = 2000.0
PRESENT = 2026

# IAU constellation boundaries on the J2000 ecliptic: where each zodiac
# constellation begins, going eastward (Delporte 1930 boundaries).
ZODIAC = [  # (name, symbol, start longitude)
    ("Aries",       "\u2648", 29.09),
    ("Taurus",      "\u2649", 53.47),
    ("Gemini",      "\u264A", 90.43),
    ("Cancer",      "\u264B", 118.26),
    ("Leo",         "\u264C", 138.18),
    ("Virgo",       "\u264D", 174.15),
    ("Libra",       "\u264E", 218.14),
    ("Scorpius",    "\u264F", 241.14),
    ("Ophiuchus",   "Oph",    247.70),
    ("Sagittarius", "\u2650", 266.62),
    ("Capricornus", "\u2651", 299.73),
    ("Aquarius",    "\u2652", 327.67),
    ("Pisces",      "\u2653", 351.66),
]


def precession_angle(year):
    """Accumulated precession since J2000 in degrees (westward)."""
    return P_DEG_PER_YEAR * (year - J2000)


def vernal_longitude(year):
    """J2000 ecliptic longitude of the vernal equinox (Sun's place at the March equinox)."""
    return (-precession_angle(year)) % 360


def constellation_at(lam):
    """Index into ZODIAC of the IAU constellation holding ecliptic longitude lam."""
    lam %= 360
    for i, (name, sym, start) in enumerate(ZODIAC):
        end = ZODIAC[(i + 1) % len(ZODIAC)][2]
        if (start <= lam < end) if start < end else (lam >= start or lam < end):
            return i
    return len(ZODIAC) - 1


def year_for_vernal_longitude(lam, near_year):
    """Year closest to near_year at which the vernal point sits at longitude lam."""
    t0 = J2000 - (lam % 360) / P_DEG_PER_YEAR
    k = round((near_year - t0) / GREAT_YEAR)
    return t0 + k * GREAT_YEAR


def age_mid_years(i_const, y0, y1):
    """Calendar years when the vernal point is mid-way through ZODIAC[i_const] (IAU borders)."""
    start = ZODIAC[i_const][2]
    end = ZODIAC[(i_const + 1) % len(ZODIAC)][2]
    if end < start:
        end += 360
    mid = ((start + end) / 2) % 360
    y = year_for_vernal_longitude(mid, y0)
    while y > y0 - GREAT_YEAR:
        y -= GREAT_YEAR
    out = []
    while y < y1 + 1:
        if y >= y0 - 3000:
            out.append(y)
        y += GREAT_YEAR
    return out


def fmt_year(y):
    y = int(round(y))
    return f"AD {y:,}" if y >= 1 else f"{1 - y:,} BC"


# Colours and frame size
BG = "#0b1020"
INK = "#e8ecf4"
MUTED = "#7f8aa3"
FAINT = "#2a3350"
SUN = "#ffd84d"
AGE_COLORS = ["#c0504d", "#9bbb59", "#e6b85c", "#5b9bd5", "#ff8c3a", "#8ec07c", "#b39ddb",
              "#d46a8c", "#7a8290", "#a0763c", "#6a8fbf", "#3fb6c6", "#5e7fd6"]
W, H, DPI = 1920, 1080, 100


class WheelScene:
    """The 1920x1080 figure with the zodiac wheel (IAU constellations, the
    equinox Sun) at the top right and the year counter; TwoWaveScene adds the
    map, the phase card and the timeline."""

    WHEEL_RECT = [0.725, 0.605, 0.255, 0.283]

    def __init__(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Wedge
        self.plt = plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
        self.fig = fig
        tfs = 13
        ax = fig.add_axes(self.WHEEL_RECT)
        ax.set_xlim(-1.32, 1.32); ax.set_ylim(-1.32, 1.42); ax.set_aspect("equal"); ax.axis("off")
        self.ax_wheel = ax
        ax.text(0, 1.38, "The equinox Sun drifts back through the zodiac", ha="center",
                fontsize=tfs, color=INK, weight="bold")
        r0, r1 = 0.78, 1.08
        self.wedges = []
        for i, (name, sym, start) in enumerate(ZODIAC):
            end = ZODIAC[(i + 1) % len(ZODIAC)][2]
            if end < start:
                end += 360
            w = Wedge((0, 0), r1, start, end, width=r1 - r0, facecolor=AGE_COLORS[i],
                      alpha=0.28, edgecolor=BG, lw=1.5, zorder=1)
            ax.add_patch(w); self.wedges.append(w)
            mid = math.radians((start + end) / 2)
            ax.text(0.93 * math.cos(mid), 0.93 * math.sin(mid), sym, fontsize=18 if len(sym) == 1 else 11,
                    ha="center", va="center", color=INK, zorder=2)
            rot = math.degrees(mid) - 90
            if 90 < math.degrees(mid) % 360 < 270:
                rot += 180
            rn = {"Scorpius": 1.25, "Ophiuchus": 1.17}.get(name, 1.19)
            ax.text(rn * math.cos(mid), rn * math.sin(mid), name, fontsize=10, color="#c9d2e8",
                    ha="center", va="center", rotation=rot, rotation_mode="anchor", zorder=2)
        ax.add_patch(Circle((0, 0), r0, fill=False, edgecolor=FAINT, lw=1))
        for k in range(0, 360, 10):
            a = math.radians(k)
            ax.plot([r0 * math.cos(a), (r0 - (0.05 if k % 30 == 0 else 0.025)) * math.cos(a)],
                    [r0 * math.sin(a), (r0 - (0.05 if k % 30 == 0 else 0.025)) * math.sin(a)],
                    color=FAINT, lw=0.8)
        ax.add_patch(Circle((0, 0), 0.07, color="#3d7bd9", zorder=4))     # Earth
        ax.text(0, -0.15, "Earth", ha="center", fontsize=10, color=MUTED)
        self.eq_line, = ax.plot([], [], color=SUN, lw=1.8, zorder=3)
        self.aut_line, = ax.plot([], [], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=3)
        self.sun_dot, = ax.plot([], [], "o", color=SUN, ms=20, mec="#fff3b0", mew=2, zorder=5)
        self.wheel_txt = ax.text(0, -1.30, "", ha="center", fontsize=14, color=INK)
        self.sym_txt = ax.text(0, 0.30, "", ha="center", va="center", fontsize=44, color=SUN, zorder=4)
        self.year_txt = fig.text(0.97, 0.940, "", fontsize=34, ha="right", color=SUN, weight="bold")
        self.rel_txt = fig.text(0.97, 0.908, "", fontsize=13, ha="right", color=MUTED)

    def update(self, year):
        lv_deg = vernal_longitude(year)
        c, s = math.cos(math.radians(lv_deg)), math.sin(math.radians(lv_deg))
        self.eq_line.set_data([0, 0.93 * c], [0, 0.93 * s])
        self.aut_line.set_data([0, -0.78 * c], [0, -0.78 * s])
        self.sun_dot.set_data([0.93 * c], [0.93 * s])
        idx = constellation_at(lv_deg)
        for i, w in enumerate(self.wedges):
            w.set_alpha(0.85 if i == idx else 0.25)
        name, sym, _ = ZODIAC[idx]
        self.sym_txt.set_text(sym)
        self.wheel_txt.set_text(f"Age of {name}")
        self.year_txt.set_text(fmt_year(year))
        rel = int(round(year - PRESENT))
        if abs(rel) < 8:
            self.rel_txt.set_text("the present")
        elif rel < 0:
            self.rel_txt.set_text(f"{-rel:,} years before present")
        else:
            self.rel_txt.set_text(f"{rel:,} years from now")

    def rgb(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].tobytes()


# ===========================================================================
# 2. The map and the front model (from out_of_africa_model.py)
# ===========================================================================
# A 0.5-degree land grid centred on the Indian Ocean and the Pacific: x runs
# from 25 W eastward through 360 degrees, so Africa is at the left and the
# Americas at the right. Coastline: Natural Earth 1:50m, downloaded once.
LAND_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
            "master/geojson/ne_50m_land.geojson")
LAND_CACHE = os.path.join(HERE, "ne_50m_land.geojson")
RES = 0.5
X0 = -25.0                      # left edge, degrees east
LAT0, LAT1 = -58.0, 82.0        # shown latitudes (Antarctica left out)
NX = int(360 / RES)
NY = int((LAT1 - LAT0) / RES)
KM_PER_DEG = 111.32
FRONT_COLOR = "#fff1dc"
SEA = "#0f1620"
LAND = "#23272c"
COAST = "#59616b"
OPEN_SEA_SPEED = 25.0        # km/yr across the open sea, after OPEN_SEA_EPOCH
COAST_CELLS = 2              # sea within 2 cells (~1 degree) of land is "coastal"
# At the ice-age peaks the Bering Strait is dry land, Beringia. These sea
# cells count as land of the given zone for the spread (not drawn).
LAND_BRIDGES = [
    # zone, lon0, lon1, lat0, lat1
    ("beringia", 176.0, -160.0, 60.0, 68.5),
]


def to_x(lon):
    """Longitude (-180..180) to map x (X0..X0+360)."""
    lon = np.asarray(lon, dtype=float)
    return np.where(lon < X0, lon + 360.0, lon)


def X(pts):
    """A list of (lon, lat) to map coordinates."""
    return [(float(to_x(lo)), la) for lo, la in pts]


def cell_centres():
    xs = X0 + RES * (np.arange(NX) + 0.5)
    ys = LAT0 + RES * (np.arange(NY) + 0.5)
    lon = ((xs + 180.0) % 360.0) - 180.0
    return xs, ys, lon


def wobble(lon, lat, amp=3.0):
    """Smooth deterministic offset (degrees) that roughens inland zone borders,
    so a front does not stop along a ruler-straight line (wavelengths 4-14 deg)."""
    return amp * (0.5 * math.sin(0.45 * lon + 0.3 * lat + 1.3)
                  + 0.3 * math.sin(0.9 * lon - 0.7 * lat + 0.4)
                  + 0.2 * math.sin(1.7 * lon + 1.3 * lat + 2.1))


def _base_zone_of(lon, lat):
    """Base zones of the out-of-Africa map for one land cell (lon -180..180). The first matching rule wins."""
    w = wobble(lon, lat)
    latw = lat + w                       # used only for inland borders
    # --- late, sea-borne zones
    if lat < -60:
        return "antarctica"
    if 166 <= lon <= 179.99 and -48 <= lat <= -33:
        return "nz"
    if -161 <= lon <= -154 and 18 <= lat <= 23:
        return "hawaii"
    if (lon <= -120 or (lon <= -100 and lat < 15)) and -50 <= lat <= 30:
        return "polynesia"
    if 42 <= lon <= 51 and -26 <= lat <= -11.5:
        return "madagascar"
    if -25 <= lon <= -13 and 62.5 <= lat <= 67:
        return "iceland"
    if 163 <= lon and -30 <= lat <= 0:
        return "oceania"
    if 160 <= lon and 0 < lat <= 15:
        return "oceania"
    # --- the Americas
    if lon < -25:
        if latw >= 69 or (lon > -75 and latw >= 59):           # Canadian Arctic, Greenland
            return "higharctic"
        if lon <= -140 and lat >= 54:                        # Alaska
            return "beringia"
        return "americas"
    if lon >= 158 and lat >= 55:                             # Chukotka, Kamchatka
        return "beringia"
    # --- Africa, the Levant, the Mediterranean
    if 33 <= lon + w <= 42 and -3 <= latw <= 9:
        return "core"
    in_africa = ((lon < -1 and lat < 35.95) or (-1 <= lon < 8 and lat < 37.1) or
                 (8 <= lon < 11.5 and lat < 37.6) or (11.5 <= lon < 32.5 and lat < 33.5) or
                 (32.5 <= lon < 35 and lat < 30) or (lon < 51.5 and lat < 11.9))
    if in_africa:
        if latw < 0 or (lon + w > 26 and latw < 12):
            return "subsahara"
        return "nafrica"
    if 34.8 <= lon and lon + 0.6 * w <= 38.5 and 29 <= latw <= 37.5:   # Levant
        return "nafrica"
    if lon < 34.8 and lat >= 30:                             # Europe, Med. islands
        if -12 <= lon and latw >= 56 and (lon > 4 or latw > 58.5):
            return "scandinavia"
        return "winter"
    # --- Sahul: east of Wallace's Line (Lombok, Sulawesi, the Philippines,
    #     New Guinea, Australia); Borneo and Palawan stay west of it.
    if 112 <= lon <= 160 and lat < -39:
        return "tasmania"
    borneo = lon < 119.5 and -4.5 < lat < 7.5
    palawan = lon < 120.3 and 7.5 <= lat < 12
    if lon <= 163 and not borneo and not palawan and (
            (lon >= 116 and lat <= -6) or (lon >= 118.5 and lat <= 20.5)):
        return "sahul"
    # --- Eurasia
    if -12 <= lon <= 45 + w and latw >= 56:
        return "scandinavia"
    if latw >= 60:
        return "arctic"
    if 100 <= lon + w <= 123 and 21.5 <= latw < 35:
        return "eastasia"
    if latw >= 37 or (lon >= 123 and lat >= 30) or (lon > 60 and latw >= 35):
        return "winter"
    return "sasia"


def load_land_polygons():
    if not os.path.exists(LAND_CACHE):
        print("downloading Natural Earth 1:50m land ...", file=sys.stderr)
        with urllib.request.urlopen(LAND_URL, timeout=60) as r:
            data = r.read()
        with open(LAND_CACHE, "wb") as f:
            f.write(data)
    with open(LAND_CACHE) as f:
        gj = json.load(f)
    rings = []
    for feat in gj["features"]:
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            ring = np.asarray(poly[0], dtype=float)
            if ring[:, 1].max() < -60:
                continue
            rings.append(ring)
    return rings


def rings_in_map_coords(rings):
    """Each ring once at lon and once at lon+360, for the x range X0..X0+360."""
    out = []
    for r in rings:
        for shift in (0.0, 360.0, -360.0):
            xr = r[:, 0] + shift
            if xr.max() < X0 or xr.min() > X0 + 360:
                continue
            out.append(np.column_stack([xr, r[:, 1]]))
    return out


def rasterize_land(map_rings):
    from matplotlib.path import Path
    xs, ys, _ = cell_centres()
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    land = np.zeros(pts.shape[0], bool)
    for r in map_rings:
        x0, x1 = r[:, 0].min(), r[:, 0].max()
        y0, y1 = r[:, 1].min(), r[:, 1].max()
        sel = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        if sel.any():
            land[sel] |= Path(r).contains_points(pts[sel])
        # islands smaller than a cell: mark the cell under their centre
        cx, cy = r[:, 0].mean(), r[:, 1].mean()
        i = int((cy - LAT0) / RES)
        j = int((cx - X0) / RES)
        if 0 <= i < NY and 0 <= j < NX:
            land[i * NX + j] = True
    return land.reshape(NY, NX)


def build_model(cache, force=False):
    """Land grid, zone per cell and earliest arrival (ky) per cell for the
    current ZONES, cached in the .npz file `cache`."""
    if os.path.exists(cache) and not force:
        z = np.load(cache)
        return z["land"], z["zone"], z["arrival"]
    map_rings = rings_in_map_coords(load_land_polygons())
    land = rasterize_land(map_rings)
    xs, ys, lons = cell_centres()

    drawn_land = land.copy()
    land = land.copy()
    xg, yg = np.meshgrid(xs, ys)
    for zname, lo0, lo1, la0, la1 in LAND_BRIDGES:
        x0, x1 = float(to_x(lo0)), float(to_x(lo1))
        land |= (xg >= x0) & (xg <= x1) & (yg >= la0) & (yg <= la1)

    zone = np.full((NY, NX), -1, np.int16)
    for i, lat in enumerate(ys):
        for j in range(NX):
            if land[i, j]:
                zone[i, j] = ZONE_NAMES.index(zone_of(lons[j], lat))
    for zname, lo0, lo1, la0, la1 in LAND_BRIDGES:
        x0, x1 = float(to_x(lo0)), float(to_x(lo1))
        zone[(xg >= x0) & (xg <= x1) & (yg >= la0) & (yg <= la1)] = ZONE_NAMES.index(zname)

    # coastal sea: within COAST_CELLS of land; it takes the zone of that land,
    # so boats cannot use a zone's waters before the zone itself opens.
    cz = zone.copy()
    for _ in range(COAST_CELLS):
        n = cz.copy()
        for shifted in (np.roll(cz, 1, axis=0), np.roll(cz, -1, axis=0),
                        np.roll(cz, 1, axis=1), np.roll(cz, -1, axis=1)):
            fill = (n < 0) & (shifted >= 0)
            n[fill] = shifted[fill]
        n[0, :] = np.where(n[0, :] < 0, -1, n[0, :])
        cz = n
    coastal = (cz >= 0) & ~land
    zone = np.where(coastal, cz, zone).astype(np.int16)

    opens = np.array([ZONES[n][0] for n in ZONE_NAMES])
    speed = np.array([ZONES[n][1] for n in ZONE_NAMES])
    arrival = dijkstra(land, coastal, zone, opens, speed, ys)
    arrival[~drawn_land] = np.inf
    land = drawn_land
    np.savez_compressed(cache, land=land, zone=zone, arrival=arrival)
    return land, zone, arrival


def dijkstra(land, coastal, zone, opens, speed, ys):
    """Earliest arrival (ky) per cell; waiting at a closed barrier is allowed."""
    INF = 1e18
    arr = np.full(NY * NX, INF)          # years
    core = ZONE_NAMES.index("core")
    heap = []
    for idx in np.flatnonzero((zone == core).ravel()):
        arr[idx] = opens[core] * 1000.0
        heap.append((arr[idx], int(idx)))
    heapq.heapify(heap)
    landf = land.ravel()
    coastf = coastal.ravel()
    zonef = zone.ravel()
    coslat = np.cos(np.radians(ys))
    step_ns = RES * KM_PER_DEG
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    t_coast = COAST_SEA_EPOCH * 1000.0
    t_open = OPEN_SEA_EPOCH * 1000.0
    while heap:
        t, idx = heapq.heappop(heap)
        if t > arr[idx]:
            continue
        i, j = divmod(idx, NX)
        for di, dj in nbrs:
            ii = i + di
            if ii < 0 or ii >= NY:
                continue
            jj = (j + dj) % NX
            n = ii * NX + jj
            lat_c = 0.5 * (coslat[i] + coslat[ii])
            dist = math.hypot(di * step_ns, dj * step_ns * lat_c)
            if landf[n]:
                z = zonef[n]
                v = speed[z]
                t0 = max(t, opens[z] * 1000.0)
                if not landf[idx]:            # landing from the sea
                    t0 = max(t0, t)
                tn = t0 + dist / v
            elif coastf[n]:
                t0 = max(t, t_coast, opens[zonef[n]] * 1000.0)
                v = COAST_SEA_SPEED if t0 < t_open else OPEN_SEA_SPEED
                tn = t0 + dist / v
            else:
                t0 = max(t, t_open)
                tn = t0 + dist / OPEN_SEA_SPEED
            if tn < arr[n]:
                arr[n] = tn
                heapq.heappush(heap, (tn, n))
    out = arr.reshape(NY, NX) / 1000.0
    out[~land] = np.inf
    return out


def arrival_at(arrival, land, lon, lat):
    x = float(to_x(lon))
    i = int((lat - LAT0) / RES)
    j = int((x - X0) / RES)
    best = np.inf
    for di in range(-3, 4):
        for dj in range(-3, 4):
            ii, jj = i + di, (j + dj) % NX
            if 0 <= ii < NY and land[ii, jj]:
                best = min(best, arrival[ii, jj])
    return best


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[k:k + 2], 16) for k in (0, 2, 4)], np.uint8)


def _partial_polyline(p, f):
    seg = np.hypot(*np.diff(p, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1] * f
    k = np.searchsorted(cum, L)
    if k == 0:
        return p[:1]
    k = min(k, len(p) - 1)
    r = (L - cum[k - 1]) / max(seg[k - 1], 1e-9)
    end = p[k - 1] + r * (p[k] - p[k - 1])
    return np.vstack([p[:k], end])


# ===========================================================================
# 3. The scenario: two waves out of Africa on the Great Year clock
# ===========================================================================
# ---------------------------------------------------------------------------
# The scenario cycle
# ---------------------------------------------------------------------------
KY0, KY1 = -140.0, 30.0
GY = GREAT_YEAR / 1000.0                      # 25.77 ky
# The cycle follows the equinox itself: the vernal point's ecliptic longitude,
# split into 12 equal parts of 30 degrees. The parts are anchored on the
# Dendera zodiac (Louvre), dated by the eclipses it shows to about 50 BC: at
# that date the vernal point is taken to stand at 0 degrees of equal Aries,
# the moment the equal Age of Aries gives way to Pisces. Peak Leo is the
# moment the vernal point stands at LEO_LON, the middle of the equal Leo
# part (135 degrees further along the ecliptic); peak Aquarius is half a
# circle on. The IAU constellations are the projection of this cycle on the
# present-day sky; their unequal borders let the peaks drift against them.
ANCHOR_YEAR = -49                                # 50 BC (astronomical year numbering)
ARIES0_LON = vernal_longitude(ANCHOR_YEAR)    # 0 degrees of equal Aries
LEO_LON = (ARIES0_LON + 135.0) % 360.0
_y = year_for_vernal_longitude(LEO_LON, -9000)
LEO_ANCHOR = (_y - PRESENT) / 1000.0          # a peak Leo, ky from present (-11.7)
while LEO_ANCHOR > -75:
    LEO_ANCHOR -= GY                             # the first peak Leo after 100 ky BP (-89.0)
EQUAL_SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpius",
               "Sagittarius", "Capricornus", "Aquarius", "Pisces"]
ZNAMES = [z[0] for z in ZODIAC]


def equal_sign(lam):
    """Index into EQUAL_SIGNS of the equal 30-degree part holding longitude lam."""
    return int(round((lam - LEO_LON) / 30.0) + 4) % 12
LEO_PEAKS = [LEO_ANCHOR + n * GY for n in range(-3, 6) if KY0 - 1 < LEO_ANCHOR + n * GY < KY1 + 1]
AQU_PEAKS = [l + GY / 2 for l in LEO_PEAKS if KY0 < l + GY / 2 < KY1]
# The dates as the scenario states them, used as peak labels where it gives one


def iau_mid(i_const):
    """Peaks from the vernal point's real position (IAU borders), in ky."""
    y0, y1 = PRESENT + KY0 * 1000, PRESENT + KY1 * 1000
    return [(y - PRESENT) / 1000 for y in age_mid_years(i_const, y0, y1)]


def wave(k):
    """Schematic creativity curve: 1 at each scenario peak Leo, 0 at each peak Aquarius."""
    return 0.5 + 0.5 * np.cos(2 * np.pi * (np.asarray(k) - LEO_ANCHOR) / GY)


def peak_label(k):
    """The peak date itself (ky BP, or +ky from now), not the window around it."""
    return f"{-k:.1f}" if k < 0 else f"+{k:.1f}"


# ---------------------------------------------------------------------------
# The phases of the scenario (start ky, end ky, peak, title, barrier, boost, outcome)
# barrier = red, boost = green; None leaves a line out.
# ---------------------------------------------------------------------------
PHASES = [
    (-140.0, -86.5, None, "Barrier-limited habitats in Africa",
     "habitat barriers: groups live only in the few African habitats they can use",
     None,
     "small populations in separate habitat refugia (shown: East Africa, the Cape "
     "coast and North-west Africa, as examples)",
     "Barrier-limited\nhabitats, Africa"),
    (-86.5, -74.0, "leo", "Multiple-habitat creative boost",
     "limited habitats",
     "a creative boost opens several new habitat types at once",
     "people spread through sub-Saharan Africa",
     "\u264C Multi-habitat\nboost"),
    (-74.0, -62.0, "aqu", "Maximum habitat expansion in Africa",
     "the success of expansion leads to the edge of Africa: Neanderthal Eurasia lies beyond",
     "boats: a small first wave follows the coasts of Arabia and southern Asia",
     "Africa's habitats used to the full; wave 1 reaches Wallacea by ~68 ky BP "
     "(Muna stencil) and Sahul by ~65 (Madjedbebe)",
     "\u2652 Max. habitat\nexpansion; wave 1\nby boat to Sahul"),
    (-62.0, -55.0, "leo", "Wave 2 into the Levant and Persia",
     "the winter zone, held by Neanderthals through the ice ages: from the Levant on, "
     "the two meet and compete for the same niches",
     "winter-season adaptation, in parallel with mixing with Neanderthals over the next "
     "10 ky (cause and effect unclear)",
     "wave 2, the lasting one, in the Levant, Arabia and Persia; wave 1 still on the "
     "coasts further east and in Sahul",
     "\u264C Wave 2: Levant\u2013\nPersia, Neanderthal\nmixing"),
    (-55.0, -40.0, None, "Several expansions: west, east and south-east",
     None,
     "winter adaptation and Neanderthal DNA at work",
     "west and east through Asia's winter zones; Siberia north of 55\u00b0 N by ~45 (Ust'-Ishim), "
     "with forays to the Arctic coast; pioneers in Europe 47\u201340 die out; south-east wave 2 "
     "displaces wave 1, in Sahul too (~50\u201345)",
     "Expansions W, E\nand into Sahul"),
    (-40.0, -30.0, "leo", "Local boosts world-wide",
     "very different local habitats; above all the harsh winter of high Siberia",
     "improved winter adaptation, Siberian adaptation, Australian adaptation",
     "lasting settlement of Europe from ~38, after peak Leo 37.5 and the Campanian eruption; "
     "West and East Eurasia diversify; Arctic Siberia (Yana, 71\u00b0 N, ~32) and the Australian "
     "interior open",
     "\u264C Local boosts:\nwinter, Siberia,\nAustralia"),
    (-30.0, -15.0, "aqu", "Into the Americas",
     "Beringia: first of all an arctic-winter barrier (dry land in the ice age), "
     "then the ice sheets of 26\u201316 ky BP",
     "people at home in the high north go east along the same latitudes",
     "Beringia ~24, then a standstill 22\u201316; pioneers reach White Sands but fade; from ~16 "
     "down the Pacific coast (Chile ~14), the corridor ~13.5: no barrier going south for people "
     "adapted to the high north; Siberia's far north left in the ice-age peak",
     "\u2652 Siberia to\nthe Americas"),
    (-15.0, -5.0, "leo", "Farming, the Arctic and the Pacific",
     "population density: the people per km\u00b2 a hunter-gatherer way of life can feed",
     "farming with herds and crops; living in the high Arctic; open-sea navigation "
     "by the senses alone",
     "the high Arctic and the Pacific open; the remote islands follow in the next millennia",
     "\u264C Density barrier:\nfarming, Arctic,\nPacific"),
    (-5.0, 4.0, "aqu", "Peak Aquarius ahead (the book's projection)",
     "too successful, too small an Earth (book)",
     None,
     "remote Pacific from 3.2, Madagascar ~1.5; Polynesians get the sweet potato from South "
     "America (~1150\u20131200 CE) and take it to New Zealand (~1300 CE); then maximum "
     "agri-industrial expansion",
     "\u2652 Too small\nEarth? (book)"),
    (4.0, 30.0, "leo", "Next peak Leo (the book's projection)",
     None,
     "deep space? (book)",
     None,
     "\u264C Deep space?\n(book)"),
]

# Map colour per zone = the phase in which it is first reached (0 = before 86.5).
# Ordinal one-hue ramp, dark (earliest) to light (latest); validated with the
# dataviz validator (--ordinal, dark, on the land grey #23272c).
PHASE_COLORS = ["#9a3a12", "#b84a17", "#d4581e", "#ec6f30", "#f48f57", "#f8ae86", "#fccab0", "#fee6d8"]
MAP_PHASE = {  # zone -> index into PHASE_COLORS
    "core": 0, "subsahara": 1, "nafrica": 2, "levant": 3,
    "sasia": 4, "sahul": 4, "eastasia": 4, "winter": 4, "siberia1": 4,
    "europe": 5, "tasmania": 5, "arctic": 5, "siberia2": 5,
    "beringia": 6, "americas": 6, "ice_na": 6,
    "scandinavia": 7, "higharctic": 7, "iceland": 7, "oceania": 7, "polynesia": 7,
    "hawaii": 7, "nz": 7, "madagascar": 7, "antarctica": 7,
}

# ---------------------------------------------------------------------------
# Zones of the map: (opening ky, speed km/yr, note). Opening = the barrier in
# front of the zone is crossed. Dates from the scenario unless marked.
# "core" holds the African habitat refugia, from which the front starts.
# ---------------------------------------------------------------------------
ZONES = {
    "core":        (-140.0, 0.5, "habitat refugia in Africa, before 86.5 ky BP"),
    "subsahara":   (-86.5, 0.45, "peak Leo 86.5: multiple-habitat boost"),
    "nafrica":     (-74.0, 0.6, "peak Aquarius 74: maximum habitat expansion in Africa"),
    "levant":      (-62.0, 0.9, "~60: Levant, Arabia, Persia"),
    "sasia":       (-55.0, 2.4, "55-40: south-east towards Sahul"),
    "sahul":       (-54.0, 2.0, "wave 2: Wallacea and the Sahul gap crossed, Sahul"),
    "eastasia":    (-48.0, 0.4, "55-40: subtropical East Asia"),
    "winter":      (-52.0, 0.5, "55-40: west and east through the winter zones"),
    "europe":      (-38.0, 0.6, "lasting settlement of Europe and the Russian plain from ~38 "
                                 "(pioneers of 47-40 died out; see PIONEER_ZONES)"),
    "tasmania":    (-41.0, 1.0, "40-30: southern winter zone, Australian adaptation"),
    "scandinavia": (-13.0, 1.0, "ice-covered until ~13 ky BP (not in the scenario)"),
    "arctic":      (-38.0, 0.3, "40-30: the Russian north, west of 55 E"),
    "siberia1":    (-45.0, 0.45, "55-40: Siberia, step 1: north of ~55 N (Ust'-Ishim 45 ky BP; Fig 15: "
                                 "the Siberian group's home is the Altai-Baikal belt just south of it)"),
    "siberia2":    (-33.0, 0.45, "40-30: step 2: Arctic Siberia, north of ~63 N (Yana 71 N, ~32 ky BP)"),
    "beringia":    (-24.0, 2.0, "towards peak Aquarius 22: Beringia"),
    "americas":    (-16.0, 7.0, "after the Beringian standstill: down the Pacific coast from ~16"),
    "ice_na":      (-13.5, 2.0, "under the ice sheets: open from ~13.5 (ice-free corridor)"),
    "higharctic":  (-5.0, 2.0, "15-5: the Arctic zone (Paleo-Inuit ~5 ky BP)"),
    "iceland":     (-1.1, 5.0, "Norse, ~1.1 ky BP (not in the scenario)"),
    "oceania":     (-3.2, 8.0, "after 15-5: remote Pacific, Lapita ~3.2 ky BP"),
    "polynesia":   (-1.0, 8.0, "eastern Pacific, ~1 ky BP"),
    "hawaii":      (-0.9, 8.0, "~0.9 ky BP (not in the scenario)"),
    "nz":          (-0.75, 8.0, "New Zealand, ~750 BP"),
    "madagascar":  (-1.5, 3.0, "Austronesian sailors, ~1.5 ky BP (not in the scenario)"),
    "antarctica":  (1e9, 1.0, "never"),
}
COAST_SEA_EPOCH = -60.0          # ~60: the sea-crossing barrier is solved
OPEN_SEA_EPOCH = -3.5            # deep-sea navigation, remote Pacific
COAST_SEA_SPEED = 2.2            # km/yr along coasts


def _disk(lon, lat, lon0, lat0, r):
    return (lon - lon0) ** 2 + (lat - lat0) ** 2 <= r * r


def zone_of(lon, lat):
    """The base zones of section 2, re-cut for this scenario."""
    if lat < -60:
        return "antarctica"
    # habitat refugia (examples): East African core, Cape coast, North-west Africa
    if (_disk(lon, lat, 22.5, -33.0, 4.0) or _disk(lon, lat, -6.5, 32.5, 3.5)):
        return "core"
    z = _base_zone_of(lon, lat)
    if z == "core":
        return "core"
    # Levant, Arabia and the Persian Plateau form one zone (the hub of ~60 ky BP)
    if z == "nafrica" and lon >= 34.8:
        return "levant"
    if z == "nafrica" and lat + wobble(lon, lat, 2.0) < 13.5:   # West Africa and the Sahel
        return "subsahara"
    if z in ("sasia", "winter"):
        w = wobble(lon, lat, 2.0)
        if 34.5 <= lon <= 60 and 12 <= lat <= 31:          # Arabia
            return "levant"
        if 44 <= lon <= 63 + w and 25 <= lat <= 39.5 + w:  # Persian Plateau, Zagros
            return "levant"
    if z == "winter" and lon < 28:                          # Europe west of the Bosporus
        return "europe"
    if z == "winter" and lon < 56 and lat + wobble(lon, lat, 2.0) >= 45:   # Russian plain
        return "europe"
    if z == "americas" and -122 <= lon <= -55 and 47 <= lat + wobble(lon, lat, 2.0) <= 68:
        return "ice_na"                                     # Laurentide and Cordilleran ice
    if z in ("winter", "arctic") and 55 <= lon < 158:     # Siberia, entered in two steps
        w = wobble(lon, lat, 2.0)
        if lat + w >= 63:
            return "siberia2"
        if lat + w >= 55.5:
            return "siberia1"
    return z


MODEL_CACHE = os.path.join(HERE, "two_waves_v6_arrival.npz")
ZONE_NAMES = list(ZONES)

# Pioneers: groups that went ahead of the lasting settlement and died out.
# Europe 47-40 ky BP (Bacho Kiro, Zlaty kun, Mandrin: no descendants today;
# gone by the Campanian Ignimbrite eruption ~39.8 ky BP), and the Americas
# ~22-21 ky BP south of the ice (White Sands footprints), not the ancestors of
# later Native Americans. They come from a second run of the same model with
# these zones opened early, and are drawn only where PIONEER_SHOW allows.
PIONEER_ZONES = {"europe": -47.0, "americas": -22.0, "ice_na": -22.0}
PIONEER_CACHE = os.path.join(HERE, "two_waves_v6_pioneers.npz")
PIONEER_C = "#f48f57"
CI_SPOT = (14.1, 40.8, -39.8)     # Campanian Ignimbrite, Phlegraean Fields
FORAYS = [  # name, lon, lat, ky: Arctic hunting forays, not settlement
    ("Sopochnaya Karga", 82.4, 71.9, -45.0),
    ("Bunge-Toll", 143.5, 68.9, -47.0),
    ("Mamontovaya Kurya", 62.3, 66.6, -40.0),
]
# The ice-age peak: the high north of Siberia is left (cells north of 60 N in
# these zones) from 26 ky BP and resettled from ~16.
LGM_ZONES = ("siberia1", "siberia2", "arctic")
LGM_START = -26.0


def lgm_return(lat):
    return -16.0 + (lat - 60.0) * 0.25


def build_pioneers(force=False):
    """The same front model with the pioneer zones opened early."""
    saved = {n: ZONES[n] for n in PIONEER_ZONES}
    try:
        for n, t in PIONEER_ZONES.items():
            ZONES[n] = (t, 2.0 if n == "americas" else ZONES[n][1]) + tuple(ZONES[n][2:])
        return build_model(PIONEER_CACHE, force=force)[2]
    finally:
        ZONES.update(saved)


# ---------------------------------------------------------------------------
# Wave 1: the coastal forerunner. It moves only over coastal land (within
# 1.5 degrees of the sea) and coastal water between 35 E and 155 E, from
# 32 S to 30 N: Arabia, the Persian Gulf, India, South-East Asia and
# Wallacea, then the north coasts of Sahul (New Guinea, northern Australia,
# north of 32 S). It starts on the African shore
# of the Bab-el-Mandeb at peak Aquarius and is shown until wave 2 arrives.
# ---------------------------------------------------------------------------
WAVE1_START = -74.0
WAVE1_SPEED = 1.9                # km/yr along the coasts
WAVE1_ORIGIN = (43.0, 12.0)
WAVE1_C = "#5cc8b4"
WAVE1_ARROW = X([(43, 12.5), (50, 14), (57, 18), (60, 23), (66, 24), (70, 20), (73, 15), (76, 9),
                 (80, 10), (80.5, 15), (85, 19), (91, 22), (94, 17), (98, 9), (100, 4),
                 (104, -2), (108, -6.5), (114, -8), (117.5, -8.5), (119, -5), (122.6, -4.9),
                 (125, -8.5), (128.5, -10.5), (131, -11.8), (132.9, -12.5)])
WAVE1_CACHE = os.path.join(HERE, "two_waves_v6_wave1.npz")


def build_wave1(land, zone):
    if os.path.exists(WAVE1_CACHE):
        return np.load(WAVE1_CACHE)["arr1"]
    import heapq
    import math
    xs, ys, lons = cell_centres()
    xg, yg = np.meshgrid(xs, ys)
    sea = ~land
    near = sea.copy()
    for _ in range(3):
        n = near.copy()
        for sh in (np.roll(near, 1, 0), np.roll(near, -1, 0), np.roll(near, 1, 1), np.roll(near, -1, 1)):
            n |= sh
        near = n
    coastal_water = (zone >= 0) & ~land
    region = (xg >= 35) & (xg <= 155) & (yg >= -32) & (yg <= 30)
    red_sea = (xg < 43.2) & (yg > 15.5)            # wave 1 leaves the Red Sea behind
    ok = region & ~red_sea & ((land & near) | coastal_water)
    arr = np.full(land.shape, np.inf)
    heap = []
    ox, oy = WAVE1_ORIGIN
    seeds = ok & land & ((xg - ox) ** 2 + (yg - oy) ** 2 <= 1.5 ** 2)
    for i, j in zip(*np.nonzero(seeds)):
        arr[i, j] = WAVE1_START * 1000
        heap.append((arr[i, j], int(i), int(j)))
    heapq.heapify(heap)
    coslat = np.cos(np.radians(ys))
    step = RES * KM_PER_DEG
    while heap:
        t, i, j = heapq.heappop(heap)
        if t > arr[i, j]:
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if not (di or dj):
                    continue
                ii, jj = i + di, j + dj
                if not (0 <= ii < NY and 0 <= jj < NX) or not ok[ii, jj]:
                    continue
                dist = math.hypot(di * step, dj * step * 0.5 * (coslat[i] + coslat[ii]))
                tn = t + dist / WAVE1_SPEED
                if tn < arr[ii, jj]:
                    arr[ii, jj] = tn
                    heapq.heappush(heap, (tn, ii, jj))
    arr = arr / 1000.0
    arr[~land] = np.inf
    np.savez_compressed(WAVE1_CACHE, arr1=arr)
    return arr


CHECKPOINTS = [
    # name, lon, lat, reference ky, what the reference is
    ("Congo basin", 20.0, -2.0, -80, "scenario: 86.5-74"),
    ("Ghana, West Africa", -1.5, 7.5, -76, "scenario: by 74"),
    ("Central Sahara", 10.0, 22.0, -70, "scenario: from 74"),
    ("W1: Oman coast", 58.0, 22.0, -72, "wave 1"),
    ("W1: Lida Ajer, Sumatra", 100.4, -0.3, -68, "wave 1; site 73-63 ky BP"),
    ("W1: Muna, Sulawesi", 122.6, -4.9, -67.8, "wave 1; stencil >= 67.8 ky BP"),
    ("Levant", 35.5, 32.5, -61, "scenario: ~60"),
    ("Zagros, Persia", 48.0, 33.0, -60, "scenario: ~60"),
    ("South India", 78.0, 11.0, -52, "scenario: 55-40"),
    ("W1: Madjedbebe, Australia", 132.9, -12.5, -65, "wave 1; Clarkson 2017: ~65"),
    ("Madjedbebe, by wave 2", 132.9, -12.5, -50, "wave 2 displaces wave 1"),
    ("P: Bacho Kiro, Bulgaria", 25.0, 43.0, -46, "pioneers; reference: 45 ky BP"),
    ("P: Western Europe", 2.0, 47.0, -43, "pioneers; reference: ~43 ky BP"),
    ("Kostenki, Russian plain", 39.0, 51.4, -38, "lasting; after the CI eruption"),
    ("Western Europe, lasting", 2.0, 47.0, -37, "Aurignacian after ~39.8"),
    ("Ust'-Ishim, Siberia", 71.0, 57.7, -45, "reference: 45 ky BP"),
    ("South China", 113.0, 25.0, -44, "scenario: 55-40"),
    ("Tasmania", 146.5, -42.0, -40, "reference: ~40 ky BP"),
    ("Altai-Baikal belt (Mal'ta)", 103.0, 52.9, -45, "Fig 15 home belt; Mal'ta site 24 ky BP"),
    ("Yana, Arctic Siberia", 135.0, 70.7, -32, "reference: 32 ky BP"),
    ("Alaska", -150.0, 65.0, -23, "Beringia ~24; standstill 22-16"),
    ("P: White Sands, N. Mexico", -106.3, 32.8, -21, "pioneers; 22.4-20.7 ky BP"),
    ("Cooper's Ferry, Idaho", -116.4, 45.9, -16, "Davis 2019: ~16 ky BP"),
    ("Page-Ladson, Florida", -83.9, 30.3, -14.5, "reference: 14.5 ky BP"),
    ("Monte Verde, Chile", -73.2, -41.5, -14.5, "14.5 ky BP, disputed (2026)"),
    ("Ice-free corridor", -114.0, 56.0, -13.0, "viable ~13-12.6 ky BP"),
    ("Greenland", -45.0, 72.0, -4.5, "scenario: 15-5; ref. ~4.5"),
    ("Fiji", 178.0, -17.8, -3.0, "reference: ~3 ky BP"),
    ("New Zealand", 172.5, -42.0, -0.75, "reference: ~750 BP"),
]

# ---------------------------------------------------------------------------
# Story layer on the map (map x = to_x(lon))
# ---------------------------------------------------------------------------
BARRIERS = [
    # polyline, crossed ky, label position, label, label after crossing
    (X([(-10, 40), (26, 40), (44, 40.5), (62, 40), (75, 38), (100, 38), (125, 40)]), -52.0,
     X([(92, 35.5)])[0], "winter zone, Neanderthal Eurasia", "winter zone crossed ~52 ky BP"),
    (X([(115.6, -10), (115.8, -8), (117.5, -5), (118.6, -2), (119.3, 1), (120, 4), (121, 6),
        (126, 6.5), (127.5, 9), (127.5, 20)]), -69.0, X([(101, -12)])[0],
     "Wallace's Line", "Wallace's Line crossed\nby wave 1, ~69 ky BP"),
    (X([(122, -11.5), (126, -10.2), (129.5, -8), (130.5, -4), (130.5, 1)]), -51.0,
     X([(126, -18.5)])[0], "Sahul gap", "Sahul gap crossed\nby wave 1, ~66 ky BP"),
    (X([(55, 56), (75, 55.5), (95, 55.5), (115, 56), (135, 56.5), (157, 57)]), -45.0,
     X([(125, 52.5)])[0], "Siberian winter barrier", "Siberia, step 1 ~45 ky BP"),
    (X([(55, 64), (75, 63.5), (95, 63.5), (115, 64), (135, 64), (157, 64.5)]), -33.0,
     X([(100, 67)])[0], "Arctic Siberia", "Arctic Siberia, step 2 ~33 ky BP"),
    (X([(-169, 60), (-169, 71)]), -24.0, X([(-160, 75.5)])[0],
     "Beringia: arctic-winter barrier", "Beringia crossed ~24 ky BP"),
    (X([(128, 26), (133, 12), (148, 0), (156, -8), (163, -20), (168, -32), (165, -45)]), -3.2,
     X([(141, -50)])[0], "open Pacific: navigation\nby the senses alone", "Pacific crossed ~3.2 ky BP"),
    (X([(-135, 60), (-125, 52), (-110, 49), (-90, 47), (-70, 44), (-60, 47)]), -16.0,
     X([(-92, 52.5)])[0], "ice sheets 26\u201316 ky BP",
     "coast open ~16, corridor ~13.5 ky BP", -27.0),
]
ARROWS = [  # polyline, start ky, end ky
    (X([(36, 8), (31, 0), (24, -8), (20, -15)]), -86.5, -80),
    (X([(34, 12), (25, 18), (12, 22), (2, 25)]), -74, -68),
    (X([(33, 29), (35.5, 32.5), (42, 34), (50, 32), (56, 30)]), -63, -59),
    (X([(56, 28), (66, 25), (75, 18), (82, 15), (92, 20), (98, 12), (102, 2), (110, -7),
        (118, -8.5), (124, -10), (131, -13)]), -55, -51),
    (X([(44, 40), (34, 42), (24, 44), (12, 46), (2, 47)]), -47, -44),
    (X([(44, 49), (34, 49), (22, 49), (10, 48), (1, 46)]), -38, -35),
    (X([(56, 37), (68, 42), (82, 46), (98, 48), (112, 44), (118, 38)]), -52, -45),
    (X([(66, 51), (69, 54.5), (71, 57.7)]), -45.5, -43.5),
    (X([(88, 51), (93, 56), (100, 60)]), -40, -36),
    (X([(100, 60), (110, 64), (125, 68.5), (135, 70.5)]), -33, -30.5),
    (X([(160, 66), (178, 66), (-168, 66), (-155, 64), (-145, 60)]), -25, -22),
    (X([(-145, 60), (-132, 54), (-125, 44), (-118, 36), (-107, 33)]), -22, -20.5),
    (X([(-145, 60), (-132, 54), (-124, 44), (-114, 30), (-100, 18), (-84, 9), (-76, -3),
        (-72, -20), (-72, -40)]), -16, -14),
    (X([(-128, 62), (-120, 58), (-114, 54), (-110, 49)]), -13.5, -12.5),
    (X([(-155, 71), (-120, 72), (-85, 74), (-60, 77), (-40, 73)]), -5.0, -4.0),
    (X([(121, 24), (122, 15), (127, 6), (138, -2), (150, -5)]), -5.0, -3.5),
    (X([(160, -9), (170, -15), (178, -17), (-172, -14), (-160, -16), (-149, -17)]), -3.2, -1.0),
    (X([(-160, -22), (179, -30), (174, -38)]), -0.9, -0.75),
    (X([(112, -4), (95, -9), (78, -12), (62, -14), (50, -16.5)]), -1.7, -1.5),
]
LABELS = [  # text, (lon, lat), fades out from ky
    ("Neanderthals", (14, 50), -40),
    ("Denisovans", (104, 50), -40),
]
MIX_SPOT = (45.0, 38.5)          # where the mixing marker shows, 60-50 ky BP
# The four early crops of the book's Fig 18, each with its home region (a
# schematic outline) and a box for the drawing. Drawings: crop_icons/<crop>.png,
# cut from Fig 18 of "Astrological Darwinism"; a dot is drawn if one is missing.
CROPS = [
    # crop, first ky, region outline (lon, lat), drawing position (lon, lat)
    ("wheat", -11.5, [(34, 31), (36, 36), (40, 37.8), (44, 37.2), (47.5, 34), (48, 31.5), (45, 33),
                      (41, 35), (37.5, 33.3), (35.5, 30.8)], (55, 47)),
    ("rice", -9.0, [(109, 28), (113, 31.5), (118, 32.8), (122, 31.6), (121.5, 29), (116, 28.3),
                    (112, 26.8)], (134, 22)),
    ("maize", -9.0, [(-104.5, 19.5), (-100, 20.8), (-97, 19.2), (-97.5, 16.8), (-101.5, 17.2),
                     (-104.5, 18)], (-128, 31)),
    ("potatoes", -8.0, [(-77.5, -9.5), (-72, -12), (-68, -14.8), (-66.5, -18.5), (-70, -19.5),
                        (-74, -15.5), (-77.5, -12)], (-99, -31)),
    # not in Fig 18: the sweet potato (kumara) that Polynesians brought to New Zealand;
    # drawing made for this model in the style of the Fig 18 drawings
    ("sweet potato (k\u016bmara)", -0.72, [(172.7, -34.4), (174.5, -35.6), (175.8, -37.0),
                                         (178.3, -37.6), (177.2, -39.3), (175.2, -39.6),
                                         (174.4, -37.8), (173.0, -35.6)], (-152, -38)),
]
# Pre-Columbian contact: Polynesians and Native Americans (related to the Zenu of
# Colombia) met about AD 1150-1200 (Ioannidis et al. 2020); the sweet potato
# crossed the Pacific with it.
KUMARA_ROUTE = [(-139.5, -9.5), (-125, -6), (-108, -3), (-92, -1), (-80.5, -1.5)]
KUMARA_BACK = [(-81, -4), (-95, -8.5), (-112, -12), (-128, -14.5), (-137, -12.5)]
KUMARA_KY = -0.85                # AD ~1175, in ky from 2026
FARM_C = "#8fd694"

RED = "#ff7a6b"
GREEN = "#7ee08a"
LEO_C = AGE_COLORS[4]
AQU_C = AGE_COLORS[11]


def phase_at(k):
    for i, p in enumerate(PHASES):
        if k < p[1]:
            return i
    return len(PHASES) - 1


class TwoWaveScene(WheelScene):
    def __init__(self):
        # the zodiac wheel at the top right; the other precession panels are not used
        super().__init__()
        import math
        from matplotlib.patches import Wedge
        aw = self.ax_wheel
        self.eq_wedges = []
        for i, name in enumerate(EQUAL_SIGNS):
            c = LEO_LON + (i - 4) * 30
            col = AGE_COLORS[ZNAMES.index(name)]
            w = Wedge((0, 0), 0.76, c - 15, c + 15, width=0.13, facecolor=col, alpha=0.3,
                      edgecolor=BG, lw=1.2, zorder=1)
            aw.add_patch(w); self.eq_wedges.append(w)
            sym = ZODIAC[ZNAMES.index(name)][1]
            aw.text(0.695 * math.cos(math.radians(c)), 0.695 * math.sin(math.radians(c)), sym,
                    fontsize=9, ha="center", va="center", color=INK, zorder=2)
        aw.text(0, -1.47, "outer ring: IAU constellations (the sky)  \u00b7  inner ring: the cycle "
                "in 12 equal parts", fontsize=8.5, color=MUTED, ha="center", va="center")
        aw.set_ylim(-1.52, 1.42)
        self.eq_txt = aw.text(0, 0.12, "", fontsize=10, color=SUN, ha="center", va="center", zorder=6)
        import matplotlib
        from matplotlib.path import Path
        from matplotlib.patches import PathPatch
        self.mpl = matplotlib
        fig = self.fig
        fig.text(0.015, 0.955, "Two waves out of Africa on the Great Year clock", fontsize=26,
                 weight="bold", color=INK)
        fig.text(0.015, 0.923, "Paul de Haas's scenario: a coastal first wave, displaced by the lasting second wave, "
                 "140,000 years ago to 30,000 years ahead", fontsize=13, color=MUTED)
        self.year_txt.set_position((0.985, 0.950)); self.year_txt.set_fontsize(28)
        self.rel_txt.set_position((0.985, 0.922))

        # ------------------------------------------------------------- map
        land, zone, arrival = build_model(MODEL_CACHE)
        self.arrival = arrival
        self.arr1 = build_wave1(land, zone)
        self.parr = build_pioneers()
        xs_, ys_, lons_ = cell_centres()
        latg = np.repeat(ys_[:, None], NX, axis=1)
        long_ = np.repeat(np.asarray(lons_)[None, :], NY, axis=0)
        zn = ZONE_NAMES
        zi = lambda n: zn.index(n)
        self.p_eu = zone == zi("europe")
        self.p_am = np.isin(zone, [zi("americas"), zi("ice_na")]) & (latg >= 25) & (latg <= 47)
        self.lgm = (np.isin(zone, [zi(n) for n in LGM_ZONES]) & (latg > 60)
                    & (long_ > 0))
        self.lgm_back = lgm_return(latg)
        self.pc = _hex(PIONEER_C)
        self.w1c = _hex(WAVE1_C)
        lut = np.array([MAP_PHASE[n] for n in ZONE_NAMES])
        self.cellcol = lut[np.clip(zone, 0, None)]
        self.pal = np.stack([_hex(c) for c in PHASE_COLORS])
        mw = 0.69
        mh = mw * W * (LAT1 - LAT0) / 360 / H
        ax = fig.add_axes([0.012, 0.905 - mh, mw, mh])
        ax.set_xlim(X0, X0 + 360); ax.set_ylim(LAT0, LAT1)
        ax.set_facecolor(SEA); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(FAINT)
        self.ax_map = ax
        rings = rings_in_map_coords(load_land_polygons())
        verts, codes = [], []
        for r in rings:
            verts.append(r)
            c = np.full(len(r), Path.LINETO, np.uint8); c[0] = Path.MOVETO
            codes.append(c)
        lp = Path(np.concatenate(verts), np.concatenate(codes))
        ax.add_patch(PathPatch(lp, facecolor=LAND, edgecolor="none", zorder=1))
        clip = PathPatch(lp, facecolor="none", edgecolor="none", transform=ax.transData)
        ax.add_patch(clip)
        self.img = ax.imshow(np.zeros((NY, NX, 4), np.uint8), origin="lower",
                             extent=(X0, X0 + 360, LAT0, LAT1), interpolation="nearest",
                             zorder=2)
        self.img.set_clip_path(clip)
        ax.add_patch(PathPatch(lp, facecolor="none", edgecolor=COAST, lw=0.4, zorder=3))
        self.barriers = []
        for pts, crossed, lpos, lab, lab2, *rest in BARRIERS:
            p = np.array(pts)
            ln, = ax.plot(p[:, 0], p[:, 1], color=RED, lw=1.4, ls=(0, (5, 4)), zorder=5)
            tx = ax.text(lpos[0], lpos[1], lab, color=RED, fontsize=9, ha="center", va="center", zorder=6)
            self.barriers.append((ln, tx, crossed, lab, lab2, rest[0] if rest else -1e9))
        self.forays = []
        for nm, lo, la, kf in FORAYS:
            mk, = ax.plot([float(to_x(lo))], [la], marker="*", ms=13, color=FRONT_COLOR,
                          mec="#1a1a1a", mew=0.6, zorder=8)
            below = nm.startswith("Mamontovaya")
            tx = ax.text(float(to_x(lo)), la - 2.2 if below else la + 2.6, nm, color=FRONT_COLOR,
                         fontsize=8.5, ha="center", va="top" if below else "bottom", zorder=8)
            self.forays.append((mk, tx, kf))
        self.foray_txt = ax.text(float(to_x(105)), 79.0, "Arctic forays (hunting, not settlement)",
                                 color=FRONT_COLOR, fontsize=9, style="italic", ha="center",
                                 va="center", zorder=8)
        self.ci_dot, = ax.plot([float(to_x(CI_SPOT[0]))], [CI_SPOT[1]], marker="^", ms=12,
                               color=RED, mec="white", mew=1, zorder=9)
        self.ci_txt = ax.text(float(to_x(-22)), CI_SPOT[1] + 3.0,
                              "Campanian eruption ~39.8 ky BP: the pioneers are gone",
                              color=RED, fontsize=8.5, ha="left", va="bottom", zorder=9,
                              bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f1a2e", edgecolor="none",
                                        alpha=0.85))
        self.arrows = []
        for pts, a0, a1 in ARROWS:
            ln, = ax.plot([], [], color=FRONT_COLOR, lw=2.0, zorder=7, solid_capstyle="round")
            hd = ax.annotate("", xy=(0, 0), xytext=(0, 0), zorder=7,
                             arrowprops=dict(arrowstyle="-|>", color=FRONT_COLOR, lw=2.0,
                                             mutation_scale=16))
            self.arrows.append((np.array(pts), a0, a1, ln, hd))
        self.w1_line, = ax.plot([], [], color=FRONT_COLOR, lw=1.8, ls=(0, (4, 2)), zorder=7)
        self.w1_txt = ax.text(float(to_x(124)), -1.5, "Muna", color=WAVE1_C, fontsize=9.5,
                              weight="bold", zorder=8)
        self.w1_txt2 = ax.text(float(to_x(133.5)), -16.5, "Madjedbebe", color=WAVE1_C, fontsize=9.5,
                               weight="bold", zorder=8)
        self.labels = [(ax.text(float(to_x(lo)), la, t, color=INK, fontsize=10, style="italic",
                                ha="center", va="center", zorder=6), k) for t, (lo, la), k in LABELS]
        self.mix = ax.text(MIX_SPOT[0] + 2, MIX_SPOT[1] + 9, "Neanderthal mixing", color=GREEN, fontsize=10,
                           weight="bold", ha="left", va="center", zorder=8)
        self.mix_dot, = ax.plot([MIX_SPOT[0]], [MIX_SPOT[1]], "o", ms=12, mfc="none", mec=GREEN,
                                mew=2, zorder=8)
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage, TextArea, VPacker
        import matplotlib.image as mpimg
        self.crops = []
        for c, k, outline, (blo, bla) in CROPS:
            pts = np.array([(float(to_x(lo)), la) for lo, la in outline])
            reg = matplotlib.patches.Polygon(pts, closed=True, facecolor=FARM_C, alpha=0.55,
                                             edgecolor="white", lw=1.2, zorder=8)
            ax.add_patch(reg)
            key = c.split(" (")[0].replace(" ", "_")
            parts = []
            if key in CROP_ICONS:
                png = io.BytesIO(base64.b64decode("".join(CROP_ICONS[key])))
                parts.append(OffsetImage(mpimg.imread(png, format="png"), zoom=0.55))
            parts.append(TextArea(c, textprops=dict(color=INK, fontsize=9.5, weight="bold")))
            box = VPacker(children=parts, align="center", pad=0, sep=2)
            ab = AnnotationBbox(box, (pts[:, 0].mean(), pts[:, 1].mean()),
                                xybox=(float(to_x(blo)), bla), xycoords="data", boxcoords="data",
                                frameon=True, pad=0.35, zorder=9,
                                bboxprops=dict(boxstyle="round,pad=0.3", facecolor="#0f1a2e",
                                               edgecolor=FARM_C, lw=1.2, alpha=0.92),
                                arrowprops=dict(arrowstyle="-", color=FARM_C, lw=1.3))
            ax.add_artist(ab)
            self.crops.append((reg, ab, k))
        kr, kb = np.array(X(KUMARA_ROUTE)), np.array(X(KUMARA_BACK))
        self.kum = [ax.plot(kr[:, 0], kr[:, 1], color=FARM_C, lw=1.8, ls=(0, (4, 2)), zorder=8)[0],
                    ax.plot(kb[:, 0], kb[:, 1], color=FARM_C, lw=1.8, ls=(0, (4, 2)), zorder=8)[0],
                    ax.annotate("", xy=tuple(kr[-1]), xytext=tuple(kr[-2]), zorder=8,
                                arrowprops=dict(arrowstyle="-|>", color=FARM_C, lw=1.8, mutation_scale=14)),
                    ax.annotate("", xy=tuple(kb[-1]), xytext=tuple(kb[-2]), zorder=8,
                                arrowprops=dict(arrowstyle="-|>", color=FARM_C, lw=1.8, mutation_scale=14)),
                    ax.text(float(to_x(-110)), 1.5, "contact with South America\n~1150\u20131200 CE: "
                            "the sweet potato", color=FARM_C, fontsize=8.5, ha="center", va="bottom",
                            zorder=8)]
        # legend of map colours
        lx, ly = float(to_x(56)), -33.5      # in the southern Indian Ocean
        ax.text(lx, ly + 9, "First reached in phase", color=MUTED, fontsize=8.5, zorder=8)
        for n, (fc, al, txt) in enumerate([(WAVE1_C, 1.0, "wave 1, until wave 2 displaces it"),
                                           (PIONEER_C, 0.45, "pioneers (died out)"),
                                           (PHASE_COLORS[5], 0.3, "left in the ice-age peak")]):
            yy = ly - 12 - n * 5.6
            ax.add_patch(matplotlib.patches.Rectangle((lx, yy), 6.6, 4.0, facecolor=fc, alpha=al,
                                                      edgecolor="none", zorder=8))
            ax.text(lx + 9, yy + 2.0, txt, color=MUTED, fontsize=8.5, va="center", zorder=8,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor=SEA, edgecolor="none"))
        for i, c in enumerate(PHASE_COLORS):
            ax.add_patch(matplotlib.patches.Rectangle((lx + i * 7.2, ly), 6.6, 5, facecolor=c,
                                                      edgecolor="none", zorder=8))
            ax.text(lx + i * 7.2 + 3.3, ly - 4.5, str(i + 1), color=MUTED, fontsize=8, ha="center",
                    zorder=8)

        # ------------------------------------------------------------- phase card
        cx = 0.712
        self.card_head = fig.text(cx, 0.567, "", fontsize=13, color=SUN, weight="bold", va="top")
        self.card_title = fig.text(cx, 0.537, "", fontsize=13.5, color=INK, weight="bold", va="top")
        self.card_lines = [fig.text(cx, 0.505, "", fontsize=10.5, va="top", linespacing=1.2)
                           for _ in range(3)]
        self.cycle_txt = fig.text(cx, 0.597, "", fontsize=9.5, color=MUTED, va="top")

        # ------------------------------------------------------------- timeline
        ax = fig.add_axes([0.03, 0.022, 0.94, 0.33])
        ax.set_xlim(KY0 - 3, KY1 + 3); ax.set_ylim(0, 1); ax.axis("off")
        self.ax = ax
        # IAU zodiac-age strip, computed by the precession model
        ks = np.linspace(KY0, KY1, 3401)
        idx = [constellation_at(vernal_longitude(PRESENT + k * 1000)) for k in ks]
        st = 0
        for j in range(1, len(ks) + 1):
            if j == len(ks) or idx[j] != idx[st]:
                ax.axvspan(ks[st], ks[j - 1], ymin=0.203, ymax=0.222, color=AGE_COLORS[idx[st]],
                           alpha=0.9 if idx[st] in (4, 11) else 0.4, lw=0, zorder=1)
                st = j
        ax.text(KY0 - 0.6, 0.2125, "IAU", fontsize=7, color=MUTED, ha="right", va="center")
        eq = [equal_sign(vernal_longitude(PRESENT + k * 1000)) for k in ks]
        st = 0
        for j in range(1, len(ks) + 1):
            if j == len(ks) or eq[j] != eq[st]:
                ci = ZNAMES.index(EQUAL_SIGNS[eq[st]])
                ax.axvspan(ks[st], ks[j - 1], ymin=0.226, ymax=0.245, color=AGE_COLORS[ci],
                           alpha=0.9 if eq[st] in (4, 10) else 0.4, lw=0, zorder=1)
                st = j
        ax.text(KY0 - 0.6, 0.2355, "equal", fontsize=7, color=MUTED, ha="right", va="center")
        ax.plot([KY0, KY1], [0.19, 0.19], color=INK, lw=1.4, zorder=2)
        for k in range(int(KY0), int(KY1) + 1, 2):
            big = k % 10 == 0
            ax.plot([k, k], [0.19, 0.165 if big else 0.178], color=INK if big else MUTED,
                    lw=1.2 if big else 0.7)
            if big:
                ax.text(k, 0.11, f"{-k} ky BP" if k < 0 else ("now" if k == 0 else f"+{k} ky"),
                        ha="center", fontsize=9.5, color=INK)
        ax.plot([0, 0], [0.165, 0.58], color="white", lw=1, ls=(0, (2, 2)), zorder=2)
        ax.text(KY0 - 2.8, 0.03, "\u264C\u2652 cycle peaks (wave) = middle of the equal Leo and Aquarius parts \u00b7 strips: "
                "where the vernal point stood, in equal 30\u00b0 parts and in the IAU constellations \u00b7 IAU mid-Leo at " +
                ", ".join(f"{-l:.1f}" for l in iau_mid(4) if KY0 < l < 0) + " ky BP",
                fontsize=8.5, color=MUTED)

        # creativity wave of the scenario cycle
        kw = np.linspace(KY0, KY1, 1400)
        self.kw, self.wy = kw, 0.29 + 0.15 * wave(kw)
        ax.plot(kw, self.wy, color=MUTED, lw=1.1, alpha=0.35, zorder=2)
        self.wave_done, = ax.plot([], [], color=SUN, lw=2.2, zorder=3)
        self.sym = []
        for l in LEO_PEAKS:
            self.sym.append((l, ax.text(l, 0.49, "\u264C " + peak_label(l), ha="center", va="center",
                                        fontsize=10, color=LEO_C, weight="bold", alpha=0.3, zorder=4)))
        for a in AQU_PEAKS:
            self.sym.append((a, ax.text(a, 0.262, "\u2652 " + peak_label(a), ha="center", va="center",
                                        fontsize=9.5, color=AQU_C, weight="bold", alpha=0.3, zorder=4)))

        # phase bands with numbers, labels in three staggered rows above
        self.bands = []
        for i, (a, b, kind, *_rest, short) in enumerate(PHASES):
            col = PHASE_COLORS[i] if i < len(PHASE_COLORS) else "#56607a"
            r = matplotlib.patches.Rectangle((a + 0.15, 0.555), b - a - 0.3, 0.06, facecolor=col,
                                             edgecolor="none", zorder=3)
            ax.add_patch(r)
            num = ax.text((a + b) / 2, 0.585, str(i + 1), ha="center", va="center", fontsize=9,
                          color="#1a1a1a" if i >= 3 and i < 8 else "white", weight="bold", zorder=4)
            row = [0, 1, 2][i % 3]
            ly = 0.70 + row * 0.105
            cxk = (a + b) / 2 if i else -113
            ln, = ax.plot([cxk, cxk], [0.615, ly - 0.035], color=FAINT, lw=0.9, zorder=2)
            tx = ax.text(cxk, ly, short, ha="center", va="bottom", fontsize=9.3, color=INK,
                         linespacing=1.12, zorder=4)
            self.bands.append((a, [r, num, tx, ln]))
        ax.add_patch(matplotlib.patches.Rectangle((WAVE1_START + 0.15, 0.522), -WAVE1_START - 46.3, 0.018,
                                                  facecolor=WAVE1_C, edgecolor="none", alpha=0.85, zorder=3))
        ax.text(-45.6, 0.531, "wave 1: coastal, to Wallacea and Sahul; displaced by wave 2", fontsize=8,
                color=WAVE1_C, va="center", ha="left", zorder=4)
        self.done = matplotlib.patches.Rectangle((KY0, 0.545), 0, 0.08, facecolor="none",
                                                 edgecolor=SUN, lw=1.4, zorder=5)
        ax.add_patch(self.done)
        self.head_line, = ax.plot([], [], color=SUN, lw=1.4, alpha=0.8, zorder=5)
        self.head_dot, = ax.plot([], [], "o", color=SUN, ms=9, mec="white", mew=1.2, zorder=6)

        fig.text(0.985, 0.004, "Map: front model of out_of_africa_model.py with this scenario's zone "
                 "dates; wave 1 in teal (a model, not data). Stars fixed, so the wheel is schematic beyond \u00b120 ky.",
                 fontsize=8, ha="right", color="#56638a")

    # -----------------------------------------------------------------
    def update(self, year, front_ky=1.5):
        super().update(year)
        self.wheel_txt.set_text(self.wheel_txt.get_text() + " (IAU)")
        self.wheel_txt.set_fontsize(10)
        self.wheel_txt.set_position((0, 0.26))
        self.sym_txt.set_fontsize(28 if len(self.sym_txt.get_text()) == 1 else 20)
        self.sym_txt.set_position((0, 0.44))
        e = equal_sign(vernal_longitude(year))
        for i, w in enumerate(self.eq_wedges):
            w.set_alpha(0.9 if i == e else 0.3)
        self.eq_txt.set_text(f"cycle: {EQUAL_SIGNS[e]}")
        k = (year - PRESENT) / 1000.0
        # map
        arr = self.arrival
        settled = arr <= k
        rgba = np.zeros((NY, NX, 4), np.uint8)
        rgba[..., :3] = self.pal[self.cellcol]
        rgba[..., 3] = np.where(settled, 255, 0)
        front = settled & (arr > k - front_ky)
        if front.any():
            f = ((arr - (k - front_ky)) / front_ky)[front]
            fc = _hex(FRONT_COLOR).astype(float)
            base = rgba[front, :3].astype(float)
            rgba[front, :3] = (base + (fc - base) * f[:, None] ** 0.7).astype(np.uint8)
        if k >= LGM_START:
            gone = self.lgm & settled & (k < self.lgm_back)
            if gone.any():
                g = min(1.0, (k - LGM_START) / 2.0)
                rgba[gone, 3] = int(255 - (255 - 75) * g)
        for mask, a_full, k_fade0, k_fade1 in ((self.p_eu, 115, -41.0, -39.3),
                                              (self.p_am, 115, -18.0, -16.3)):
            if k >= k_fade1:
                continue
            pm_ = mask & (self.parr <= k) & ~settled
            if pm_.any():
                al = a_full if k < k_fade0 else a_full * (k_fade1 - k) / (k_fade1 - k_fade0)
                rgba[pm_, :3] = self.pc
                rgba[pm_, 3] = int(al)
        w1 = (self.arr1 <= k) & ~settled
        if w1.any():
            rgba[w1, :3] = self.w1c
            rgba[w1, 3] = 255
        self.img.set_data(rgba)
        if k >= WAVE1_START:
            pts = np.array(WAVE1_ARROW)
            f = min(1.0, (k - WAVE1_START) / 9.0)
            q = _partial_polyline(pts, max(f, 0.02))
            al = 1.0 if k < -58 else max(0.0, 1 - (k + 58) / 8)
            self.w1_line.set_data(q[:, 0], q[:, 1]); self.w1_line.set_alpha(al)
            self.w1_txt.set_visible(k >= -67.5 and al > 0); self.w1_txt.set_alpha(al)
            self.w1_txt2.set_visible(f >= 1 and al > 0); self.w1_txt2.set_alpha(al)
        else:
            self.w1_line.set_data([], []); self.w1_txt.set_visible(False); self.w1_txt2.set_visible(False)
        for ln, tx, crossed, lab, lab2, shown in self.barriers:
            ln.set_visible(k >= shown); tx.set_visible(k >= shown)
            if k >= crossed:
                fade = max(0.0, 1 - (k - crossed) / 8)
                ln.set_alpha(fade); tx.set_alpha(fade); tx.set_text(lab2)
            else:
                ln.set_alpha(0.9); tx.set_alpha(0.9); tx.set_text(lab)
        for p, a0, a1, ln, hd in self.arrows:
            if k < a0:
                ln.set_data([], []); hd.set_visible(False)
                continue
            f = min(1.0, (k - a0) / (a1 - a0))
            q = _partial_polyline(p, max(f, 0.02))
            alpha = 1.0 if k <= a1 else max(0.0, 1 - (k - a1) / max(4.0, a1 - a0))
            ln.set_data(q[:, 0], q[:, 1]); ln.set_alpha(alpha)
            hd.set_visible(alpha > 0 and len(q) >= 2)
            if len(q) >= 2:
                hd.xy = tuple(q[-1])
                back = q[-2] if np.hypot(*(q[-1] - q[-2])) > 0.3 else q[max(0, len(q) - 3)]
                hd.set_position(tuple(back)); hd.arrow_patch.set_alpha(alpha)
        def fade_in_out(k0, k1, k2):
            if k < k0:
                return 0.0
            return 1.0 if k < k1 else max(0.0, 1 - (k - k1) / (k2 - k1))
        anyf = 0.0
        for mk, tx, kf in self.forays:
            a_ = fade_in_out(kf, -36.0, -30.0)
            anyf = max(anyf, a_)
            mk.set_alpha(a_); tx.set_alpha(a_); mk.set_visible(a_ > 0); tx.set_visible(a_ > 0)
        self.foray_txt.set_alpha(anyf); self.foray_txt.set_visible(anyf > 0)
        a_ = fade_in_out(-40.2, -37.5, -35.0)
        self.ci_dot.set_alpha(a_); self.ci_txt.set_alpha(a_)
        self.ci_dot.set_visible(a_ > 0); self.ci_txt.set_visible(a_ > 0)
        for t, kend in self.labels:
            t.set_alpha(1.0 if k < kend else max(0.0, 1 - (k - kend) / 4))
        on = -61.0 <= k <= -50.0
        self.mix.set_visible(on); self.mix_dot.set_visible(on)
        if on:
            self.mix_dot.set_markersize(10 + 4 * abs(np.sin(k * 3)))
        for art in self.kum:
            art.set_visible(k >= KUMARA_KY)
        for reg, ab, kk in self.crops:
            reg.set_visible(k >= kk); ab.set_visible(k >= kk)

        # card
        i = phase_at(k)
        a, b, kind, title, barrier, boost, outcome, _ = PHASES[i]
        when = (f"{-a:g}\u2013{-b:g} ky BP" if b <= 0 else
                (f"{-a:g} ky BP \u2013 +{b:g} ky" if a < 0 else f"+{a:g} to +{b:g} ky"))
        if i == 0:
            when = "before 86.5 ky BP"
        self.card_head.set_text(f"Phase {i + 1}  \u00b7  {when}")
        self.card_title.set_text(title)
        y = 0.505
        for t in self.card_lines:
            t.set_text("")
        lines = [(barrier, "Barrier: ", RED), (boost, "Boost: ", GREEN), (outcome, "", INK)]
        n = 0
        for txt, pre, col in lines:
            if not txt:
                continue
            body = textwrap.fill(pre + txt, 72)
            t = self.card_lines[n]
            t.set_text(body); t.set_color(col); t.set_position((0.712, y))
            y -= 0.021 * (body.count("\n") + 1) + 0.006
            n += 1
        nl = min(LEO_PEAKS, key=lambda l: abs(l - k))
        na = min(AQU_PEAKS, key=lambda l: abs(l - k)) if AQU_PEAKS else nl + 99
        if abs(nl - k) <= abs(na - k):
            d, nm = k - nl, "peak Leo"
        else:
            d, nm = k - na, "peak Aquarius"
        rel = "at" if abs(d) < 0.25 else (f"{abs(d):.1f} ky after" if d > 0 else f"{abs(d):.1f} ky before")
        self.cycle_txt.set_text(f"Scenario cycle: {rel} {nm}  \u00b7  creativity wave "
                                f"{float(wave(k)) * 100:.0f}%")

        # timeline
        m = self.kw <= k
        self.wave_done.set_data(self.kw[m], self.wy[m])
        yy = float(0.29 + 0.15 * wave(k))
        self.head_dot.set_data([k], [yy]); self.head_line.set_data([k, k], [0.165, yy])
        for kk, t in self.sym:
            t.set_alpha(1.0 if kk <= k + 0.3 else 0.3)
        for j, (a0, arts) in enumerate(self.bands):
            al = 1.0 if j == i else (0.75 if a0 <= k else 0.22)
            for art in arts:
                art.set_alpha(al)
        self.done.set_width(k - KY0)


# ---------------------------------------------------------------------------
# Film
# ---------------------------------------------------------------------------
RATES = [(-140, -90, 6.0), (-90, -10, 1.6), (-10, 0, 0.8), (0, 30, 4.0)]   # ky per second


def frame_kys(fps=30, hold_peak=2.0, hold_now=3.0, hold_start=2.0, hold_end=3.0):
    stops = {p: hold_peak for p in LEO_PEAKS + AQU_PEAKS if KY0 + 0.5 < p < KY1}
    stops[0.0] = hold_now
    out = [KY0] * int(hold_start * fps)
    k = KY0
    pending = sorted(stops)
    while k < KY1:
        rate = next(r for a, b, r in RATES if a <= k < b)
        nk = k + rate / fps
        while pending and nk >= pending[0]:
            out += [pending[0]] * int(stops[pending[0]] * fps)
            pending.pop(0)
        k = min(nk, KY1)
        out.append(k)
    out += [KY1] * int(hold_end * fps)
    return out


def _front(kys, n):
    if n == 0 or kys[n] == kys[n - 1]:
        return 0.6
    return max(0.12, abs(kys[n] - kys[n - 1]) * 30 * 1.0)


def _render_chunk(args):
    kys, idx, path, fps = args
    s = TwoWaveScene()
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", "20", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in idx:
        s.update(PRESENT + kys[n] * 1000, front_ky=_front(kys, n))
        proc.stdin.write(s.rgb())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed on " + path)
    return path


def render(out, fps=30, workers=None):
    build_model(MODEL_CACHE)
    kys = frame_kys(fps)
    workers = workers or max(1, os.cpu_count() or 1)
    tmp = tempfile.mkdtemp(prefix="singleooa_")
    jobs = [(kys, list(c), os.path.join(tmp, f"part{i:02d}.mp4"), fps)
            for i, c in enumerate(np.array_split(np.arange(len(kys)), workers))]
    print(f"Rendering {len(kys)} frames ({len(kys) / fps:.0f} s) with {workers} workers...")
    with Pool(workers) as pool:
        parts = pool.map(_render_chunk, jobs)
    listing = os.path.join(tmp, "parts.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
                    "-c", "copy", "-movflags", "+faststart", out], check=True)
    print("Wrote", out)


def report():
    land, zone, arrival = build_model(MODEL_CACHE)
    arr1 = build_wave1(land, zone)
    parr = build_pioneers()
    print(f"{'place':26s} {'model':>8s} {'ref':>7s}  reference")
    for name, lon, lat, ref, src in CHECKPOINTS:
        src_arr = arr1 if name.startswith("W1") else (parr if name.startswith("P:") else arrival)
        a = arrival_at(src_arr, land, lon, lat)
        print(f"{name:26s} {a:8.1f} {ref:7.1f}  {src}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default="two_waves_v6.mp4")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--still", type=float, default=None, help="one PNG at this many ky from present")
    ap.add_argument("--report", action="store_true", help="arrival dates against reference dates")
    ap.add_argument("--rebuild", action="store_true", help="recompute the map model cache")
    a = ap.parse_args()
    if a.rebuild:
        build_model(MODEL_CACHE, force=True)
        if os.path.exists(WAVE1_CACHE):
            os.remove(WAVE1_CACHE)
        build_pioneers(force=True)
    if a.report:
        report(); return
    if a.still is not None:
        s = TwoWaveScene(); s.update(PRESENT + a.still * 1000)
        s.fig.savefig(a.out, dpi=DPI, facecolor=BG); print("Wrote", a.out)
        return
    render(a.out, a.fps, a.workers)



# The crop drawings, PNG in base64: wheat, rice, maize and potatoes cut from
# Fig 18 of "Astrological Darwinism"; the sweet potato drawn for this model
# in the same style.
CROP_ICONS = {
    "maize": (
        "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",
        "1um/FIcipgAAAABJRU5ErkJggg==",
    ),
    "potatoes": (
        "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",
        "dptYuqRmMVnhmS2sarTrc8TaphCMfIaQu4jFp6Dqj8gVNyjTfS/wcxzv7VTKPwB7Cr91lKlTn4aBp8xmjSqdTOHoL9p8/z7E",
        "p8/Gi74f6fUobCbUehQOQ+jjuu+nY+ocKqW7CMMvgK1ESmM2HeltRFpuYFL1wxpOnAWslrqiML+6Pe6AlwVjU1ajiSOUH3hA",
        "+f5RlQakQt8vVOg/9jnt6gcr15+5QKpKqa6/ajTxoIoDGaUTw8r0VKXNkjZJpQEp2Chluu9RZs0xE4/ReCZyP/EDVZ7uU7an",
        "S5V1tyrX9yZpS+uz8EwnHla299Jtv8MSV+v+fpiyvY8pnfzfnU2j5093HT9ctHcRnvs7wvBKqqUHCSInY04D0ehNyg9uolq5",
        "yszuGYu0B0LlBi6nKf4VSpt+hzllzBKUS1XMFuC5o6RSdxONnEtjI6TTXUQjbSjyQcr7DlvcViud/CiZBMD14PRQLv0rvv2L",
        "tcxMTcQPcCHhkLEOAn+DUmtPwnWfpjm1FlodswVlhvfdkz2mXg2VIr6OUL7/fuKxxyhkf2Et85e+UO7IS4Zn1IDlEaWTSaV7",
        "z39um4EG5QcuUXEopVTyIgBlkwepOPgbBcNSOvEePf3gNKWTjyuduFvFoZLSycdUHCwr0/1VjSaOUGnwblWGpFxvnzI93cr1",
        "r1a+72fKdP9I6eSNKg7+WMXBLWMuT0nRiYGR49ya7voXZbtzyvZ8S71Lx4/R1WjybSqu36LCuusFJg00KNd3gYLh/1aq+6iJ",
        "fewaAhb791EqsbZ2bWW0pi5slZiSSi5UKrlJ+YF7len2VV2fV6rrrwDKDE1WKvGY0smkVJBSXR/WSNeHJUm5nstrRO8/WeXB",
        "X6s8uFGFvrXK996lbM9NKvRfr8LAYuXHkm1WjhGvnvQzdqRQ3W0wmjxRxf4+FQZ+o3TyuyoO/EK53pRyvW+AZ5xWrwhowoFQ",
        "SiW6lE68rn7d1cqVUY10z5K6njlsL9uTVuXp1RpNnqhU4nplkt+Ulrja0jVTmeSwUsmKwqelVOLttfa9t9TSGBKfG+8j3bOv",
        "CgOLVexbptLAA8r1XKdM97E74lTSlrUzVBq8QqnEtfLXX6ZUonPi+0iyuq64a46bnOhq1Ob7W1Rc/wUV+jPK9fYp3fe68Xaj",
        "XTdqw2NNKq3bV4V1Dyvb/Yvxe+nEY8ok3lKLpu95j7RJSifLCjZIw2vfWBtjZVTZnl/WT/H69sQ8EIGp0HO8cr03qND3uAoD",
        "SRX6/6LCwFXKrD1Omb4DlOqfVJsNmDTUqI0rm58vAn9XO6OeQXxi5k+u/71EotcQsJZqcBQKzqJt+gPKJB9CDAHQ0vZH0CzE",
        "bTSvuEKSQ2lgLpXKJPL2oLWalE6cDnqmaprr1EvhLQlonnIOOb5L85wPsdCZptX3n2/7H5OlhsdfgZoYKK3bFwXHEwQfp2Xq",
        "NaSHn8LURKY7j5LCio3E40amu6BMTwuusxpzbqJx1m1jdsc6Ee2lRB68GIwJ41rGY+/SONM7b8O8Q/H9D1vz3ndqS9dM4pH7",
        "ge8SVFfiRg4iDFw8t4d8aZlN2X+8AptSXeeCnWvt80/Tlq5WojaAF2mj4ldpbYqQzb7Z2hb8TsuXR8YCeZRJfo2WvT9GcdMK",
        "RjeeYTMWDkja5rE+yvY+TBDcQWjX45Y9rHEafuDiBQGBxcGZi8sxRKJvALdCPvVBm3zAQxOYxGDHIlBfFMZXsuHE3sr3d6u4",
        "7pbxe5ne/ZVKblImufiF++iKqdj3euV61yg/2K/RxMeU6v6QMskRpRJ5pZM1vS/TfQHUHe4TxUWq68PSqFQeeloja48F0GjX",
        "4SoNXK5M9w+VTtytdPIfSiV6levJqtD3K+X7L31BnAoDl6u6Xsp0P6zSwL3KD35wwju7O2tRsVq6wdUumeQaHO//iIS3YpH3",
        "UfVfQ7RhIcXcw9Y2/6S6INZ47m32iWl4k04nDE5COhzHCfD9O8C6UXgGjQ2nkM3/Cs99E2E4QlvbdDLpz/LIus+xaJEzVg9r",
        "PENyy1Mn09x+O/htBNVb8fV6XPcRFDxJoA2YOwDBZsSPMGcV0YhDaAdTLZ1CW2dPPYdZ1HKPq6QTPyTaNJNK4etEvQ6IXo6F",
        "WYqV86xj3kCdkDtnWyf1xpVOHK3Rrs+rPPS0Cv0rVOi/XtnejFJrT6q1mbBLSCfereK6DSoNLFV58GrlB45SKnGlssmDxvvM",
        "9NyoytCICv1SOvkr5XpCpRI3P3vcsbxd1Y6HXPPbycr3/bW2QidP3Saume5jNDLSBqB8/5frx4xHxqoDAyi15iilk+vHnxlN",
        "fEyjqw5Xvv+rqmwcUWHgtxrtnVPD4WVy4rM8/9nepMqDm5RKLlO25xdKd/9ZpXXrlE5c9gwyve1KJTcoO7joWf1s6WqVNjSp",
        "qysmLY8otbJT+T6pMiSlu7+t0cSwioNZZbpv0ObV+269OirTNUWqLNSSJa7yA7cplbgVQL298Rqez1M6OZ18SiNdpwFoef2c",
        "zi1dM5VODmm0b25NG0jOHztWQ5nuLuUH/qx0MqENG5pert3Q4+qrTdrYRDb7AK43jYp/Om3Rh8xmFQFUXnc4Zncr2/sIzX33",
        "s7nYQDQaUM5GNdr1TdqbPgl7lcYSVsZfLNV1CrEotYUw3IRjIwTVGRgziMceJ9uTVLann4j7ZwrBL1D4dYLCUZxyxBNs6j6b",
        "STP7lEpehRueqNHkNTDvr/VqHTWTVa7nUIJwL4wHcZwZklwSCae+pVynVGIJ5v+EkcQyOjKLrW1hVdn+rxBUCww8dCozDr+e",
        "WMGraQUvPWTEs2uuCXXZu6/A2EipuImIs8psblFdXTEqFVls5qNKJ7OE1Wg9W2iDRtZeSVP7zwirG8iUD7Y2+/s44bSxmWLl",
        "YirlS8gXv0frlAuhOIq0gXjrXNyRc8nYpzHn7Ui/B3sbUec/8byZhNkuEDb3hJJG17yLaPwPSN+lOPqkTapbhArds6iW84Rq",
        "wcImQpuP6z5RV1FqbbQ8ArqCjP2Npvi55Lw2FQdeR2geIWfYQedUgA+N4Wz20t2s9fi9rruAJURjd1Gt/Ddmj1tb5zcAlEnc",
        "hGw6ranTKU69kqC6J457N0E1IBI7Ael4Al8EKuC6LoHfRmNLM4XMUuDHtM3/I+nkJRgH0Trrg+QG3sEW7zdMqq7h0Z902gnX",
        "+Cp0zwL37bgNVxBW/8Lw0EU287XD2vLUv9Dc/j0IhygXfkJo62hquYNi7hZr67xYmf63YOFtmPXjOEnQjyiU77LJC8Zng3J9",
        "HyASXUDgP2qNs35WI3CtKt3OMCKMEfADRCOfg+prKGsujjuTIn+mveEKqqV3UCofSVPDXTiRIaqVHjz3SNzoJCrFb6Nwb1r2",
        "+jjp9auIx6+kkusidE4gGr+cSvnrtE69kezmLyIbom3KjWQ23WhtnZconXychjajmL7C2jrvBFBqZQeR9htxtD9hdTGNzevo",
        "X72B6fu8Hb96NmadYFOo+g/heQ7mLqScOxxX64k0X4zxZhROIgiSmD1IrGE5WzYusz0Py48T9FlHUr58sHElON/3RVz3fKr+",
        "3wlDiHiHgpvAz51L6H4Gc2Zb27y3jiNSWD8ble7ED33MeZIwWGft86+oESJxB217nsbo+qtoavgsxfIthMEPaGxaRql0L5Ho",
        "u6hWHqexeR3FvEPrPodCIjpmfle2dw1Rbw/8YB2OWyU/coZNPnSdyj2HUuVuqsGXiXhxLHI+jj3A010XjUfhZ/oOwMKTkV5L",
        "PHYAheKfaOu8ElYY7HgU/osSECbsRAo9s3EiR1GpiIizwhrm9mnDhiYachtx7XRCLcaxz1IO1tDoziHwfkhQvQo4FXiYts7/",
        "gVUuw9UpxFo/g+ssJNp8JNnRv1GNnkWkshLX8ShX9yfivJmWaW8hu+UWa+/8WV2V8Ul3X4hxCWH2GJt0eErZng2EYYrWeQcC",
        "Ip18iqaWIoXsxVDtItr2HUL/NRTLx7DH/KGdTaDthm1txqWlnnp740onb1dlXa9SiR6lE33K9aZVGnxEmf7/0vLlEaUSj2mk",
        "6/hxO11p4BMqru9SofdjSicHlO0u1HTN5B8UbpFGuy7dxvg1i0k6eZvSyfH7Gl17o1KJQL298fFTHlSUMt3XjbfJ9VynVKJL",
        "qqtQy5dHxjxxL2eF3WGYcArDc7K5NfroHOV7z1AqsVa5nmEVeo4bv5dKrlS2+xAAZbtvVr5/WOnuBfV7v5Fy0ubV+yrVdZE0",
        "KpUGy0p3nVcbsytWM3YuHTPhf0qZ5D+07u97KNN3poobHlE68R1psYNRO8FBmWOkoUZJNq771cKI69WQdpOA8vGdR6b7LFU2",
        "DirbU1YqcbNSyV8p3/e4Cv09yvXeoHSiV6mBDqUSH5Ekpbrurz2/1FMq8SkplEaTn9Dy5RHle/LKdJeV7y8qlRg7kH7sjBGT",
        "NjQplbhbpQ0DKvY/ruLABfU221R4NXZGyejqOUolNiu1dp/a9Vf5eNxx4mWTBymV3KLK009qdO2/P6tNofdo5fruVToxqkzX",
        "AUon+lTe8itlus8ar+2SSj6kYFi1ihrdRymVeFz+Zml4zQXK9qxQbvCbE8acYF5LzZtw3Sb+PXGGPOP46p2j4kBRqeRD0vLI",
        "KxWZ8ALl75Z6sCgg3f1pzPa3tnnnQs2SwubNepYrM51cipFB8q1t/pnj10cTF+BwITBAU8uZ5HOPI0rE4zNxGKFU+TNe7ARU",
        "zVCqvsv2mD+4tc9ZLxJPPaaWaDixNxFnAGk9G8N9bMGC8q5wpG8NLyArFtXO9B1eE8fzCrUvnYjUy2/WZM+RAE1xMrQRhgfg",
        "OJ+pE8Bj/QoXsy8ivRvjGjLZt1jH/N8CqPvuNvba92jM/Q/8fAHzkjQ2PKTi0FVm9oMaYcZTuV4kGP2ascOlBpVe+yZwRl8p",
        "4j0vjB+9k0p0qtC/WankmmfuLX9WoKTSyRuUTv5Fo4m/K9V91PjUTSd/rXTyV7W/E3crnfzCc8bJPbWnlJZGuz6gfPdrVNyw",
        "VqX1fxlbkKBuO6z/vDDOu1EKxJhKo/Ta81UcvEapxL3K9986TpyhoUaNJt6qVNfJSiU3K514nXK9JaVqqoXS3V9Spqdf2tgs",
        "yVVq7T5KJasaTRyh4eRBSvc8U98q3/ekUslrAbT8uxEVN3xWhaENKqz/X430zN5RvHe1D2Rr2L7YmPRTexBpvR1He+NX78AP",
        "KsRjnyRUkUrlDIw02HegciJOwydxeD9UDq2VmlseqRlgu88D+yrY9wj9JOb0EolfTFA+kkrhJCYdOES9fotGVs2mof0azD2J",
        "oHIb1XIPjs1h2P2MzZ1belWn546AtkrJUq7vNBUGvqN8350qr/uGCj3HQ22xUDq5VKnkkSoMrNGWR2fUnx8L0xhL+bpEpXWP",
        "Kdv3kAr9T6k09C3leqePjTWxLYAyXQco33eXyoO1MJBczylbt/mngBdSCSQ52pjoVDp5w7N8xVsbTMeJucSVahblif1vY7ya",
        "Yr14saNM8jdKJ/6kzJrJr5R6sktAzxzCUvv9PKXgnk+J3Zpz9CKlO19pefZS4P8DEclOw9fNN5wAAAAASUVORK5CYII=",
    ),
    "rice": (
        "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",
        "SUVORK5CYII=",
    ),
    "sweet_potato": (
        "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",
    ),
    "wheat": (
        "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",
    ),
}


if __name__ == "__main__":
    main()
