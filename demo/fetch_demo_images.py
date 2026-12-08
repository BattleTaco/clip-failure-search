"""Download a small, openly licensed demo pool from Wikimedia Commons.

    python demo/fetch_demo_images.py            # writes demo/images/<group>/*.jpg and demo/CREDITS.csv

Only CC0, public-domain and CC BY images are kept (no share-alike or non-commercial terms),
as 480-px thumbnails. Each image's author, license and page are recorded in CREDITS.csv.
The folder names are only for checking results; the search never sees them.
"""

from __future__ import annotations

import csv
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "clip-failure-search-demo/0.1 (python urllib)"}
API = "https://commons.wikimedia.org/w/api.php"
GROUPS = {
    "food_truck": 'deepcat:"Food trucks"',
    "school_bus": 'deepcat:"School buses in the United States"',
    "pickup_truck": 'deepcat:"Pickup trucks"',
    "convertible": 'deepcat:"Convertibles"',
    "fire_engine": 'deepcat:"Fire engines"',
    "station_wagon": 'deepcat:"Station wagons"',
}
PER_GROUP = 30
OK_LICENSE = re.compile(r"^(cc0|cc[- ]by[- ](\d(\.\d)?)|cc[- ]by|public domain|pd.*)$", re.I)


def get(url: str, params: dict | None = None, tries: int = 5):
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(10 * (i + 1))


def strip(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def main(out="demo/images", credits="demo/CREDITS.csv"):
    out = Path(out)
    rows = []
    for group, query in GROUPS.items():
        params = dict(action="query", format="json", generator="search", gsrsearch=f"filetype:bitmap {query}",
                      gsrnamespace=6, gsrlimit=500, prop="imageinfo", iiprop="url|extmetadata|mime",
                      iiurlwidth=480)
        pages: dict = {}
        cont: dict = {}
        while True:  # imageinfo arrives in parts; follow the continuation within this one search
            r = json.loads(get(API, {**params, **cont}))
            for pid, pg in r.get("query", {}).get("pages", {}).items():
                old = pages.setdefault(pid, pg)
                if "imageinfo" in pg:
                    old["imageinfo"] = pg["imageinfo"]
            cont = {k: v for k, v in r.get("continue", {}).items() if k != "gsroffset"}
            if "iicontinue" not in cont:
                break
            time.sleep(1)
        kept = 0
        for p in sorted(pages.values(), key=lambda p: p.get("index", 0)):
            info = (p.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            lic = strip(meta.get("LicenseShortName", {}).get("value", ""))
            if info.get("mime") not in {"image/jpeg", "image/png"} or not OK_LICENSE.match(lic) or "SA" in lic:
                continue
            dst = out / group / f"{group}_{kept:03d}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.write_bytes(get(info["thumburl"]))
                time.sleep(0.5)
            rows.append({"file": dst.as_posix(), "title": p["title"],
                         "author": strip(meta.get("Artist", {}).get("value", "")) or "unknown",
                         "license": lic, "source": info.get("descriptionurl", "")})
            kept += 1
            if kept >= PER_GROUP:
                break
        print(f"{group}: {kept} images", file=sys.stderr)
        time.sleep(3)
    with open(credits, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["file", "title", "author", "license", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images; credits in {credits}", file=sys.stderr)


if __name__ == "__main__":
    main()
