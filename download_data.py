"""Download the GEE exports from the shared Google Drive folders into data/raw/.

    python download_data.py            # everything (~2.6 GB)
    python download_data.py --list     # only list what is in the folders

The Drive folders must stay shared as "Anyone with the link: Viewer".
Downloads resume if the connection drops; files already present are skipped.
"""
import argparse, os, time
import gdown

from config import RAW

FOLDERS = {
    "jrc": "https://drive.google.com/drive/folders/1jRvlbdmN2sMKZxQ3iwPQBuj_oINXF5Iz",
    "main": "https://drive.google.com/drive/folders/1kgZyrs5vSCu98cvtbzFaiqvf1WVRDSz4",
}

EXPECTED = (
    ["jrc_water_30m.tif", "terrain_hydro_30m.tif", "esa_worldcover_2021.tif", "flood_labels_multiyear.tif",
     "s1_2022-06-16.tif", "s1_2022-06-28.tif"]
    + [f"{p}_{y}.tif" for y in (2017, 2019, 2020, 2022, 2024)
       for p in ("s1_baseline", "s1_floodmin", "s2_premonsoon_ndvi", "chirps_monsoon")]
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    files = []
    for url in FOLDERS.values():
        files += gdown.download_folder(url, skip_download=True, quiet=True)
    for f in files:
        out = RAW / os.path.basename(f.path)
        if a.list:
            print(f.id, f.path)
            continue
        for attempt in range(8):
            if out.exists():
                break
            try:
                gdown.download(id=f.id, output=str(out), quiet=True, resume=True)
            except Exception as e:  # Drive drops long transfers now and then
                print(f"  retry {attempt + 1}: {f.path} ({str(e)[:60]})")
                time.sleep(5)
        print(f"{'ok' if out.exists() else 'FAILED':6s} {f.path}")
    if not a.list:
        missing = [n for n in EXPECTED if not (RAW / n).exists()]
        print("all expected files present" if not missing else f"MISSING: {missing}")


if __name__ == "__main__":
    main()
