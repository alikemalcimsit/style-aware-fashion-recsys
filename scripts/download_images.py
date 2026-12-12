"""Download the product images of the articles we need (split candidates, or --all).

The competition archive is ~30 GB and per-file API downloads are rate-limited, so we ask
Kaggle once for the (signed) archive URL and read just the needed JPEGs out of the remote
zip with HTTP range requests. Re-running skips images that already exist.
Images are stored downscaled (CLIP uses 224 px anyway) so the full catalog fits on disk.
"""
import argparse
import io
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image
from remotezip import RemoteZip

from hmrec.config import IMAGE_DIR, KAGGLE_COMPETITION, PROCESSED_DIR, RAW_DIR
from hmrec.data.io import image_path, load_articles
from hmrec.data.store import load_split

WORKERS = 32
MAX_SIDE = 320       # pixels; CLIP resizes to 224
JPEG_QUALITY = 88
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
_local = threading.local()


def archive_url() -> str:
    from kaggle.api.kaggle_api_extended import ApiDownloadDataFilesRequest, KaggleApi
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        request = ApiDownloadDataFilesRequest()
        request.competition_name = KAGGLE_COMPETITION
        response = client.competitions.competition_api_client.download_data_files(request)
        url = response.url
        response.close()
    return url


def remote_member(article_id: int) -> str:
    local = image_path(IMAGE_DIR, article_id)
    return f"images/{local.parent.name}/{local.name}"


def fetch(url: str, members: set[str], article_id: int) -> bool:
    name = remote_member(article_id)
    if name not in members:
        return False
    if not hasattr(_local, "zip"):
        _local.zip = RemoteZip(url)
    image = Image.open(io.BytesIO(_local.zip.read(name))).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    target = image_path(IMAGE_DIR, article_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    image.save(tmp, "JPEG", quality=JPEG_QUALITY)
    tmp.rename(target)  # never leave a half-written image behind
    return True


def needed_articles(all_articles: bool) -> np.ndarray:
    if all_articles:
        return load_articles(RAW_DIR)["article_id"].to_numpy()
    return np.union1d(load_split(PROCESSED_DIR, "val").items["article_id"],
                      load_split(PROCESSED_DIR, "test").items["article_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="every article in the catalog")
    needed = needed_articles(parser.parse_args().all)
    todo = [int(a) for a in needed if not image_path(IMAGE_DIR, a).exists()]
    logging.info("%d images needed, %d missing", len(needed), len(todo))
    if not todo:
        return
    url = archive_url()
    with RemoteZip(url) as archive:
        members = {info.filename for info in archive.infolist()}
    logging.info("archive lists %d files", len(members))

    done = unavailable = errors = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fetch, url, members, a): a for a in todo}
        for future in as_completed(futures):
            done += 1
            try:
                unavailable += not future.result()
            except Exception as err:  # keep going; a re-run retries the failures
                errors += 1
                logging.warning("article %s failed: %s", futures[future], err)
            if done % 2000 == 0:
                logging.info("%d / %d (no image: %d, errors: %d)", done, len(todo), unavailable, errors)
    logging.info("finished: %d downloaded, %d without image, %d errors",
                 done - unavailable - errors, unavailable, errors)


if __name__ == "__main__":
    main()
