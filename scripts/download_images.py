"""Download only the product images of articles that appear in our splits.

The competition archive is ~30 GB and per-file API downloads are rate-limited, so we ask
Kaggle once for the (signed) archive URL and read just the needed JPEGs out of the remote
zip with HTTP range requests. Re-running skips images that already exist.
"""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from remotezip import RemoteZip

from hmrec.config import IMAGE_DIR, KAGGLE_COMPETITION, PROCESSED_DIR
from hmrec.data.io import image_path
from hmrec.data.store import load_split

WORKERS = 32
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
    _local.zip.extract(name, path=IMAGE_DIR.parent)
    return True


def main() -> None:
    needed = np.union1d(load_split(PROCESSED_DIR, "val").items["article_id"],
                        load_split(PROCESSED_DIR, "test").items["article_id"])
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
