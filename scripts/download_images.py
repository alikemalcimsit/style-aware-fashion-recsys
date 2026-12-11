"""Download only the product images of articles that appear in our splits.

The full image archive is ~30 GB; we need a fraction of it, so files are fetched one by
one from the Kaggle competition with a few parallel workers. Re-running skips existing files.
"""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from hmrec.config import IMAGE_DIR, KAGGLE_COMPETITION, PROCESSED_DIR
from hmrec.data.io import image_path
from hmrec.data.store import load_split

WORKERS = 8
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    needed = np.union1d(load_split(PROCESSED_DIR, "val").items["article_id"],
                        load_split(PROCESSED_DIR, "test").items["article_id"])
    todo = [a for a in needed if not image_path(IMAGE_DIR, a).exists()]
    logging.info("%d images needed, %d missing", len(needed), len(todo))

    def fetch(article_id: int) -> bool:
        target = image_path(IMAGE_DIR, article_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        remote = f"images/{target.parent.name}/{target.name}"
        try:
            api.competition_download_file(KAGGLE_COMPETITION, remote,
                                          path=str(target.parent), quiet=True)
            return True
        except Exception as err:  # some articles have no image on Kaggle
            logging.debug("no image for %s: %s", article_id, err)
            return False

    done = failed = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        for future in as_completed(pool.submit(fetch, a) for a in todo):
            done += 1
            failed += not future.result()
            if done % 1000 == 0:
                logging.info("%d / %d done (%d missing on Kaggle)", done, len(todo), failed)
    logging.info("finished: %d downloaded, %d unavailable", done - failed, failed)


if __name__ == "__main__":
    main()
