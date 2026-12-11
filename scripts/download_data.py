"""Download the H&M CSV files from Kaggle (needs ~/.kaggle/kaggle.json and accepted rules).

Images (~30 GB) are not downloaded here; see scripts/download_images.py.
"""
import logging
import zipfile

from hmrec.config import KAGGLE_COMPETITION, RAW_DIR

FILES = ("articles.csv", "customers.csv", "transactions_train.csv")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if (RAW_DIR / name).exists():
            logging.info("%s already present", name)
            continue
        logging.info("downloading %s", name)
        api.competition_download_file(KAGGLE_COMPETITION, name, path=str(RAW_DIR), quiet=False)
        archive = RAW_DIR / f"{name}.zip"
        if archive.exists():
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(RAW_DIR)
            archive.unlink()


if __name__ == "__main__":
    main()
