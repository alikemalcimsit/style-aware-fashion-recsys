"""Frozen CLIP image and text embeddings for articles (extracted once, offline)."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from hmrec.data.io import image_path

log = logging.getLogger(__name__)
MODEL_NAME, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
FEATURE_KINDS = ("image", "text", "both")


def article_prompt(row: pd.Series) -> str:
    """Short natural-language description used as CLIP text input (CLIP truncates at 77 tokens)."""
    parts = [row.get("colour_group_name", ""), row.get("graphical_appearance_name", ""),
             row.get("product_type_name", ""), "-", row.get("prod_name", "")]
    head = " ".join(p for p in parts if p and p != "Unknown")
    desc = str(row.get("detail_desc", ""))
    return f"{head}. {desc}"[:300]


def load_clip(device: torch.device):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    return model.eval().to(device), preprocess, tokenizer


@torch.no_grad()
def encode_texts(texts: list[str], model, tokenizer, device, batch: int = 256) -> np.ndarray:
    out = []
    for start in range(0, len(texts), batch):
        tokens = tokenizer(texts[start:start + batch]).to(device)
        out.append(torch.nn.functional.normalize(model.encode_text(tokens), dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def encode_images(paths: list[Path], model, preprocess, device,
                  batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Return embeddings and a mask of which images existed and could be read."""
    dim = model.visual.output_dim
    feats = np.zeros((len(paths), dim), dtype=np.float32)
    found = np.zeros(len(paths), dtype=bool)
    for start in range(0, len(paths), batch):
        images, rows = [], []
        for row, path in enumerate(paths[start:start + batch], start=start):
            try:
                images.append(preprocess(Image.open(path).convert("RGB")))
                rows.append(row)
            except (FileNotFoundError, OSError) as err:
                log.debug("image skipped %s: %s", path, err)
        if images:
            emb = model.encode_image(torch.stack(images).to(device))
            feats[rows] = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()
            found[rows] = True
        if start % (batch * 20) == 0:
            log.info("images %d / %d", start, len(paths))
    return feats, found


def build_features(articles: pd.DataFrame, image_dir: Path, device: torch.device) -> pd.DataFrame:
    """One row per article: article_id, text vector, image vector (text vector if no image)."""
    model, preprocess, tokenizer = load_clip(device)
    text = encode_texts([article_prompt(r) for _, r in articles.iterrows()],
                        model, tokenizer, device)
    paths = [image_path(image_dir, a) for a in articles["article_id"]]
    image, found = encode_images(paths, model, preprocess, device)
    log.info("images found for %d / %d articles", found.sum(), len(found))
    image = np.where(found[:, None], image, text)  # shared space: text stands in for a missing photo
    return pd.DataFrame({"article_id": articles["article_id"].to_numpy(),
                         "has_image": found, "text": list(text), "image": list(image)})


def features_for_items(features: pd.DataFrame, article_ids: np.ndarray, kind: str) -> np.ndarray:
    """Feature matrix aligned with a split's item order."""
    if kind not in FEATURE_KINDS:
        raise ValueError(f"kind must be one of {FEATURE_KINDS}, got {kind!r}")
    table = features.set_index("article_id").loc[article_ids]
    text, image = np.stack(table["text"].to_numpy()), np.stack(table["image"].to_numpy())
    return {"image": image, "text": text, "both": np.hstack([image, text])}[kind]
