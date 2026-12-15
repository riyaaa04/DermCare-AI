"""
01_prepare_data.py
Downloads a stratified, reproducible subset of Fitzpatrick17k images,
verifies image integrity, and generates EDA plots for skin-tone & class imbalance.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def map_skin_tone(scale: int) -> str:
    if scale in (1, 2):
        return "Light (1-2)"
    elif scale in (3, 4):
        return "Medium (3-4)"
    elif scale in (5, 6):
        return "Dark (5-6)"
    return "Unknown"


def download_image(row, img_dir: str, timeout: int = 8):
    md5 = row["md5hash"]
    url = row["url"]
    out_path = os.path.join(img_dir, f"{md5}.jpg")
    if os.path.exists(out_path):
        try:
            with Image.open(out_path) as im:
                im.verify()
            return md5, out_path, True
        except Exception:
            os.remove(out_path)

    headers = {"User-Agent": "Mozilla/5.0 (Academic Research; Fitzpatrick17k Audit)"}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            im = Image.open(BytesIO(resp.content)).convert("RGB")
            im.save(out_path, "JPEG", quality=90)
            return md5, out_path, True
    except Exception:
        pass
    return md5, None, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/fitzpatrick17k.csv")
    parser.add_argument("--img_dir", default="data/images")
    parser.add_argument("--out_csv", default="data/clean_metadata.csv")
    parser.add_argument("--max_per_group", type=int, default=400,
                        help="Max candidate images per skin-tone group to keep runtime fast")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.img_dir, exist_ok=True)
    os.makedirs("outputs/figures", exist_ok=True)

    df = pd.read_csv(args.csv)
    print(f"Raw dataset rows: {len(df)}")

    # Filter valid Fitzpatrick scale (1-6) and non-null URLs/labels
    df = df[df["fitzpatrick_scale"].isin([1, 2, 3, 4, 5, 6])].copy()
    df = df.dropna(subset=["url", "three_partition_label", "md5hash"]).copy()
    df["skin_tone_group"] = df["fitzpatrick_scale"].apply(map_skin_tone)

    # Full dataset EDA before subsampling
    plt.figure(figsize=(10, 5))
    order = ["Light (1-2)", "Medium (3-4)", "Dark (5-6)"]
    ax = sns.countplot(data=df, x="skin_tone_group", hue="three_partition_label", order=order)
    plt.title("Fitzpatrick17k Full Dataset Distribution by Skin Tone & Diagnosis")
    plt.xlabel("Fitzpatrick Skin Tone Group")
    plt.ylabel("Image Count")
    plt.legend(title="Diagnosis (3-Partition)")
    plt.tight_layout()
    plt.savefig("outputs/figures/eda_full_distribution.png", dpi=150)
    plt.close()

    # Print full dataset proportions
    print("\nFull dataset skin-tone counts:")
    print(df["skin_tone_group"].value_counts())

    # Stratified candidate sampling per skin-tone group (preserving class ratios)
    sampled_dfs = []
    for grp, gdf in df.groupby("skin_tone_group"):
        if len(gdf) > args.max_per_group:
            gdf_sample, _ = train_test_split(
                gdf,
                train_size=args.max_per_group,
                stratify=gdf["three_partition_label"],
                random_state=42,
            )
            sampled_dfs.append(gdf_sample)
        else:
            sampled_dfs.append(gdf)

    cand_df = pd.concat(sampled_dfs, ignore_index=True)
    print(f"\nDownloading {len(cand_df)} candidate images...")

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(download_image, row, args.img_dir): row["md5hash"]
            for _, row in cand_df.iterrows()
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            md5, path, ok = fut.result()
            if ok:
                results[md5] = path

    clean_df = cand_df[cand_df["md5hash"].isin(results)].copy()
    clean_df["image_path"] = clean_df["md5hash"].map(results)

    # Train / Val / Test stratified split (70 / 15 / 15) on skin_tone_group + three_partition_label
    clean_df["strat_key"] = clean_df["skin_tone_group"] + "_" + clean_df["three_partition_label"]
    train_df, temp_df = train_test_split(
        clean_df, test_size=0.30, stratify=clean_df["strat_key"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["strat_key"], random_state=42
    )
    clean_df.loc[train_df.index, "split"] = "train"
    clean_df.loc[val_df.index, "split"] = "val"
    clean_df.loc[test_df.index, "split"] = "test"

    clean_df.to_csv(args.out_csv, index=False)
    print(f"\nSaved {len(clean_df)} verified images to {args.out_csv}")
    print(clean_df.groupby(["split", "skin_tone_group"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
