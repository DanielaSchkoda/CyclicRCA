# Copyright [Amazon.com](http://amazon.com/), Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Code adapted from https://github.com/phamquiluan/RCAEval

import requests
import zipfile
import os

files = [
    "online-boutique.zip",
    "rca_circa.zip",
    "rca_rcd.zip",
    "sock-shop-1.zip",
    "sock-shop-2.zip",
    "train-ticket.zip",
]

base_url = "https://zenodo.org/records/13305663/files/"
target_dir = "data"
os.makedirs(target_dir, exist_ok=True)

for filename in files:
    url = f"{base_url}{filename}?download=1"
    zip_path = os.path.join(target_dir, filename)
    print(f"Downloading {filename}...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"Extracting {filename}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(target_dir)
    os.remove(zip_path)
print("All files downloaded and extracted.")
