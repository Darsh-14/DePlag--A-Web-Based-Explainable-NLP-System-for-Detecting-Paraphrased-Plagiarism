"""Rebuild data/webis_fresh.csv, the Webis-CPC-11 sample read by scripts 13, 14, 15 and 17.

The sampled texts are not redistributed with this repository. Download Webis-CPC-11.zip from Zenodo
(https://doi.org/10.5281/zenodo.3251771) and run:
    python experiments/reproducibility/00_webis_sample.py path/to/Webis-CPC-11.zip

Rule: accepted paraphrases whose paraphrase has 30-85 words and whose original has at most 95 words, in file-name
order; drop the 160 paragraphs that 12_gwie_cross_encoder.py samples (seed 42); sample 200 of the rest (seed 2026).
The content hash is asserted, so a successful run gives exactly the sample used for the released results.
"""
import hashlib, os, re, sys, zipfile
import pandas as pd

SHA256 = "ecb9a5b8d80bbf855ecc3a2258c5d41301688a79baa1204f19dc10a39717a202"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "webis_fresh.csv")


def content_hash(df):
    h = hashlib.sha256()
    for r in df.itertuples(index=False):
        h.update(f"{r.webis_id}\x1f{r.text_a}\x1f{r.text_b}\n".encode("utf-8"))
    return h.hexdigest()


def main(zip_path):
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        def read(name):
            return " ".join(z.read(name).decode("utf-8", errors="ignore").split())

        for meta in sorted(n for n in z.namelist() if n.endswith("-metadata.txt")):
            if not re.search(r"Paraphrase:\s*yes", read(meta), re.I):
                continue
            stem = meta[: -len("-metadata.txt")]
            a, b = read(f"{stem}-original.txt"), read(f"{stem}-paraphrase.txt")
            if 30 <= len(b.split()) <= 85 and len(a.split()) <= 95:
                rows.append(dict(webis_id=int(stem.split("/")[-1]), text_a=a, text_b=b))
    pool = pd.DataFrame(rows)
    rest = pool.drop(pool.sample(160, random_state=42).index)
    sample = rest.sample(200, random_state=2026)
    print(f"eligible {pool.shape}, after dropping the script 12 sample {rest.shape}, sampled {sample.shape}")
    digest = content_hash(sample)
    if digest != SHA256:
        raise SystemExit(f"content hash {digest} differs from the released sample {SHA256}")
    sample.to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
