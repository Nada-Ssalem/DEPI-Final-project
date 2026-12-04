from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.normalize import Normalizer, SYN
from src.parse import parse_name
from src.severity import rate as severity_rate

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "processed"

_REQUIRED_DDI = {"Drug 1", "Drug 2", "Interaction Description"}
_REQUIRED_EG = {"name", "active", "price"}


def _load_csv(path: Path, required_cols: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    df = pd.read_csv(path)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return df


def clean_ddi(ddi: pd.DataFrame) -> pd.DataFrame:
    ddi = ddi.copy()

    ddi = ddi.dropna(
        subset=["Drug 1", "Drug 2", "Interaction Description"]
    ).reset_index(drop=True)

    ddi["Drug 1"] = (
        ddi["Drug 1"].astype(str).str.lower().str.strip()
        .map(lambda n: SYN.get(n, n))
    )
    ddi["Drug 2"] = (
        ddi["Drug 2"].astype(str).str.lower().str.strip()
        .map(lambda n: SYN.get(n, n))
    )

    rated = ddi["Interaction Description"].map(severity_rate)
    ddi["level"] = rated.map(lambda t: t[0])
    ddi["mechanism"] = rated.map(lambda t: t[1])

    pairs = pd.DataFrame({"a": ddi["Drug 1"], "b": ddi["Drug 2"]})
    ddi["_key"] = pairs.min(axis=1) + "||" + pairs.max(axis=1)
    ddi = (
        ddi.sort_values("level", ascending=False, kind="stable")
        .drop_duplicates("_key", keep="first")
        .sort_index()
        .reset_index(drop=True)
    )
    return ddi[["Drug 1", "Drug 2", "Interaction Description", "level", "mechanism"]]


def build_vocab(ddi: pd.DataFrame) -> set[str]:
    names = set(ddi["Drug 1"]).union(set(ddi["Drug 2"]))
    return {SYN.get(n, n) for n in names}


def _safe_parse(name: str) -> dict:
    try:
        return parse_name(name)
    except Exception as exc:
        print(f"[parse_name] failed for {name!r}: {exc}")
        return {"form": None, "strength": (), "pack_qty": None, "pack_unit": None}


def prepare_products(eg: pd.DataFrame, norm: Normalizer) -> pd.DataFrame:
    eg = eg.copy()
    eg["name"] = eg["name"].astype(str).str.lower().str.strip()
    eg["active"] = eg["active"].astype(str).str.lower().str.strip()
    eg["price"] = pd.to_numeric(eg["price"], errors="coerce")
    eg = eg[eg["price"] > 0].drop_duplicates("name").reset_index(drop=True)

    prod = eg["active"].map(norm.product)
    eg["ingredients"] = prod.map(lambda d: sorted(d["ingredients"]))
    eg["unmatched"] = prod.map(lambda d: d["unmatched"])
    eg["full_key"] = prod.map(lambda d: d["full_key"])

    parsed = eg["name"].map(_safe_parse).apply(pd.Series)
    parsed["strength"] = parsed["strength"].map(list)
    eg = pd.concat([eg, parsed], axis=1)

    eg["pack_qty"] = pd.to_numeric(eg["pack_qty"], errors="coerce").replace(0, np.nan)
    eg["unit_price"] = eg["price"] / eg["pack_qty"]
    return eg


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    ddi_raw = _load_csv(DATA / "ddi.csv", _REQUIRED_DDI)
    eg_raw = _load_csv(DATA / "eg_drugs.csv", _REQUIRED_EG)

    ddi = clean_ddi(ddi_raw)
    ddi.to_parquet(OUT / "ddi_clean.parquet", index=False)

    norm = Normalizer(build_vocab(ddi))
    products = prepare_products(eg_raw, norm)
    products.to_parquet(OUT / "products.parquet", index=False)


if __name__ == "__main__":
    main()