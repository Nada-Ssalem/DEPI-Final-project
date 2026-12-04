from __future__ import annotations

from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from src.normalize import Normalizer, check_products
from src.severity import LEVEL

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

INTERACTION = "interaction"
NONE_FOUND = "none_found"
INCOMPLETE = "incomplete"

SEARCH_CUTOFF = 80


class Checker:
    def __init__(self, products: pd.DataFrame, ddi: pd.DataFrame):
        self.products = products.reset_index(drop=True)
        self.names = self.products["name"].tolist()
        self._by_name = {n: i for i, n in enumerate(self.names)}

        self.index: dict[frozenset, tuple] = {}
        for a, b, d, l, m in zip(
            ddi["Drug 1"],
            ddi["Drug 2"],
            ddi["Interaction Description"],
            ddi["level"],
            ddi["mechanism"],
        ):
            key = frozenset((a, b))
            l = int(l)
            if key not in self.index or l > self.index[key][1]:
                self.index[key] = (d, l, m)

        self.norm = Normalizer(set(ddi["Drug 1"]) | set(ddi["Drug 2"]))

    @classmethod
    def load(cls, folder: Path = PROCESSED) -> "Checker":
        products_path = folder / "products.parquet"
        ddi_path = folder / "ddi_clean.parquet"
        missing = [str(p) for p in (products_path, ddi_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Processed data is missing: " + ", ".join(missing)
                + ". Run `python -m src.preparation` first."
            )
        ddi = pd.read_parquet(ddi_path)
        if "mechanism" not in ddi.columns:
            raise FileNotFoundError(
                "Processed data is outdated (no 'mechanism' column). "
                "Re-run `python -m src.preparation`."
            )
        return cls(pd.read_parquet(products_path), ddi)

    def search(self, query: str, k: int = 8) -> list[str]:
        q = query.lower().strip()
        if not q:
            return []
        starts = [n for n in self.names if n.startswith(q)][:k]
        if len(starts) >= k:
            return starts
        fuzzy = [
            m
            for m, _, _ in process.extract(
                q, self.names, scorer=fuzz.WRatio, limit=k * 2, score_cutoff=SEARCH_CUTOFF
            )
        ]
        return list(dict.fromkeys(starts + fuzzy))[:k]

    def product(self, name: str) -> pd.Series:
        return self.products.iloc[self._by_name[name.lower().strip()]]

    def resolve_ingredients(self, names: list[str]) -> tuple[frozenset, list[str]]:
        matched, unmatched = set(), []
        for raw in names or []:
            raw = str(raw).strip()
            if not raw:
                continue
            hit, _ = self.norm.one(raw.lower())
            if hit:
                matched.add(hit)
            else:
                unmatched.append(raw)
        return frozenset(matched), unmatched

    def check(self, name_a: str, name_b: str) -> dict:
        a, b = self.product(name_a), self.product(name_b)
        return self.check_ingredients(
            name_a, frozenset(a["ingredients"]), list(a["unmatched"]),
            name_b, frozenset(b["ingredients"]), list(b["unmatched"]),
        )

    def check_ingredients(
        self,
        name_a: str, ia: frozenset, unmatched_a: list[str],
        name_b: str, ib: frozenset, unmatched_b: list[str],
    ) -> dict:
        ia, ib = frozenset(ia), frozenset(ib)

        pairs = sorted(
            check_products(ia, ib, self.index),
            key=lambda p: (p[0], p[1]),
        )

        found = []
        for x, y, meta in pairs:
            desc, lvl, mech = meta
            found.append({
                "a": x, "b": y, "description": desc,
                "level_num": lvl, "level_label": LEVEL[lvl], "mechanism": mech,
            })
        found.sort(key=lambda r: (-r["level_num"], r["a"], r["b"]))

        shared = sorted(ia & ib)
        unknown = [(name_a, list(unmatched_a)), (name_b, list(unmatched_b))]
        has_unknown = any(lst for _, lst in unknown) or not ia or not ib

        if found:
            status = INTERACTION
        elif has_unknown:
            status = INCOMPLETE
        else:
            status = NONE_FOUND

        return {
            "status": status,
            "interactions": found,
            "shared_ingredients": shared,
            "unknown": unknown,
            "has_unknown": has_unknown,
            "ingredients": {name_a: sorted(ia), name_b: sorted(ib)},
            "max_level": max((r["level_num"] for r in found), default=0),
        }
