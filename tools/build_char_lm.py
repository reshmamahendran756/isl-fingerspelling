"""Build the character n-gram LM used for spelling correction (src/utils/char_lm.py).

Sources (all cleaned with the same clean_text as the transcripts: a-z and space):
  isl_fs_train  ISL-FS transcripts of the standard split's TRAIN set only (never val/test)
  isign         iSign fingerspelling segment labels (src/data/isign.load_segments; the
                public ISL-FS CSVs, clips whose source video is in no val/test set)
  names         public lists (downloaded once into data/lm/sources/, see --download):
                  - Wikidata (CC0): English labels of the given names (P735) and family
                    names (P734) of people with Indian citizenship (P27 = Q668), the most
                    frequent 6,000 of each
                  - GeoNames IN dump (CC BY 4.0, https://www.geonames.org): Indian places
                    with population >= 5,000, states and districts (ASCII names)
                  - data/names.txt (our hand-written demo name list)
Every distinct text of a source counts once (times the source weight).

Outputs (data/ is never committed; data/lm/SOURCES.md records what was used):
  data/lm/char_lm_<variant>.json     one LM per variant (see VARIANTS)
  data/lm/SOURCES.md                 sources, licences, counts
  results/lm/corpus_stats.json       counts + how many val/test texts appear verbatim in
                                     each source (to read the LM gain honestly)

Usage:
    python -m tools.build_char_lm --download     # fetch the public lists (once)
    python -m tools.build_char_lm                # build the LMs (standard split)
    python -m tools.build_char_lm --split signer_independent_fold1   # one LM for another split

--split <name>: the "all" LM with isl_fs_train = the TRAIN transcripts of THAT split, written
to data/lm/char_lm_all_<name>.json (+ results/lm/corpus_stats_<name>.json). Needed for the
signer folds: the standard train set contains clips of every fold's test signer, so the
standard LM would leak test words into the fold evaluation.
"""
import argparse
import csv
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from src.data import isign
from src.data.text import clean_text, has_digit
from src.utils.char_lm import CharNgramLM

SRC_DIR = Path("data/lm/sources")
OUT_DIR = Path("data/lm")
ANN = "data/raw/isl_fs_official/fingerspelling_annotations_updated.csv"
UA = "isl-fs-research-script/1.0 (academic project)"   # generic, no personal details
WIKIDATA_Q = ('SELECT ?name (COUNT(*) AS ?n) WHERE {{ ?p wdt:P27 wd:Q668 ; wdt:{prop} ?g . '
              '?g rdfs:label ?name . FILTER(LANG(?name) = "en") }} GROUP BY ?name '
              'ORDER BY DESC(?n) LIMIT 6000')
# variant -> {source: weight}; the best variant + alpha/beta are chosen on VALIDATION
VARIANTS = {"islfs": {"isl_fs_train": 1.0},
            "islfs_isign": {"isl_fs_train": 1.0, "isign": 1.0},
            "all": {"isl_fs_train": 1.0, "isign": 1.0, "names": 1.0}}


def download() -> None:
    """Fetch the public name / place lists (curl; nothing personal is sent)."""
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    for prop in ("P735", "P734"):
        subprocess.run(["curl", "-sS", "-m", "120", "-G", "-A", UA, "-H", "Accept: text/csv",
                        "--data-urlencode", "query=" + WIKIDATA_Q.format(prop=prop),
                        "https://query.wikidata.org/sparql",
                        "-o", str(SRC_DIR / f"wikidata_india_{prop}.csv")], check=True)
    subprocess.run(["curl", "-sS", "-m", "300", "-A", UA, "-o", str(SRC_DIR / "IN.zip"),
                    "https://download.geonames.org/export/dump/IN.zip"], check=True)


def clean_list(texts) -> list[str]:
    """clean_text every entry, drop empty ones and ones with digits, keep each once."""
    out = []
    for t in texts:
        t = str(t)
        if has_digit(t):
            continue
        c = clean_text(t)
        if len(c) >= 2:
            out.append(c)
    return sorted(set(out))


def load_names() -> dict[str, list[str]]:
    parts = {}
    for prop, name in (("P735", "wikidata_given_names"), ("P734", "wikidata_family_names")):
        rows = list(csv.DictReader(open(SRC_DIR / f"wikidata_india_{prop}.csv")))
        # initials like "K." are not names
        parts[name] = clean_list(r["name"] for r in rows if len(r["name"].strip(". ")) > 1)
    with zipfile.ZipFile(SRC_DIR / "IN.zip") as z:
        geo = pd.read_csv(io.TextIOWrapper(z.open("IN.txt"), encoding="utf-8"), sep="\t",
                          header=None, usecols=[2, 6, 7, 14], quoting=csv.QUOTE_NONE,
                          names=["ascii", "fclass", "fcode", "population"])
    keep = ((geo["fclass"] == "P") & (geo["population"] >= 5000)) | \
           geo["fcode"].isin(["ADM1", "ADM2"])
    parts["geonames_places"] = clean_list(geo.loc[keep, "ascii"])
    parts["demo_names_txt"] = clean_list(l.strip() for l in open("data/names.txt")
                                         if l.strip() and not l.startswith("#"))
    return parts


def split_texts(split: dict, ann) -> dict[str, list[str]]:
    """Cleaned transcripts of each part of a split. The LM only ever uses "train"; the check
    makes sure no val/test clip is in it (the split files are leak-checked too)."""
    held_out = set(split["val"]) | set(split["test"])
    assert not held_out & set(split["train"]), "a val/test clip is in the train list"
    return {k: [clean_text(ann[u]) for u in split[k]] for k in ("train", "val", "test")}


def main(args) -> None:
    if args.download:
        download()
    split_id = args.split or "standard"
    split = json.load(open(f"data/splits/{split_id}.json"))
    ann = pd.read_csv(ANN).set_index("uid")["text"]
    texts = split_texts(split, ann)
    seg, _ = isign.load_segments({"data": {}})
    name_parts = load_names()
    sources = {"isl_fs_train": sorted(set(texts["train"])),
               "isign": clean_list(seg["text"]),
               "names": sorted(set(sum(name_parts.values(), [])))}

    stats = {"sources": {k: len(v) for k, v in sources.items()},
             "names_parts": {k: len(v) for k, v in name_parts.items()}, "overlap": {}}
    for split_name in ("val", "test"):
        ts = texts[split_name]
        words = [w for t in ts for w in t.split()]
        stats["overlap"][split_name] = {
            src: {"texts_verbatim": sum(t in set(v) for t in ts), "n_texts": len(ts),
                  "words_verbatim": sum(w in {x for s in v for x in s.split()} for w in words),
                  "n_words": len(words)} for src, v in sources.items()}

    variants = VARIANTS if args.split is None else {"all": VARIANTS["all"]}
    suffix = "" if args.split is None else f"_{split_id}"
    stats["split"] = split_id
    for variant, weights in variants.items():
        lm = CharNgramLM(args.order)
        for src, w in weights.items():
            lm.fit(sources[src], weight=w)
        ppl = {k: round(lm.perplexity(texts[k]), 3) for k in ("train", "val")}
        lm.save(OUT_DIR / f"char_lm_{variant}{suffix}.json",
                meta={"order": args.order, "sources": weights, "perplexity": ppl,
                      "split": split_id})         # whose TRAIN texts are in it
        stats.setdefault("perplexity", {})[variant] = ppl
        print(variant + suffix, ppl, flush=True)

    Path("results/lm").mkdir(parents=True, exist_ok=True)
    json.dump(stats, open(f"results/lm/corpus_stats{suffix}.json", "w"), indent=1)
    if args.split is not None:      # SOURCES.md describes the standard build
        print(json.dumps(stats, indent=1))
        return
    (OUT_DIR / "SOURCES.md").write_text(
        "# Sources of the character LM (built by tools/build_char_lm.py)\n\n"
        f"- isl_fs_train: {stats['sources']['isl_fs_train']} distinct texts, ISL-FS standard TRAIN "
        "transcripts (CC BY-NC 4.0, research use)\n"
        f"- isign: {stats['sources']['isign']} distinct texts, iSign fingerspelling segment labels "
        "from the public ISL-FS CSVs\n"
        f"- wikidata_given_names: {stats['names_parts']['wikidata_given_names']}, "
        f"wikidata_family_names: {stats['names_parts']['wikidata_family_names']} "
        "(Wikidata, CC0; people with Indian citizenship, top 6,000 by frequency, downloaded 2026-12-17)\n"
        f"- geonames_places: {stats['names_parts']['geonames_places']} (GeoNames IN dump, CC BY 4.0, "
        "https://www.geonames.org; populated places >= 5,000 people, states, districts; downloaded 2026-12-17)\n"
        f"- demo_names_txt: {stats['names_parts']['demo_names_txt']} (data/names.txt, hand-written)\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", action="store_true", help="fetch the public lists first")
    p.add_argument("--order", type=int, default=5)
    p.add_argument("--split", default=None, help="build only the 'all' LM from THIS split's train texts")
    main(p.parse_args())
