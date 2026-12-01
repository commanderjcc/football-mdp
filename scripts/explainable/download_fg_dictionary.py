"""Retain the upstream field dictionary used to audit environmental semantics."""
import argparse

from download_data import ROOT, download

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download("https://nflreadr.nflverse.com/articles/dictionary_pbp.html",
             ROOT/"data/explainable/field_goal/dictionary_pbp.html", force=args.force)
