"""融合後の候補に採否の確率を付け、画素特徴の計算用に保存する。"""
import os
import pickle
import sys
from pathlib import Path

sys.path[:0] = ["src", "data", "eda"]
from submit_relink import choose

part = os.environ.get("PART", "test")
directory = Path(os.environ["OUT"])
with (directory / f"{part}.pkl").open("rb") as stream:
    candidates = choose(pickle.load(stream)[0])
candidates.drop(columns=["part"], errors="ignore").to_pickle(directory / f"{part}_choice.pkl")
print("choice", len(candidates), int(candidates.use.sum()))
