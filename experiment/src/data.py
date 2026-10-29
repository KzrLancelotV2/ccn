"""Verified datasets and explicit source-only calibration selection."""
from pathlib import Path
import json
import numpy as np
from torch.utils.data import Subset
from torchvision import datasets,transforms
from .models import ROOT

def require_asset(name):
    state = json.loads((ROOT/"manifests"/("asset_"+name+".json")).read_text())
    if state["status"]!="ready":
        raise RuntimeError(f"Dataset not ready: {name}")
    return state

def cifar(dataset,train):
    require_asset(dataset)
    cls = datasets.CIFAR10 if dataset=="cifar10" else datasets.CIFAR100
    return cls(str(ROOT/"data"/dataset),train=train,download=False,transform=transforms.ToTensor())

def calibration_subset(dataset,per_class=200,seed=1701):
    labels = np.asarray(dataset.targets)
    rng = np.random.default_rng(seed)
    ids = []
    for category in np.unique(labels):
        available = np.flatnonzero(labels==category)
        if len(available)<per_class:
            raise ValueError("Insufficient source examples")
        ids.extend(rng.permutation(available)[:per_class])
    ids = np.asarray(ids)
    rng.shuffle(ids)
    return Subset(dataset,ids.tolist()),ids

def cifar_heldout_ids(labels):
    """Preserve original CIFAR development/evaluation partition exactly."""
    labels = np.asarray(labels)
    classes = int(labels.max()+1)
    ndev = 100 if classes==10 else 10
    rng = np.random.default_rng(20261023)
    dev,test = [],[]
    for category in range(classes):
        ids = rng.permutation(np.flatnonzero(labels==category))
        dev.extend(ids[:ndev]); test.extend(ids[ndev:])
    return np.sort(dev),np.sort(test)

def speech_manifest():
    require_asset("speech_commands_v2")
    base = ROOT/"data/speech_commands_v2"
    validation = set((base/"validation_list.txt").read_text().splitlines())
    testing = set((base/"testing_list.txt").read_text().splitlines())
    if validation & testing:
        raise ValueError("Official split overlap")
    words = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("_"))
    if len(words)!=35:
        raise ValueError(f"Expected 35 word classes, found {len(words)}")
    rows = []
    for label,word in enumerate(words):
        for path in sorted((base/word).glob("*.wav")):
            relative = path.relative_to(base).as_posix()
            split = "validation" if relative in validation else "test" if relative in testing else "train"
            speaker = path.stem.split("_nohash_")[0]
            rows.append(dict(path=str(path),class_name=word,label=label,split=split,speaker=speaker))
    found = {Path(r["path"]).relative_to(base).as_posix() for r in rows}
    if not (validation|testing)<=found:
        raise ValueError("Missing official split audio")
    groups = {s:{r["speaker"] for r in rows if r["split"]==s} for s in ("train","validation","test")}
    for a,b in (("train","test"),("train","validation"),("validation","test")):
        if groups[a]&groups[b]:
            raise ValueError("Speaker leakage across splits")
    return rows

def urban_manifest():
    import csv
    require_asset("urbansound8k")
    base = ROOT/"data/urbansound8k/UrbanSound8K"
    rows = []
    with (base/"metadata/UrbanSound8K.csv").open() as f:
        for row in csv.DictReader(f):
            path = base/"audio"/("fold"+row["fold"])/row["slice_file_name"]
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append(dict(path=str(path),fold=int(row["fold"]),label=int(row["classID"]),
                             class_name=row["class"],recording=row["fsID"]))
    if len(rows)!=8732 or {r["fold"] for r in rows}!=set(range(1,11)):
        raise ValueError("Incomplete official UrbanSound8K")
    groups = {}
    for row in rows:
        groups.setdefault(row["recording"],set()).add(row["fold"])
    if any(len(folds)>1 for folds in groups.values()):
        raise ValueError("Recording group crosses official folds")
    return rows
