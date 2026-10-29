"""Project model loaders. Files are downloaded on this server and manifest-verified."""
from pathlib import Path
import importlib.util
import json
import sys
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
NORMALIZATION = {
    "cifar10": ([.4914,.4822,.4465],[.2023,.1994,.2010]),
    "cifar100": ([.5070,.4865,.4409],[.2673,.2564,.2761]),
    "imagenet": ([.485,.456,.406],[.229,.224,.225]),
}
def verified_checkpoint(asset, filename):
    marker = ROOT / "manifests" / ("asset_" + asset + ".json")
    state = json.loads(marker.read_text())
    if state["status"] != "ready":
        raise RuntimeError(f"Checkpoint is not ready: {asset}")
    return ROOT / "checkpoints" / filename

def module_from_file(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

class NormalizeInput(nn.Module):
    """Accept RGB float tensors in [0,1]; augmentations precede normalization."""
    def __init__(self, network, dataset):
        super().__init__()
        self.network = network
        mean, std = NORMALIZATION[dataset]
        self.register_buffer("mean", torch.tensor(mean)[None,:,None,None])
        self.register_buffer("std", torch.tensor(std)[None,:,None,None])
    def forward(self, x):
        return self.network((x-self.mean)/self.std)

def vision_model(dataset="cifar10", architecture="resnet20", device="cpu"):
    if dataset in ("cifar10","cifar100"):
        name = dataset + "_" + architecture
        mod = module_from_file("author_cifar_resnet", ROOT/"third_party/pytorch-cifar-models/pytorch_cifar_models/resnet.py")
        network = getattr(mod, name)(pretrained=False)
        marker = json.loads((ROOT/"manifests"/("asset_"+name+".json")).read_text())
        checkpoint = verified_checkpoint(name, marker["filename"])
    elif dataset == "imagenet" and architecture == "resnet50":
        from torchvision.models import resnet50
        network = resnet50(weights=None)
        checkpoint = verified_checkpoint("resnet50","resnet50-11ad3fa6.pth")
    else:
        raise ValueError((dataset, architecture))
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return NormalizeInput(network,dataset).to(device).eval()

class AudioClassifier(nn.Module):
    """CNN14 log-mel frontend, pretrained embedding and NEW single-label head."""
    def __init__(self, backbone, classes):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(2048, classes)
    def forward(self, waveform):
        return self.head(self.backbone(waveform)["embedding"])

def audio_model(classes, device="cpu"):
    folder = ROOT/"third_party/PANNs/pytorch"
    sys.path.insert(0,str(folder))
    module = module_from_file("author_panns_models",folder/"models.py")
    backbone = module.Cnn14(sample_rate=32000,window_size=1024,hop_size=320,
                            mel_bins=64,fmin=50,fmax=14000,classes_num=527)
    path = verified_checkpoint("panns_cnn14","Cnn14_mAP=0.431.pth")
    state = torch.load(path,map_location="cpu",weights_only=True)
    backbone.load_state_dict(state["model"],strict=True)
    # AudioSet head is unused for our single-label classifiers.
    backbone.fc_audioset.requires_grad_(False)
    return AudioClassifier(backbone,classes).to(device).eval()
