"""Fetch the released plain Tiny ImageNet ResNet18; CPU-only structural audit."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

R = Path('/liuyunfan/kasra/ccn-vision-audio')
COMMIT = 'a7a2ee6f735bbc1b3d8c7c4f9ecdd02c6a75fc1e'
BASE = 'https://raw.githubusercontent.com/alvinwan/neural-backed-decision-trees/' + COMMIT + '/'
URL = 'https://github.com/alvinwan/neural-backed-decision-trees/releases/download/0.0.1/ckpt-TinyImagenet200-ResNet18.pth'
DEST = R/'checkpoints/ckpt-TinyImagenet200-ResNet18.pth'
MANIFEST = R/'manifests/tiny_model.json'


def save(obj):
    obj['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = MANIFEST.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(MANIFEST)


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    record = dict(status='downloading', architecture='ResNet18, 3x3 stride-1 stem, no maxpool, 200 classes',
                  url=URL, source_commit=COMMIT, release_asset_id=18908871, expected_bytes=45147404,
                  path=str(DEST), gpu_experiments_started=False, clean_accuracy_verified=False,
                  normalization=dict(mean=[.4802,.4481,.3975], std=[.2302,.2265,.2262]),
                  preprocessing='RGB, native 64x64, ToTensor, Normalize; no resize/crop at evaluation',
                  class_mapping='Lexicographically sorted Tiny ImageNet wnids, matching upstream ImageFolder',
                  checkpoint_variant='Plain neural-network baseline; no tree supervision/inference wrapper',
                  publisher_checksum_available=False)
    save(record)
    try:
        ref = R/'reference/tiny_resnet18_nbdt'
        ref.mkdir(parents=True, exist_ok=True)
        for name in ['nbdt/models/resnet.py', 'nbdt/data/imagenet.py', 'nbdt/models/utils.py', 'README.md', 'LICENSE', 'main.py']:
            target = ref/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with urllib.request.urlopen(BASE+name, timeout=60) as response:
                    target.write_bytes(response.read())
        if not DEST.exists():
            partial = DEST.with_suffix('.pth.part')
            for attempt in range(8):
                result = subprocess.run(['curl','-L','--fail','--retry','3','--retry-delay','5',
                                         '--connect-timeout','20','--speed-time','120','--speed-limit','1024',
                                         '-C','-','-o',str(partial),URL])
                if result.returncode == 0:
                    break
                time.sleep(5)
            result.check_returncode()
            assert partial.stat().st_size == record['expected_bytes']
            partial.replace(DEST)
        assert DEST.stat().st_size == record['expected_bytes']
        record.update(status='auditing', bytes=DEST.stat().st_size,
                      sha256=hashlib.sha256(DEST.read_bytes()).hexdigest())
        save(record)
        import torch
        import numpy as np
        from torchvision.models import resnet18
        torch.set_num_threads(2)
        # The old release stores its accuracy as a NumPy scalar. Allow only
        # those standard numeric types, retaining the restricted unpickler.
        with torch.serialization.safe_globals([
            (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
            np.dtype, type(np.dtype('float64')), type(np.dtype('float32')),
        ]):
            checkpoint = torch.load(DEST, map_location='cpu', weights_only=True)
        raw = checkpoint['net']
        state = {}
        for key, value in raw.items():
            key = key.removeprefix('module.').replace('.shortcut.', '.downsample.')
            if key.startswith('linear.'):
                key = 'fc.' + key[len('linear.'):]
            state[key] = value
        model = resnet18(weights=None, num_classes=200)
        model.conv1 = torch.nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
        model.maxpool = torch.nn.Identity()
        model.load_state_dict(state, strict=True)
        model.eval()
        assert all(torch.isfinite(v).all() for v in state.values())
        with torch.inference_mode():
            out = model(torch.zeros(2,3,64,64))
        assert out.shape == (2,200) and torch.isfinite(out).all()
        record.update(status='ready', strict_state_dict_load=True, cpu_smoke_output_shape=list(out.shape),
                      parameters=sum(p.numel() for p in model.parameters()),
                      batchnorm_layers=sum(isinstance(m,torch.nn.BatchNorm2d) for m in model.modules()),
                      checkpoint_reported_accuracy=float(checkpoint['acc']) if 'acc' in checkpoint else None,
                      checkpoint_epoch=int(checkpoint['epoch']) if 'epoch' in checkpoint else None,
                      adapter='torchvision ResNet18 with 3x3/stride1 stem and Identity maxpool; module prefix removed, shortcut->downsample, linear->fc',
                      source_file_sha256={str(p.relative_to(ref)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ref.rglob('*') if p.is_file()})
        save(record)
        print(json.dumps(record,indent=2),flush=True)
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        save(record)
        raise


if __name__ == '__main__':
    main()
