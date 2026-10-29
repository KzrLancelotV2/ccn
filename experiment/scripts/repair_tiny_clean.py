from prepare_assets import fetch
from prepare_tiny import ASSETS
a = dict(ASSETS[0], url='https://image-net.org/data/tiny-imagenet-200.zip')
fetch(a)
