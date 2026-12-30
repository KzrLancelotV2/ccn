# Implementation settings

These settings accompany Appendix A. The benchmark scores and comparison scopes are specified in the paper.

## Source data and checkpoints

Inputs are RGB values divided by 255. The triples below are channel means and standard deviations, in RGB order.

| Dataset | Image size | Means | Standard deviations | Checkpoint |
| --- | --- | --- | --- | --- |
| CIFAR-10 | 32 × 32 | .4914, .4822, .4465 | .2023, .1994, .2010 | ResNet-20 SHA256 prefix 4118986f0df7 |
| CIFAR-100 | 32 × 32 | .5070, .4865, .4409 | .2673, .2564, .2761 | ResNet-20 SHA256 prefix 23dac2f1bc53 |
| Tiny ImageNet | 64 × 64 | .4802, .4481, .3975 | .2302, .2265, .2262 | ResNet-18 SHA256 prefix 8db227dd087e |

The CIFAR-10 VGG16-BN checkpoint is cifar10_vgg16_bn-6ee7ea24.pt. Tiny ImageNet uses the Neural-Backed Decision Trees 0.0.1 ResNet-18 classifier with a 3 × 3, stride-one stem, no initial max-pooling and 200 outputs. Class IDs are sorted lexicographically. The corruptions use Tiny ImageNet-C (Fixed), Zenodo record 8206060.

The stratified CIFAR evaluation split uses seed 20261023. Class moments use 200 source-training images per class (seed 1701). Temperature fitting uses 100 source images per class and checking uses 50 (seed 241024). The source class prior is uniform.

| Dataset and backbone | Fitted temperature | Balanced BN momentum | Balanced BN class-balancing parameter |
| --- | ---: | ---: | ---: |
| CIFAR-10 ResNet-20 | 1.5973723 | .01 | 0 |
| CIFAR-10 VGG16-BN | 1.9270260 | .01 | 0 |
| CIFAR-100 ResNet-20 | 1.2449613 | .05 | .1 |
| Tiny ImageNet ResNet-18 | .6680193 | .05 | .1 |

Source moments are accumulated in float64 and stored in float32. Target variances use the population convention. The denominator for EM responsibilities is floored at 1e-30. Partial batches use their actual size. For the main evaluation batch size is 64, with ordering seeds 101, 202 and 303.

## Baseline implementations

| Method | Source code revision or implementation | Settings |
| --- | --- | --- |
| TENT | Author revision e9e926a668d8 | Adam, learning rate .001, one step per batch. |
| EATA | Author revision f739b3668cc7 | SGD, learning rate .005, momentum .9, entropy threshold .4 log(K), diversity threshold .4, Fisher coefficient 1, 2,000 source examples. The Fisher pool uses a seed-1701 permutation. For context the authors' ImageNet settings use learning rate .00025, Fisher coefficient 2,000 and diversity threshold .05. |
| TRIBE / Balanced BN | Author revision 3fbd52242d87 | TRIBE uses Adam at .001, one step, loss coefficient .5, entropy parameter .05 for CIFAR-10 and .2 for CIFAR-100. The Balanced BN parameters are in the table above. Tiny ImageNet-C uses the CIFAR-100 TRIBE settings. |
| UnMix-TNS | Author revision 8245340e7118 | 16 components, temperature .07, initial mixing weight .5 and momentum .1. |
| TTN | Independent implementation | 1,024 source images for the interpolation-weight prior, 30 epochs of source post-training, batch size 200, Adam at .001, cosine decay, unit prior regularizer and interpolation weights projected to [0,1]. Prior augmentations use color jitter (.4, .4, .4, .1), inversion probability .5 and grayscale probability .2. Post-training uses the TRIBE/CoTTA image transform without Gaussian noise. |
| Hybrid-TTN | Independent implementation | Rank channels by squared one-dimensional Wasserstein sensitivity. Increase the source-statistic channel fraction linearly with BN depth, rounding upward. The standalone estimate counts hard predictions from a uniform-prior pass. |
| NOTE | Author revision a714a2a2a940 | Install instance-aware BN before source training. Use all clean training data, 200 epochs from seed 0, batch size 128, SGD with learning rate .1, momentum .9, Nesterov, weight decay .0005 and per-update cosine decay. Keep the final checkpoint. Random crop padding is four pixels for CIFAR and eight for Tiny ImageNet, with horizontal flips. Online settings are instance-aware BN k = 4, BN momentum .01, prediction-balanced reservoir capacity 64, one epoch every 64 observations, and Adam at .0001 with effective weight decay .0005. |
| TENT+LATTA | Author revision 1dcd28e51f89 | TENT_LA_APX, tau = 1, prior momentum .1, zero warmup, one Adam step at .001 per batch, zero weight decay. A separate two-batch implementation check used fixed source batches. |
| UniTTA | Author revision c41bce75f9e2 | Use (eta, gamma) = (.01, 0) for CIFAR-10 with either backbone, (.05, .1) for CIFAR-100 and (.5, .5) for Tiny ImageNet-C (the authors' ImageNet settings, with at most 32 domains). For domain prediction use the first BN of the middle residual stage on ResNet-20, layer3.0.bn1 on ResNet-18 and features.15 on VGG16-BN. Return the probability output and retain the confidence filter. The supplied stream replaces the original Markov sampler. |
| DART | Independent BNAdapt with source-trained prediction refiner | The full K × K refiner uses hidden width 1,000, learning rate .001, regularization .1, batch size 64 and source seed 101. CIFAR-10 and VGG16-BN use 50 epochs, Dirichlet concentration 10 and 250 chunks. CIFAR-100 and Tiny ImageNet-C use 100 epochs, concentration .1 and 1,000 chunks. Allocate each class across chunks with a capacity mask, permute class blocks within each chunk and pair with an independently permuted source batch for regularization. Every epoch uses all source-training examples. Set test-logit scale to 1.1 for CIFAR-100 and Tiny ImageNet-C and to 1 otherwise. |

The 2,200 evaluated streams per method for UniTTA and DART were checked against saved predictions and recomputed metrics. Source refiner training is excluded from inference timing.

## Feature measurements and timing

The post-BN alignment diagnostic uses batches 0, 1, 35, 70, 105 and 139 and layers bn1, layer2.1.bn1 and layer3.2.bn2. In the class-separation ratio the between-class sum weights each class mean's squared distance to the batch mean by its sample count. The within-class sum adds each image's squared distance to its class mean. Its numerical denominator floor is 1e-12. L40 timings used PyTorch 2.7.1 and CUDA 12.6.
