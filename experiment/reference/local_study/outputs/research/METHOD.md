# Class-composition-corrected normalization (CCN)

This document specifies the tested method. It does not establish novelty, optimality outside its assumptions, or superiority before held-out evaluation.

## Contribution and attribution

The candidate contribution is **CCN's class-mixture-referenced normalization estimator**: use clean source class moments and an estimated current-batch class prior to separate changes in class composition from changes in activation location and scale. Transform the original BatchNorm moments by that estimated shift, with fixed shrinkage. The proposed contribution is this particular estimator and evidence about its behavior, not EM, label-shift correction, class-conditional moments, or affine moment alignment in general. The prior-work search has not established that every equivalent formulation is unpublished.

The evaluated system combines three distinguishable components: (1) an existing Hybrid-TTN warm-up and EM prior estimator, (2) CCN normalization, and (3) established EM output-prior adjustment. **CCN without output adjustment still uses EM internally.** Accordingly, neither the full-system gain nor the existing no-output-EM ablation alone isolates the normalization formula. The original Hybrid-TTN comparator uses hard pseudo-label frequencies internally, which is a further attribution confound.

The next frozen follow-up holds the warm-up logits and supplied prior fixed while changing only the normalizer. It crosses hard-frequency versus EM internal priors with Hybrid-TTN versus CCN, then reads out unadjusted logits, logits adjusted by the same warm-up prior, and logits adjusted by refined output EM. The primary attribution contrast is CCN versus Hybrid-TTN with the same EM prior and no output correction. This is a post-hoc attribution study after seeing the original results; no selected CCN parameters will be retuned.

## Source calibration

For a trained classifier with BatchNorm, collect each channel's class-conditional first and second raw activation moments on 200 clean training examples per class. The classifier remains in evaluation mode during this pass. Store those moments along with the original running mean and variance. No test images are used for source calibration. The backbone is pretrained; this study does not train new convolutional weights.

Write the class moments as m_c = E[z | y=c] and q_c = E[z² | y=c]. For an estimated current-batch class prior p, compute

    m_p = sum_c p_c m_c
    v_p = sum_c p_c q_c - m_p².

The between-class term is included through the raw second moment. Averaging only the class variances would be incorrect.

## Moment correction

For current-batch channel mean m_t and population variance v_t, estimate

    a = sqrt(v_t / v_p)
    b = m_t - a m_p.

Transform the stored running moments m_s and v_s:

    m_* = a m_s + b
    v_* = a² v_s.

The selected implementation mixes these with the original running moments using alpha=0.5:

    m_used = (1-alpha) m_s + alpha m_*
    v_used = (1-alpha) v_s + alpha v_*.

These are interpolated estimators, not the moments of a literal mixture distribution. No between-mean mixture term is added. Variance denominators have a numerical floor of 1e-8, and each BatchNorm's original epsilon is retained. Affine BatchNorm weights and all backbone weights remain fixed.

## Why class composition matters

Suppose the target channel is z_t = a z_s + b with a>0 shared across classes, and suppose its class prior p is known exactly. Then E[z_t]=a m_p+b and Var[z_t]=a² v_p. Substituting these into the estimator recovers the true a and b. Applying the transformed original normalization moments therefore yields the same standardized activation as applying the original normalization to z_s, apart from epsilon effects.

Under pure label shift (a=1, b=0), the corrected moments equal the stored source moments even when p is far from uniform. In contrast, ordinary test-batch normalization replaces source moments by moments of the altered class mixture.

This is a channel-level population identity. It is not a theorem guaranteeing classification accuracy in a finite deep network. Estimated priors, finite-sample noise, imperfect calibration, non-affine corruption, and accumulated upstream changes violate the ideal conditions. Shrinkage trades exact affine correction for lower estimation sensitivity.

## Exact sensitivity to a wrong class prior

The following calculation was added after freezing the experiments, as an analytic diagnostic. It did not change any method or selected parameter. It concerns unshrunk correction (alpha=1), exact population moments, a positive affine channel shift, and zero normalization epsilon. The selected method uses alpha=0.5, so it does not inherit this exact formula unchanged.

Let p be the true target prior and q the prior supplied to CCN, with mixture moments (m_p, v_p) and (m_q, v_q). Write z for the corresponding uncorrupted source activation under prior p. The ideal standardized activation is u_0=(z-m_s)/sqrt(v_s). Substitution into the unshrunk correction gives

    u_q - u_0 = [ (sqrt(v_q/v_p)-1)(z-m_p) + m_q-m_p ] / sqrt(v_s).

Since E[z-m_p]=0 and E[(z-m_p)^2]=v_p, the mean squared discrepancy is exactly

    E[(u_q-u_0)^2] = [ (m_q-m_p)^2 + (sqrt(v_q)-sqrt(v_p))^2 ] / v_s.

This uses only first and second moments; it does not assume Gaussian activations. The numerator has the same form as the squared Wasserstein distance between one-dimensional Gaussian moment summaries. Under these assumptions, the discrepancy depends on prior-induced moment error, and the actual affine shift cancels. Correct prior moments give zero discrepancy. A wrong prior can create substantial error, so the rule is not universally safe merely because it avoids gradients.

There is also a useful reduction: if the reference prior q produces m_q=m_s and v_q=v_s, the unshrunk correction equals ordinary test-batch normalization. Thus it retains the familiar estimator as a special case. In the actual implementation, calibration moments and running moments need not coincide, particularly because training used augmentation.

For shrinkage alpha, let M=(1-alpha)m_s+alpha*m_* and c=sqrt((1-alpha)+alpha*a^2*v_p/v_q). Then the more general discrepancy is

    E[(u_alpha-u_0)^2] = (a/c-1)^2 v_p/v_s
      + [ (a*m_p+b-M)/c - (m_p-m_s) ]^2 / v_s.

This expression exposes residual shift from shrinkage as well as prior error. The known true prior need not minimize every downstream accuracy metric after shrinkage, so the oracle diagnostic is not a universal upper bound.

`theory_checks.py` verifies these identities by exact weighted sums on a non-Gaussian, four-atom distribution, across 405 combinations of prior, scale, offset and shrinkage. The resulting figure is a population illustration, not a new classification experiment.

![Analytic prior-error sensitivity](figures/prior_error_sensitivity.png)

## Selected inference rule

1. Run one uniform-prior channel-selective Hybrid-TTN pass to obtain warm-up logits.
2. Estimate the current batch's prior with ten EM iterations, initialized uniformly. If s_ik is the warm-up softmax probability, responsibilities are proportional to s_ik p_k. Update p_k=(sum_i responsibilities_ik + 1/K)/(B+1). This adds one total symmetric pseudo-observation. The source class prior is uniform.
3. Run the model again, replacing BN statistics with CCN moments, using the estimated prior and alpha=0.5.
4. Re-estimate the prior from the corrected logits with the same EM rule, and add log(p_k) to each corresponding class logit. The uniform source-prior term is constant and does not affect softmax.

The output adjustment follows Bayes' rule under label shift. The method combines a proposed moment correction with established class-prior estimation and adjustment; those components are not individually claimed as new. The final configuration was selected using development data only. An ablation omits step 4, and controls adjust priors without CCN.

## Evaluation setting and boundaries

Each batch is adapted and classified transductively. A sample contributes to the statistics used to classify itself. There is no target-label access in deployable methods, gradient update, memory bank, or state carried from one batch to the next. Packing independent batches together on the GPU preserves each group's moments and priors separately.

The main study assumes a batch shares a corruption type and severity. Class-sorted streams are constructed using evaluation labels to create a controlled stress test; methods only receive the resulting images. Such streams make class-prior information valuable and are not a model of every deployment. Report shuffled and class-sorted results separately.

The concentration of a class-sorted batch also depends on the number of examples per class. Main evaluations have 900 held-out examples per CIFAR-10 class and 90 per CIFAR-100 class; the sensitivity subsets have 200 and 20 respectively. Thus the same batch size produces different numbers of class-boundary crossings across datasets. Cross-dataset differences should not be attributed solely to the number of classes, and the batch-size study changes both statistical sample size and local class composition.

An oracle-prior diagnostic receives the actual batch class frequencies. It is excluded from deployable rankings and is not a guaranteed upper bound on every metric. All experiment seeds concern batch ordering; independent backbone training seeds have not been evaluated.

## Relevant prior work

- [Hybrid-TTN, Vianna et al.](https://proceedings.mlr.press/v274/vianna25a.html) is the closest tested normalization baseline. It uses source class sensitivity, a depth rule, and pseudolabels to select channels. CCN instead estimates a quantitative affine correction from the class mixture moments.
- [TTN, Lim et al.](https://arxiv.org/abs/2302.05155) learns interpolation weights from source data. Fixed-mixing baselines in this study are not an implementation of learned TTN.
- [UnMix-TNS, Tomar et al.](https://proceedings.iclr.cc/paper_files/paper/2024/hash/de08b3ee7c0043a76ee4a44fe68e90bc-Abstract-Conference.html) uses online mixture components to address temporally correlated labels. It is included in the separate frozen follow-up below.
- [Test-Time Label-Shift Adaptation, Sun et al.](https://papers.neurips.cc/paper_files/paper/2023/hash/4b0c1645f3d6a1730931e65ecbf91ac3-Abstract-Conference.html) illustrates EM estimation and output-prior adjustment. Our output-only controls are simple direct implementations of those statistical ideas, not reproductions of that paper's full experimental system.
- [Saerens, Latinne and Decaestecker (2002)](https://dipot.ulb.ac.be/dspace/bitstream/2013/68391/1/Decaestecker_NeuralComp02.pdf) directly establishes iterative EM estimation of new class priors and posterior adjustment. Our EM and log-prior components are applications of this established principle, with a fixed ten iterations and symmetric smoothing.
- [Domain Adaptation under Target and Conditional Shift, Zhang et al. (2013)](https://proceedings.mlr.press/v28/zhang13d.html) treats joint prior and conditional distribution changes through source reweighting and transformation. Its location-scale framework is an important conceptual predecessor. Our narrower question is whether a per-channel, class-mixture-referenced moment rule improves frozen-network normalization; neither joint-shift modeling nor affine distribution correction is itself a new idea.
- [Class-Conditional Feature Alignment, Kojima et al. (2022)](https://www.ijcai.org/proceedings/2022/0141.pdf) uses source statistics and class-conditional feature alignment losses for test-time adaptation. CCN uses a direct BN moment estimator without gradient updates. This distinction does not establish priority for every use of class-conditional moments.
- [Universal Test-Time Adaptation, Marsden et al. (2024)](https://openaccess.thecvf.com/content/WACV2024/papers/Marsden_Universal_Test-Time_Adaptation_Through_Weight_Ensembling_Diversity_Weighting_and_Prior_WACV_2024_paper.pdf) includes final-prediction prior correction in temporally correlated, imbalanced streams. This reinforces the need for our output-only prior controls.
- [ADAPT, Zhang et al.](https://arxiv.org/abs/2508.15568) models class-conditional features with Gaussian inference, regularization and historical knowledge banks for vision-language adaptation. It establishes that class-conditional distribution modeling without backpropagation is already an active area. It does not provide a numerical baseline for our CIFAR BatchNorm study.

The additional references above were checked during the frozen evaluation without changing its method or comparison set. The relationship descriptions are our reading of these sources, not proof of novelty. A paper needs a broader novelty audit and additional comparisons before making state-of-the-art claims.

## Targeted exact-idea check, 2026-10-24

At the user's request, a further search compared the core estimator up to algebraic equivalence, ignoring its name and incidental hyperparameters. No exact match was located in the inspected methods. This is a bounded search result, not proof that the estimator has never been published. The evidence and access limitations are recorded in `novelty_check_2026-10-24.json`.

The closest additional normalization predecessor is [TRIBE / Balanced BatchNorm](https://arxiv.org/html/2309.14949v2), especially equations 1-4. It maintains and updates target class-specific moments, then combines them into balanced global moments. CCN instead retains source class moments and estimates a common affine transformation from the current batch and its estimated prior. [UniTTA](https://openreview.net/pdf?id=Qmi7gVQ0TE), section 3.2, extends balanced statistics to domains and classes. The inspected primary-paper section adopts Balanced BN's EMA updates; the full OpenReview fetch was access-limited. Neither was included in the original frozen study. Balanced BN and full TRIBE were subsequently added in separately frozen follow-ups; UniTTA remains untested.

[Label Shift Adapter](https://arxiv.org/html/2308.08810v1), section 3.2, already conditions feature and classifier transformations on estimated class proportions through a trained adapter. [Adaptive Quantile Recalibration](https://arxiv.org/html/2511.03148v1), sections 3.1-3.3, already performs gradient-free alignment to stored source activation summaries, using quantile maps. These reinforce that prior-conditioned adaptation and direct distribution correction are established ideas.

The unshrunk CCN rule has an equivalent feature-space form, ignoring epsilon:

    z_prime = m_p + sqrt(v_p/v_t) * (z_t-m_t).

Applying original source BN to z_prime equals applying CCN's corrected BN to z_t. Thus the core is moment alignment to a source mixture reweighted by the target prior. This is our algebraic interpretation and places CCN close to existing reweighting and location-scale alignment principles, especially Zhang et al. (2013). It is not a separate novelty claim. The selected alpha=0.5 implementation additionally shrinks corrected BN moments and does not equal this unshrunk map.

Any paper contribution should therefore be stated narrowly as the specific estimator and its empirical behavior. A broad claim to invent class-aware normalization, joint prior/feature-shift correction, or EM output adjustment would be inaccurate. Balanced BN and UnMix-TNS comparisons, along with a matched-prior normalization ablation, are important before claiming a substantive method advance. No frozen experiment was changed after this review.

## User-requested Balanced BatchNorm and UnMix-TNS follow-up

The original study remains frozen. A separate 1,368-condition main evaluation was frozen in `extra_baselines_config.json` after the user requested both additional baselines. It uses exactly the original checkpoints, held-out identities, batch size 64, corruption/severity combinations, orders and seeds. This is a follow-up comparison designed after observing the original results, not a retroactive change to the original comparison set.

Balanced BatchNorm uses the released TRIBE Python normalization module at commit `3fbd52242d870553966d13ddadeec7a8316661c8`. Its parameters follow the released configuration: eta 0.01 and gamma 0 for CIFAR-10, eta 0.05 and gamma 0.1 for CIFAR-100. The CIFAR-10 eta follows the code rather than the paper's shorthand 0.0005 times the number of classes. Class-specific moments start as copies of the checkpoint moments. The reference preserves the official implementation's sample variance over class means and observed-class averaging. This is a frozen-weight normalization-component baseline; it is not full TRIBE's tri-network gradient self-training.

The Balanced BN stream first predicts using its current global moments, obtains argmax pseudo-labels, then updates moments during a second unaugmented forward. We record the first output, matching TRIBE's prediction timing, and the second output as a separate current-batch readout. Reporting both avoids choosing the timing favorable to CCN.

UnMix-TNS uses the official Source + UnMix configuration at commit `8245340e711835c1d5738d36656ec003c9bd5d65`: 16 components, temperature 0.07, initialization coefficient 0.5, and original-BN-derived momentum 0.1 at batch size 64. Component initialization is seeded immediately before layer replacement with the same stream seed used for ordering. The implementation retains the released variance expression without the optional commented-out extra term. No gradients or parameter updates are performed.

Both baselines retain normalization state through each 9,000-image stream and reset only at the next corruption/severity/order/seed condition. The 40-image tail uses the configured momentum, as in the official implementation. These native online baselines have access to stream history; CCN instead uses source class calibration and current-batch transduction. Matching inputs and checkpoints does not equalize these information budgets.

Each of the three readouts also receives a separately reported EM output-control variant using the same ten iterations and one total pseudo-observation as CCN. EM-adjusted labels do not feed the baselines' state updates. These controls are our extensions, not claims about the published algorithms. The analysis reports CCN + EM versus all six outputs and CCN without output adjustment versus all three native outputs, separately for shuffled and class-sorted orders. Clean accuracy is reported separately from mean corruption accuracy.

Independent streams are packed together only for GPU efficiency, with separate state and priors. Pre-freeze checks compared the packed implementation against the pinned official serial modules across all three backbones, multiple batches, tail batches and resets. All checked predictions agreed; maximum observed logit differences were 1.48e-5, 4.77e-6 and 6.16e-5, respectively, within the declared 2e-4 absolute/relative numerical tolerance. The official Python scatter reductions themselves have small GPU rounding variation. Exact files and validation hashes are recorded in the follow-up configuration.

Follow-up uncertainty uses 10,000 paired bootstrap draws over the 15 corruption types, retaining the other experimental factors within each type. Intervals condition on the observed predictions; adaptation is not rerun inside bootstrap samples. All comparisons are shown without multiplicity adjustment. Batch-order and UnMix-initialization seeds are not independent backbone-training replicates. The results and audit are written to `results/extra_baseline_analysis/` after each complete model setting.

CCN was selected from the original development sweep; these added methods use released defaults without a matching development hyperparameter sweep. The comparison therefore evaluates documented default transfers to these checkpoints, not equally tuned optima for every algorithm. Clean accuracy and both stream orders are retained to expose failures of that transfer. Broader paper claims would require addressing this tuning-budget difference as well as the source-information difference.

## Matched-prior attribution and full adaptation baselines

`matched_prior_config.json` freezes a 2-by-2-by-3 factorial on all 1,368 original main streams. One shared uniform-prior Hybrid-TTN warm-up supplies either hard class frequencies or the existing ten-step EM estimate to both Hybrid-TTN and CCN. Each normalizer has three outputs: unchanged logits, adjustment by that same warm-up prior, and adjustment by a refined EM prior estimated from its own logits. The primary contrast is CCN versus Hybrid-TTN with identical EM internal priors and no output adjustment. The secondary fixed-prior contrast holds both actual priors fixed. The refined contrast holds the output estimation procedure fixed, but its resulting priors can differ. This design isolates the normalization rule more directly than the original baseline comparison. It is a declared follow-up after seeing the original results, with no CCN retuning.

`gradient_baselines_v2_config.json` supersedes the invalidated optimized v1 implementation and separately freezes [TENT](https://github.com/DequanWang/tent), [EATA](https://proceedings.mlr.press/v162/niu22a/niu22a.pdf), and [full TRIBE](https://github.com/Gorilla-Lab-SCUT/TRIBE) on the same streams. TENT uses both its released Adam learning rate .001 and the SGD .005/momentum .9 setting used in EATA's CIFAR comparison. EATA uses that paper's CIFAR settings: entropy threshold .4*ln(K), diversity threshold .4, and Fisher penalty weight 1. The ImageNet example defaults differ and are not used here. CIFAR-100 transfers the CIFAR-10 settings without tuning, scaling the entropy threshold by class count. Its regularizer uses the authors' mean squared minibatch pseudo-label gradients on 2,000 clean training images drawn from the CCN calibration pool; parameter values remain unchanged during calibration.

Full TRIBE retains the released teacher/student parameter sharing, independent balanced moments, strong tensor augmentation, entropy-filtered pseudo-label loss, and frozen source-anchor MSE. Adam uses learning rate .001. Dataset-specific eta/gamma/H0 follow the released configuration (.01/0/.05 for CIFAR-10 and .05/.1/.2 for CIFAR-100); the anchor weight is .5. Raw pixels are augmented before applying checkpoint-specific input normalization. Historical moments are detached each forward as in the official Python fallback, while current-step updates retain its gradients. An empty selected set retains the native empty-mean loss behavior, zero gradients and Adam step/momentum decay.

All adaptive parameters, optimizer state, moments, probability history and random augmentation state reset between streams and persist within them. Native predictions retain each method's released timing. EM controls are extra output readouts and never alter adaptation. Every stream executes its own unmodified pinned native adapter in a separate CUDA stream. Native CPU augmentation RNG draws are serialized while retaining independent seeded RNG histories. Deterministic PyTorch algorithms and CUBLAS_WORKSPACE_CONFIG=:4096:8 apply to both evaluation and serial replays. Each native adapter retains its own loss reduction and optimizer; no packed loss surrogate is used. Source-training checks compare native outputs, updates, moments, selections, tails and resets. Complete native replays of Gaussian noise severity 1, seed 101, in both orders for each checkpoint are required before final claims. Acceptance was fixed before replay at no more than 0.1% prediction disagreement and mean absolute confidence difference no greater than 1e-4 for every readout. Failures block final reporting for investigation rather than changing the tolerance to pass.

The original optimized gradient implementation passed short checks but failed the first complete native replay: EATA disagreed on 466/9,000 native predictions and TRIBE on 38/9,000, exceeding the predeclared acceptance criteria. Its nine saved conditions are excluded from comparison outcomes and retained with an invalidation record. Replacement settings and source calibration are unchanged; all four algorithm executions now use pinned native adapters. Before continuation beyond its first twelve conditions, v2 must pass both complete C10/R20 order replays. All six model/order replays remain mandatory before final conclusions.
