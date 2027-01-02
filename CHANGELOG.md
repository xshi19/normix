# Changelog

## [0.5.2](https://github.com/xshi19/normix/compare/v0.5.1...v0.5.2) (2027-01-02)


### Features

* **gig:** diagnose moment projections and differentiate stable boundary fits ([f04572d](https://github.com/xshi19/normix/commit/f04572daedd70d215d5279c0b42ba55c23eea5c3))
* **gig:** diagnose moment projections and differentiate stable boundary fits ([0642cbb](https://github.com/xshi19/normix/commit/0642cbb13303afc2fbec4b311b09d15719fa8090))


### Bug Fixes

* **distributions:** repair analytical family boundaries and inversion (PR 5) ([#212](https://github.com/xshi19/normix/issues/212)) ([accf695](https://github.com/xshi19/normix/commit/accf6957f24fb1b752f624dab90f5bd9c191f591))
* **gig:** preserve entropy derivatives at zero rates ([d86fbb0](https://github.com/xshi19/normix/commit/d86fbb0fef815c5f758447fe491daf32af2ba328))
* **gig:** preserve entropy derivatives at zero rates ([e5996d7](https://github.com/xshi19/normix/commit/e5996d7a1d27a5c19057a38d9406d31cb1b49a60))
* **gig:** preserve inward CDF and quantile derivatives at zero rates ([b24c50d](https://github.com/xshi19/normix/commit/b24c50d3c94c503b79713556992025fc74af563c))
* **gig:** preserve inward CDF and quantile derivatives at zero rates ([1c022fa](https://github.com/xshi19/normix/commit/1c022fa8b32c4612567d3a99b385acf25196c189))
* **gig:** scale the face solve tolerance by reciprocal moment sensitivity ([bdc9368](https://github.com/xshi19/normix/commit/bdc936819af53b9327b36419b83930f9142277ab))
* **gig:** separate boundary CDF and PPF values from their JVPs ([b8d654c](https://github.com/xshi19/normix/commit/b8d654cc68acf17935b3fcd5efdac7904b67fc19))
* **gig:** unify GIG mode, CDF/PPF, and sampling boundaries (PR 4) ([#211](https://github.com/xshi19/normix/issues/211)) ([8e04076](https://github.com/xshi19/normix/commit/8e040768188c9893b98ca6838188ac9e4078483e))
* **mixtures:** check the three-halves moment for mixed-drift covariances ([44223ff](https://github.com/xshi19/normix/commit/44223ffbeb63bd8bb301d878906bd9092e6cd3eb))
* **mixtures:** consistent moment existence (B1) and exact boundary conditional moments (B2) ([#204](https://github.com/xshi19/normix/issues/204)) ([888ef86](https://github.com/xshi19/normix/commit/888ef862581e04273f3b7c761bffca4c3509c0a8))
* **mixtures:** preserve exact GH faces under rescaling (B3) ([#210](https://github.com/xshi19/normix/issues/210)) ([93d881e](https://github.com/xshi19/normix/commit/93d881efe2943b7e3c2aa0fa5f87a432612c5727))
* **mixtures:** preserve posterior curvature at zero drift ([dcf7a9a](https://github.com/xshi19/normix/commit/dcf7a9ad39f44fa13f813ceb2c5aa0d38329aa29))
* **mixtures:** preserve posterior curvature at zero drift ([69e438c](https://github.com/xshi19/normix/commit/69e438c4dae12646fb9079a0f3e6fa3433ddd0f2))
* **mixtures:** require absolute moments for mixed-drift covariances ([87a43d0](https://github.com/xshi19/normix/commit/87a43d0e09a5eff5ff60ac2c9548abac20de59da))
* **solvers:** guarded CPU Newton polish and cancellation-scaled Armijo ([#209](https://github.com/xshi19/normix/issues/209)) ([233d74b](https://github.com/xshi19/normix/commit/233d74b0bea419eb77fecf77d2a95bf942e1c414))


### Performance

* **gig:** fuse eager validation and projection diagnostics with JAX ([b5f81a3](https://github.com/xshi19/normix/commit/b5f81a3f99745e9172d882887d084cdbfdfb074d))


### Documentation

* **design:** migrate decision rows to MADR records and sync shared skills ([#207](https://github.com/xshi19/normix/issues/207)) ([ef8e6fa](https://github.com/xshi19/normix/commit/ef8e6fa41616e434f258ffb0346ca4acd1c20771))
* **design:** symmetric fits and multivariate Student-t (two independent designs) ([#197](https://github.com/xshi19/normix/issues/197)) ([90885e1](https://github.com/xshi19/normix/commit/90885e1c854c514fa96b8f027dd7291f0899fbfa))
* fix broken links and the cross-link check ([#227](https://github.com/xshi19/normix/issues/227)) ([e23aaf9](https://github.com/xshi19/normix/commit/e23aaf9bde19b60dc34f112b4b042b180bb86639))
* **gig:** derive the error bound for face inversion ([22070a2](https://github.com/xshi19/normix/commit/22070a2a34350e36e1fa0affa79534d30dee72a1))
* **gig:** explain strict moment matching and record boundary derivatives in S14 ([e7d200a](https://github.com/xshi19/normix/commit/e7d200ae1f1b9863452e8b834ef7bac057234681))
* **plans:** add the diagnostic and JIT fitting roadmaps ([#216](https://github.com/xshi19/normix/issues/216)) ([1c7b124](https://github.com/xshi19/normix/commit/1c7b124e1434e8b42461728b2975baf83c5502d1))
* **review:** list unspecified choices in the pull request ([#215](https://github.com/xshi19/normix/issues/215)) ([38e4660](https://github.com/xshi19/normix/commit/38e4660308b7047736ffa1ae9fcbbef06180283f))
* **rules:** streamline Python coding and numerical testing guidance ([#224](https://github.com/xshi19/normix/issues/224)) ([cc3714f](https://github.com/xshi19/normix/commit/cc3714f0b9ff8d774c9f604e551480de48704928))
* **skills:** capture verified mistakes as candidate agent evaluations ([#225](https://github.com/xshi19/normix/issues/225)) ([b628645](https://github.com/xshi19/normix/commit/b628645fa5bed2c8812c3582b412051f168ae9bb))
* **skills:** check boundary derivatives per output ([02d2ba4](https://github.com/xshi19/normix/commit/02d2ba45a3b5207f890af5fb1dc11ea7cbb46b88))
* **skills:** separate shared workflows from Codex and Cursor instructions ([16f0058](https://github.com/xshi19/normix/commit/16f0058e4293a3f79c0244c50282af804f2ec9ef))
* **skills:** separate shared workflows from Codex and Cursor instructions ([7e547aa](https://github.com/xshi19/normix/commit/7e547aad837dfa48069940a003e7b1c5e6aece8b))
* **theory:** explain the three covariance moment thresholds ([2a77db1](https://github.com/xshi19/normix/commit/2a77db1b549da74e8627cc437935e6bc14f0ac9f))

## [0.5.1](https://github.com/xshi19/normix/compare/v0.5.0...v0.5.1) (2026-12-15)


### Features

* **student-t:** analytic CVaR, strict validation and overflow-safe density ([#203](https://github.com/xshi19/normix/issues/203)) ([b72bbea](https://github.com/xshi19/normix/commit/b72bbea8a49160b2c0426e50559fa0d6ce0dfa79))
* **student-t:** StudentT and JointStudentT core distributions (PR 1) ([#200](https://github.com/xshi19/normix/issues/200)) ([5155c67](https://github.com/xshi19/normix/commit/5155c678a1942f16787df8f6de4b30850883c53a))
* **student-t:** StudentT fitting and UnivariateStudentT (PR 2) ([#201](https://github.com/xshi19/normix/issues/201)) ([f39dc6c](https://github.com/xshi19/normix/commit/f39dc6ca3a1e5a5b9436f6d6ffac85bce29608db))


### Bug Fixes

* **em:** warn when a dense fit has n &lt;= d positive-weight observations ([#198](https://github.com/xshi19/normix/issues/198)) ([5454860](https://github.com/xshi19/normix/commit/545486024e13af8ee4ee1ad0fb75e6afa93a1107))
* **gh:** let warm GIG solves use the full budget; assert fit success in all doc examples ([#202](https://github.com/xshi19/normix/issues/202)) ([3bccf01](https://github.com/xshi19/normix/commit/3bccf012f351ce6016c9a0c1b21ae5c7a3c47f57))
* **rvs:** size the univariate PINV table from the tails (NB-03) ([#199](https://github.com/xshi19/normix/issues/199)) ([c490665](https://github.com/xshi19/normix/commit/c490665cf9992865ce1a0b816d0d7af174d6c420))


### Documentation

* add CITATION.cff, SciPy parameter conversion, and shorter page titles ([#193](https://github.com/xshi19/normix/issues/193)) ([0902e9d](https://github.com/xshi19/normix/commit/0902e9d41ce79123aaf82e8ae9bc5f8a729df740))
* add ghyp comparison page ([#196](https://github.com/xshi19/normix/issues/196)) ([53c180b](https://github.com/xshi19/normix/commit/53c180b5b3fe1bd2af124fc31a107b3da5079d6f))
* clarify SciPy normal_inverse_gamma and the GH boundary ([#195](https://github.com/xshi19/normix/issues/195)) ([ae08394](https://github.com/xshi19/normix/commit/ae0839458b2ffadcea12c945d6fdad3dd1d346a4))

## [0.5.0](https://github.com/xshi19/normix/compare/v0.4.5...v0.5.0) (2026-12-07)


### ⚠ BREAKING CHANGES

* **em:** A CPU GH or factor-GH GIG M-step that raises SolverDidNotConverge or ValueError no longer keeps the previous GIG and continues. Batch EM sets solver_failed=True, converged=False, and keeps the last finite model.
* **em:** EMResult.log_likelihoods is None unless track_ll=True. Batch EM history now records one change per attempted step (and one log-likelihood when track_ll=True), with NaN for a failed step.
* compute_eta_from_model() and the eta0_* builders return +inf in the divergent slot for VG and NInvG with alpha <= 1, and Gamma.raw_moment(s) return +inf where the moment does not exist. The normal M-step raises on materially infeasible statistics instead of silently flipping the sign of D.
* GIG.from_natural now raises on positive theta[1] or theta[2] instead of silently clamping to 0. Zero is still allowed.

### Features

* **em:** sample weights for batch EM ([#172](https://github.com/xshi19/normix/issues/172)) ([d2894a1](https://github.com/xshi19/normix/commit/d2894a132406f0dbac34c7824bc0b850224e3f59))
* **formal:** end-to-end pilot for EF-04-var (Gamma.var) ([#165](https://github.com/xshi19/normix/issues/165)) ([d29f2bf](https://github.com/xshi19/normix/commit/d29f2bf4dba99ae4cc399991d9bd52441448263f))


### Bug Fixes

* **bessel:** finite log_kv down to the float64 floor (NB-12) ([#192](https://github.com/xshi19/normix/issues/192)) ([9685c9f](https://github.com/xshi19/normix/commit/9685c9f780b25ddacdf8eef60c23da9f7e27a900))
* **density:** assemble GH-family log densities from one GIG partition (NB-01, NB-02, NB-11) ([#190](https://github.com/xshi19/normix/issues/190)) ([2df594b](https://github.com/xshi19/normix/commit/2df594b7a01acd23a1a8364c05f214791657b01e))
* **em:** report swallowed GIG M-step failures as solver_failed (NB-05) ([#191](https://github.com/xshi19/normix/issues/191)) ([5d5eb73](https://github.com/xshi19/normix/commit/5d5eb73443c786479e1913675c14284d5d87e3b4))
* exact public prior moments, feasible EM reference, M-step guard (E13) ([ebe0753](https://github.com/xshi19/normix/commit/ebe07530443c8196652161e1468e1106ed6dbc03))
* four audit issues (centering, GH except, posterior floor, solver retry) ([#173](https://github.com/xshi19/normix/issues/173)) ([7c5deac](https://github.com/xshi19/normix/commit/7c5deac890c9d63db7e85137c9cde7753fbcffa7))
* **gig:** jit Devroye sampling so eager draws hit the XLA cache ([#188](https://github.com/xshi19/normix/issues/188)) ([7f52e85](https://github.com/xshi19/normix/commit/7f52e85d946ab2cc8be4420979e2459e4b92e7b1))
* route mixing-statistic order through one helper; reject invalid GIG theta ([#162](https://github.com/xshi19/normix/issues/162)) ([d557399](https://github.com/xshi19/normix/commit/d557399905c533b3f15825941be6f04a6e897584))
* stable inverse Gaussian sampler root (NB-04) with math note ([#187](https://github.com/xshi19/normix/issues/187)) ([7c3f1cc](https://github.com/xshi19/normix/commit/7c3f1cce0a1f55650b5aff66f58ad50e66fdd469))


### Performance

* **bessel:** search only the two extreme-tilt window edges in one batched loop ([#156](https://github.com/xshi19/normix/issues/156)) ([05b0785](https://github.com/xshi19/normix/commit/05b07857da0b768d58f03c19abf147b9867e9c64))


### Refactoring

* **em:** extract the jittable batch EM core (B1) ([7e09e6a](https://github.com/xshi19/normix/commit/7e09e6af530f66f73a45dffabdb49aeb6b2b6b97))


### Documentation

* add repository review guidance ([#180](https://github.com/xshi19/normix/issues/180)) ([b4b1796](https://github.com/xshi19/normix/commit/b4b179631bbb1dd44221be502b9096ab0af48f36))
* add sitemap, robots, and page metadata ([#186](https://github.com/xshi19/normix/issues/186)) ([63fb89b](https://github.com/xshi19/normix/commit/63fb89bed1ef9f0f3da27d6cb61793a7f386dc06))
* **dev-notes:** archive finished plans and refresh stale notes ([#153](https://github.com/xshi19/normix/issues/153)) ([51e053c](https://github.com/xshi19/normix/commit/51e053c57237a29c71b56d3a2a86988277477bd9))
* **dev-notes:** formal verification research reports ([#155](https://github.com/xshi19/normix/issues/155)) ([aa58435](https://github.com/xshi19/normix/commit/aa58435eeafafa63a367e9ec5ee0af3bd4350622))
* **finance:** distinguish the exact-return curve from the efficient frontier ([#183](https://github.com/xshi19/normix/issues/183)) ([a991bfc](https://github.com/xshi19/normix/commit/a991bfc089d941db0003ad492a20f595c16e8153))
* flag test weakening in review guidance ([#181](https://github.com/xshi19/normix/issues/181)) ([c3b47c6](https://github.com/xshi19/normix/commit/c3b47c630077ed837a10ced50890645536003d37))
* GPU performance guide (XLA command buffers) and rejected window-search options ([#136](https://github.com/xshi19/normix/issues/136)) ([#157](https://github.com/xshi19/normix/issues/157)) ([91a642b](https://github.com/xshi19/normix/commit/91a642bbe5dc592087058ad97844bfd7321c0c86))
* rewrite README with badges, docs link, and a runnable quickstart ([#182](https://github.com/xshi19/normix/issues/182)) ([6e07110](https://github.com/xshi19/normix/commit/6e07110918f879095d8fbe8bb52ef7551133ecf9))
* **skills:** add the Lean formal-verification skill ([#166](https://github.com/xshi19/normix/issues/166)) ([2b9fab5](https://github.com/xshi19/normix/commit/2b9fab5b5b61eb4e156352e48f705f97429ad2aa))
* **skills:** pin shared skills from xshi-skills ([#168](https://github.com/xshi19/normix/issues/168)) ([3debcfd](https://github.com/xshi19/normix/commit/3debcfd9c10859a5b2df674346b33ffdb2ca0f44))
* **skills:** sync pstack and ub-mode updates ([#164](https://github.com/xshi19/normix/issues/164)) ([9396423](https://github.com/xshi19/normix/commit/93964233765dff7f0c39270acf948e36ad510dab))
* **theory:** state EM and online EM as library contracts ([#171](https://github.com/xshi19/normix/issues/171)) ([e51c1a7](https://github.com/xshi19/normix/commit/e51c1a746fe74ee2a5cc5a106372d39d842b79dc))
* **theory:** state GIG, GH, and varentropy as library contracts ([#170](https://github.com/xshi19/normix/issues/170)) ([666a303](https://github.com/xshi19/normix/commit/666a3037c4c5568492d08d482d9a884dac6bd7c4))
* update formal verification roadmap after Lean blog review ([#163](https://github.com/xshi19/normix/issues/163)) ([b58da79](https://github.com/xshi19/normix/commit/b58da798046313fd156a539eaacfa8e299062370))

## [0.4.5](https://github.com/xshi19/normix/compare/v0.4.4...v0.4.5) (2026-10-21)


### Documentation

* **bessel:** enable float64 in the log_kv symmetry example ([#151](https://github.com/xshi19/normix/issues/151)) ([8bfcaa1](https://github.com/xshi19/normix/commit/8bfcaa1fec620e424a3e50f2f4df6da0ee8cee6b))
* **design:** record rejected and superseded alternatives ([#148](https://github.com/xshi19/normix/issues/148)) ([5a08343](https://github.com/xshi19/normix/commit/5a08343055b93e523c9d5341e4abfe91a4a5ec84))

## [0.4.4](https://github.com/xshi19/normix/compare/v0.4.3...v0.4.4) (2026-10-20)


### Bug Fixes

* **solvers:** rounding-tolerant Armijo for GIG Newton ([#145](https://github.com/xshi19/normix/issues/145)) ([37914d0](https://github.com/xshi19/normix/commit/37914d0c8d69924396d76b25ef5199ee1d14b062))


### Documentation

* record backend contract and decision-consistency checks ([#144](https://github.com/xshi19/normix/issues/144)) ([fb49bdf](https://github.com/xshi19/normix/commit/fb49bdffe48845716400c1bd2c28c2e4ef02df74))

## [0.4.3](https://github.com/xshi19/normix/compare/v0.4.2...v0.4.3) (2026-10-20)


### Documentation

* refresh backend and Bessel design notes ([#142](https://github.com/xshi19/normix/issues/142)) ([55dd185](https://github.com/xshi19/normix/commit/55dd185b4a0cf4e202cfe2eb000ca0bc8f93b227))

## [0.4.2](https://github.com/xshi19/normix/compare/v0.4.1...v0.4.2) (2026-10-19)


### Documentation

* fix broken external links ([#138](https://github.com/xshi19/normix/issues/138)) ([866ec9e](https://github.com/xshi19/normix/commit/866ec9e6876ee52529c16278d8a0f0d4c088b016))

## [0.4.1](https://github.com/xshi19/normix/compare/v0.4.0...v0.4.1) (2026-10-18)


### Bug Fixes

* review 2026-09-05 follow-ups (validation, diagnostics, docs) ([#135](https://github.com/xshi19/normix/issues/135)) ([0bc11fc](https://github.com/xshi19/normix/commit/0bc11fcff4ee0d64a15d895b31a5a82d457c542b))
* review 2026-09-05 numerics (Renyi domains, AD through from_expectation) ([#134](https://github.com/xshi19/normix/issues/134)) ([bc8b24e](https://github.com/xshi19/normix/commit/bc8b24e50ec8e6ba3c6736ba8e8f00e1a24282b3))

## [0.4.0](https://github.com/xshi19/normix/compare/v0.3.0...v0.4.0) (2026-10-17)


### Features

* **bench:** ASV Phase 1 scaffold (Bessel + GIG) ([#108](https://github.com/xshi19/normix/issues/108)) ([60af93d](https://github.com/xshi19/normix/commit/60af93d46054373d11329818b1652a9b31e7d795))
* **bench:** ASV Phase 2 cpu/cuda device matrix ([#109](https://github.com/xshi19/normix/issues/109)) ([088cb09](https://github.com/xshi19/normix/commit/088cb090222e31c893d54d84cb893e3b16d95f0e))
* **bench:** ASV Phase 3 suite build-out and tag backfill ([#110](https://github.com/xshi19/normix/issues/110)) ([7b6c4df](https://github.com/xshi19/normix/commit/7b6c4dfc784567c9f5f6b67a152a49eca6ed8488))
* **bench:** ASV Phase 4 publish dashboard to /benchmarks/ ([#111](https://github.com/xshi19/normix/issues/111)) ([05dc069](https://github.com/xshi19/normix/commit/05dc069859a3c6140e4028e657eae6b28a450a1f))
* **bench:** ASV Phase 5 CI tripwire and Phase 6 consolidation ([#114](https://github.com/xshi19/normix/issues/114)) ([d17fd3c](https://github.com/xshi19/normix/commit/d17fd3c4d133d34cb2d783e4c6f3a546d2eddc10))
* **bessel:** replace FD order derivatives with a frozen quadrature moment kernel ([#113](https://github.com/xshi19/normix/issues/113)) ([acdad61](https://github.com/xshi19/normix/commit/acdad613ca73e39bc2d88f9e13692e328cd6a881))
* **em:** Aitken remaining-gap stop from E-step conjugacy ([#117](https://github.com/xshi19/normix/issues/117)) ([2ab5c85](https://github.com/xshi19/normix/commit/2ab5c85b8d1f99b8a9f1ed566c58c906701908d9))
* **finance:** Phase F diversification analytics (variance and CVaR ENB) ([#95](https://github.com/xshi19/normix/issues/95)) ([814b8f3](https://github.com/xshi19/normix/commit/814b8f3465080ab4708965d064213d8292268a07))
* **finance:** quadrature scenarios for CVaR ([#131](https://github.com/xshi19/normix/issues/131)) ([06abc51](https://github.com/xshi19/normix/commit/06abc51062456f7add6ac98c4225f21683d6b6c2))
* **mixtures:** Phase 8 skewness/kurtosis; archive 2026-07-12 review roadmap ([#93](https://github.com/xshi19/normix/issues/93)) ([#94](https://github.com/xshi19/normix/issues/94)) ([d77b1ec](https://github.com/xshi19/normix/commit/d77b1ec6c4373d5ee53039576043df1abe73dd30))


### Bug Fixes

* **bessel:** centered Gram covariance and damp H_θ in Newton ([#115](https://github.com/xshi19/normix/issues/115)) ([763bb36](https://github.com/xshi19/normix/commit/763bb3608920661a012cf089888d349fbf680aad))
* **em:** translation-robust fits, support masks, and fit_mle errors ([#121](https://github.com/xshi19/normix/issues/121)) ([be6ef67](https://github.com/xshi19/normix/commit/be6ef67c3aa0b5ad4e2b28e7d7c9e0710b600698))
* **finance:** component-quantile bracket for CVaR.value_reduced ([#125](https://github.com/xshi19/normix/issues/125)) ([78f395a](https://github.com/xshi19/normix/commit/78f395a396b24ae8734a8f14d699868abc74917c))
* **finance:** component-quantile bracket for quantile_cmc ([#126](https://github.com/xshi19/normix/issues/126)) ([7695c16](https://github.com/xshi19/normix/commit/7695c1623d7dd45041dc4ee0f48b5d3b6eb7c67d))
* **finance:** reachable set for degenerate mean-risk targets ([#123](https://github.com/xshi19/normix/issues/123)) ([f337a70](https://github.com/xshi19/normix/commit/f337a70061916a994b2a4f6269732ae9155d7733))
* **finance:** rename min_variance_point to min_dispersion_point ([#124](https://github.com/xshi19/normix/issues/124)) ([08ccf40](https://github.com/xshi19/normix/commit/08ccf40fc4854ef261c8f8f9b6d04ab65d120a5d))
* **gig:** small-z log-partition predicate and Devroye TDR envelope ([#116](https://github.com/xshi19/normix/issues/116)) ([8ad9296](https://github.com/xshi19/normix/commit/8ad92965a8a9438985337b509654c854f94ba2af))
* **invgamma:** return +∞ outside moment and Rényi domains ([#118](https://github.com/xshi19/normix/issues/118)) ([33ec37e](https://github.com/xshi19/normix/commit/33ec37eb4742004d7810ed73968be4266f91062f))
* **joint:** return ambient moments for VG, NInvG, and NIG ([#120](https://github.com/xshi19/normix/issues/120)) ([85f835e](https://github.com/xshi19/normix/commit/85f835ec634a2c1cdf6f6b59cb3060e8c247c7d2))
* **solver:** Gauss–Newton Bregman step and natural-residual stop ([#119](https://github.com/xshi19/normix/issues/119)) ([0292784](https://github.com/xshi19/normix/commit/0292784fb02b055aa66f4fe253b8842576d8c33c))


### Documentation

* add academic citations and external package links ([#98](https://github.com/xshi19/normix/issues/98)) ([cbf4cb9](https://github.com/xshi19/normix/commit/cbf4cb9a57f428244da08aff4d6deeed8100e422))
* complete subordinator-tracking empirical study (Phases 1–3) ([#101](https://github.com/xshi19/normix/issues/101)) ([5f644c8](https://github.com/xshi19/normix/commit/5f644c859da10beb2099e5e23ef131f8bf0d3b01))
* **dev-notes:** S&P 500 subordinator-tracking plan + Phase 0 ([#99](https://github.com/xshi19/normix/issues/99)) ([2a8d5a1](https://github.com/xshi19/normix/commit/2a8d5a1c683b1ded82051c08756f296e0022b704))
* **finance:** expand ENB tutorial with Shi2016 Fig. 12–14 spirit demos ([#96](https://github.com/xshi19/normix/issues/96)) ([a27613c](https://github.com/xshi19/normix/commit/a27613c1cb06fa391fd0b87ad2d332f9dcc297d2))
* fix sphinx strict warnings ([#132](https://github.com/xshi19/normix/issues/132)) ([4fbbea6](https://github.com/xshi19/normix/commit/4fbbea639d460e4d959d0f38d2679a3f1cc2f5c0))
* Phase 7 website fixes (W1–W7) from 2026-07-12 review ([#91](https://github.com/xshi19/normix/issues/91)) ([2e175bb](https://github.com/xshi19/normix/commit/2e175bba46a747d5de2ff2e75f6cc361d63ff201))
* **plans:** add ASV benchmarking plan and pin JAX 0.9.1 ([#107](https://github.com/xshi19/normix/issues/107)) ([4de76be](https://github.com/xshi19/normix/commit/4de76be59bff190aa4306c58be5d0dda2132d72e))
* **references:** add GPJax review with lessons for normix ([#105](https://github.com/xshi19/normix/issues/105)) ([48cc052](https://github.com/xshi19/normix/commit/48cc0527fa205397e7750c0a6f155013d1addf83))
* **research:** publish subordinator-tracking note as MyST ([#103](https://github.com/xshi19/normix/issues/103)) ([73098dd](https://github.com/xshi19/normix/commit/73098dd409e40c8be6005eb49127e0c1ecfeb247))
* **research:** subordinator-tracking S&P 500 study (Phases 0–3) ([#102](https://github.com/xshi19/normix/issues/102)) ([ef77f13](https://github.com/xshi19/normix/commit/ef77f1391cd58869e810ff699aaa4346e7c6f6cb))
* **research:** VG κ diagnosis + gauge invariance study plan ([#104](https://github.com/xshi19/normix/issues/104)) ([282fa15](https://github.com/xshi19/normix/commit/282fa15d3221699994964633b1b7561be8131cc9))
* **skills:** add show-me skill and harvest humanlayer loop mechanics ([#100](https://github.com/xshi19/normix/issues/100)) ([ab5d992](https://github.com/xshi19/normix/commit/ab5d992039419b1a6d896d17b8b5714bc0ec0395))
* **skills:** require external synthesis for multi-model reviews ([#127](https://github.com/xshi19/normix/issues/127)) ([b9fd4f1](https://github.com/xshi19/normix/commit/b9fd4f1ede56920faa6ffa5f05b824e55f1f5051))
* **tech:** add gradient-fitting vs EM/MLE comparison study ([#106](https://github.com/xshi19/normix/issues/106)) ([2f57444](https://github.com/xshi19/normix/commit/2f574449d51627cefe8b466601378068f3fb5841))


### Chores

* release 0.4.0 ([#133](https://github.com/xshi19/normix/issues/133)) ([011b6f3](https://github.com/xshi19/normix/commit/011b6f3b77e34e276deabc3b4c67818f18cd9d75))

## [0.3.0](https://github.com/xshi19/normix/compare/v0.2.7...v0.3.0) (2026-08-06)


### ⚠ BREAKING CHANGES

* Phase 6 API consistency (D1–D4) ([#89](https://github.com/xshi19/normix/issues/89))

### Features

* add entropy, varentropy, and Renyi entropy to exponential families ([#63](https://github.com/xshi19/normix/issues/63)) ([559feae](https://github.com/xshi19/normix/commit/559feaeac179dfdacab230341860faab43701cd0))
* **finance:** local-quadratic transaction-cost QP ([#78](https://github.com/xshi19/normix/issues/78)) ([986a7aa](https://github.com/xshi19/normix/commit/986a7aa32d985e90cfa7afafe580be612b63fe23))
* **finance:** mean-risk optimization — efficient surface & frontier (Phase E) ([#61](https://github.com/xshi19/normix/issues/61)) ([63e0a9b](https://github.com/xshi19/normix/commit/63e0a9bd9d6915ce28e601d8f0c4724cebe5bf71))


### Bug Fixes

* **divergences:** lift operands into gauge before H²/KL (B1, DEC-1) ([#84](https://github.com/xshi19/normix/issues/84)) ([6b2cf16](https://github.com/xshi19/normix/commit/6b2cf16695f1c7a3c2ebc50c0bbb0602962e0f4e))
* **docs:** bust myst-nb cache on normix source changes ([#68](https://github.com/xshi19/normix/issues/68)) ([e03e9f4](https://github.com/xshi19/normix/commit/e03e9f444d9e91a0295fab64cb4fa295619b8655))
* **docs:** remove nested double-border on inline code chips ([#64](https://github.com/xshi19/normix/issues/64)) ([74187aa](https://github.com/xshi19/normix/commit/74187aa95351a8c713f2d251a6f05620ced3308d))
* **docs:** stop painting sphinx-design cards black ([#74](https://github.com/xshi19/normix/issues/74)) ([4a51f41](https://github.com/xshi19/normix/commit/4a51f41f76fa4afab9129692121db1603dd37a8c))
* **em:** hybrid-scale EM convergence for near-zero μ ([#75](https://github.com/xshi19/normix/issues/75)) ([9ba2cb0](https://github.com/xshi19/normix/commit/9ba2cb071837c9fed757bfdf5781c05aae357bc8))
* **ninvg:** floor GIG params consistently before log_kv in marginal pdf ([#67](https://github.com/xshi19/normix/issues/67)) ([9fea176](https://github.com/xshi19/normix/commit/9fea176f7589271eb9028bd00af1090eb5a35c19))
* Phase 3 correctness (B2–B8) from 2026-07-12 review ([#86](https://github.com/xshi19/normix/issues/86)) ([f159b32](https://github.com/xshi19/normix/commit/f159b324199a1bae4048433a80c854723b50a9d7))
* review roadmap Phase 3 correctness (B2–B8) ([#85](https://github.com/xshi19/normix/issues/85)) ([5b7237e](https://github.com/xshi19/normix/commit/5b7237e6712fcf6eee33316b4bf0f48b27aa9fb2))


### Performance

* Phase 5 efficiency (E1–E7) from 2026-07-12 review ([#88](https://github.com/xshi19/normix/issues/88)) ([a8f9a8c](https://github.com/xshi19/normix/commit/a8f9a8ca61580f93a0c23dea859fec02249a1d7e))


### Refactoring

* Phase 6 API consistency (D1–D4) ([#89](https://github.com/xshi19/normix/issues/89)) ([716214f](https://github.com/xshi19/normix/commit/716214f4d44c78d4cc638277d103c62ab77b6199))


### Documentation

* complete docs refactor Phases 4–5 (notebooks, API, changelog) ([#66](https://github.com/xshi19/normix/issues/66)) ([e368e37](https://github.com/xshi19/normix/commit/e368e3705818e562c7b7ae2d5e39db284073e9b9))
* **design:** review-roadmap Phase 0 — record DEC-1…DEC-5 ([#81](https://github.com/xshi19/normix/issues/81)) ([7b65966](https://github.com/xshi19/normix/commit/7b6596677f55f5beec0ea3f5c5254062cce6aeff))
* **distributions:** add Phase 6 per-distribution gallery ([#69](https://github.com/xshi19/normix/issues/69)) ([fc770ac](https://github.com/xshi19/normix/commit/fc770acdbdbf5c724b3529fd0099a9b341cc9f30))
* **distributions:** compare gauge-invariant EM outputs in gallery ([#77](https://github.com/xshi19/normix/issues/77)) ([4d0c046](https://github.com/xshi19/normix/commit/4d0c046048b6bc4460e7ff298e014066b9be349a))
* land Phase 8a + linkcheck fix on master ([#73](https://github.com/xshi19/normix/issues/73)) ([f68985f](https://github.com/xshi19/normix/commit/f68985f55423179b7445a6e70f97a07f931d2cf2))
* **plans:** add roadmap for the 2026-07-12 package review ([#80](https://github.com/xshi19/normix/issues/80)) ([e275b59](https://github.com/xshi19/normix/commit/e275b5925b6e4679012ae25eb5dcb8d81e9bbd24))
* **plans:** archive completed plans and refresh active-plan status ([#59](https://github.com/xshi19/normix/issues/59)) ([fe6703a](https://github.com/xshi19/normix/commit/fe6703a81a00fcf3ba2364150d20648e10d55617))
* review roadmap Phase 2 agent docs & rules sync (DOC1–DOC7) ([#83](https://github.com/xshi19/normix/issues/83)) ([1f47fe3](https://github.com/xshi19/normix/commit/1f47fe3b14a6eb4d86008fd7ee635dde638a2a6e))
* **reviews:** add 2026-07-12 full package review ([#79](https://github.com/xshi19/normix/issues/79)) ([4c13a63](https://github.com/xshi19/normix/commit/4c13a63c67cd6f8c9d13d4e481d41711e9c04cfc))
* **rules:** adopt pstack workflow skills and archive the survey ([#76](https://github.com/xshi19/normix/issues/76)) ([6c5f0d2](https://github.com/xshi19/normix/commit/6c5f0d2aa129523463ed14fdd79d7159a054d597))
* **tutorials:** add entropy-varentropy frontier figures for GIG and GH ([#65](https://github.com/xshi19/normix/issues/65)) ([9a1fc69](https://github.com/xshi19/normix/commit/9a1fc69d7351b47c22c33957593ac522234ab6b7))

## [0.2.7](https://github.com/xshi19/normix/compare/v0.2.6...v0.2.7) (2026-06-25)


### Features

* **em:** EM fitter hardening + VG alpha_min bound (Phases 4–5) ([#58](https://github.com/xshi19/normix/issues/58)) ([8e98499](https://github.com/xshi19/normix/commit/8e9849983ace636768e7b8212121395ecc3f59c2))
* **em:** Phase 4 fitter hardening — diverged guard, track_ll, stateless det target ([#57](https://github.com/xshi19/normix/issues/57)) ([dd32481](https://github.com/xshi19/normix/commit/dd32481bb74dfe977bc480fe9a3063722930dc41))


### Bug Fixes

* **em:** distribution-specific floor for VG/NInvG prior moments (B2) ([#51](https://github.com/xshi19/normix/issues/51)) ([5fa19f7](https://github.com/xshi19/normix/commit/5fa19f7739e90e9a075446f4ab2019ed8aa25487))
* **em:** floor posterior b_post to prevent VG EM overflow ([#45](https://github.com/xshi19/normix/issues/45)) ([5a0ecfb](https://github.com/xshi19/normix/commit/5a0ecfb54e9927d12db654084af218ebc8df1d32))
* **em:** floor posterior b_post to prevent VG EM overflow ([#47](https://github.com/xshi19/normix/issues/47)) ([b9b2167](https://github.com/xshi19/normix/commit/b9b2167da85089336090fb86ef58765c17843fb3))
* **em:** preserve sign of M-step denominator near Gaussian limit ([#50](https://github.com/xshi19/normix/issues/50)) ([0d5ea29](https://github.com/xshi19/normix/commit/0d5ea29a0a11f9911d87ba223559ba3250fb2279))


### Refactoring

* **em:** complete Phase 3 — posterior-GIG consolidation + hardening tests (R1-R3, T1/T1b/T3) ([#56](https://github.com/xshi19/normix/issues/56)) ([ff1f462](https://github.com/xshi19/normix/commit/ff1f46232ffad22bd14cfe99693b7855a94ca389))
* **em:** consolidate posterior GIG map and b_post floor (R1, R2) ([#55](https://github.com/xshi19/normix/issues/55)) ([e014151](https://github.com/xshi19/normix/commit/e0141514e71e38b6b48aa16bcae7c9fbd66545f9))


### Documentation

* **em:** complete D2 cross-link fix and mark M1/M2/B1/B2/D1 done ([#52](https://github.com/xshi19/normix/issues/52)) ([ef2e2a8](https://github.com/xshi19/normix/commit/ef2e2a861724d5b965eaf29518d463d603752473))
* **plans:** add EM robustness follow-ups plan from b_post-floor review ([#48](https://github.com/xshi19/normix/issues/48)) ([fbb0ad0](https://github.com/xshi19/normix/commit/fbb0ad0ecfab6ddd75475243c3097806ad62f924))
* **tech:** correct b_post floor asymptotics in VG EM tech note ([#49](https://github.com/xshi19/normix/issues/49)) ([fab19be](https://github.com/xshi19/normix/commit/fab19be10a16213d5a97d9301e63b636bad65ea4))

## [0.2.6](https://github.com/xshi19/normix/compare/v0.2.5...v0.2.6) (2026-06-05)


### Bug Fixes

* **docs:** flatten myst-nb cell_input inner highlight box ([#43](https://github.com/xshi19/normix/issues/43)) ([8f522f1](https://github.com/xshi19/normix/commit/8f522f1613328c275bd1a6b16f20c3139d6ca501))

## [0.2.5](https://github.com/xshi19/normix/compare/v0.2.4...v0.2.5) (2026-06-03)


### Bug Fixes

* **docs:** remove nested box around code cells ([#42](https://github.com/xshi19/normix/issues/42)) ([6426e30](https://github.com/xshi19/normix/commit/6426e301c2125b6894c69125ef7de1e13c179a04))


### Documentation

* address Phase 3 review (DJ30, VG NaN repro, cross-family divergences) ([#41](https://github.com/xshi19/normix/issues/41)) ([a1c3779](https://github.com/xshi19/normix/commit/a1c37799f967312ebb6260ac68ed4e4055cc860d))
* author Phase 3 tutorial tree and site navigation ([#39](https://github.com/xshi19/normix/issues/39)) ([d637e7a](https://github.com/xshi19/normix/commit/d637e7a3f31a1f37f2fae79ecef74cd5d245535a))

## [0.2.4](https://github.com/xshi19/normix/compare/v0.2.3...v0.2.4) (2026-05-28)


### Documentation

* split internal knowledge into dev-notes/ (Phase 2) ([#36](https://github.com/xshi19/normix/issues/36)) ([7cbacbb](https://github.com/xshi19/normix/commit/7cbacbbf7624b9ab7eabfa2ddcf4a3cb46d0bf26))

## [0.2.3](https://github.com/xshi19/normix/compare/v0.2.2...v0.2.3) (2026-05-27)


### Features

* **finance:** Phase D CVaR layer with Univariate* projection ([#33](https://github.com/xshi19/normix/issues/33)) ([c1ed422](https://github.com/xshi19/normix/commit/c1ed42247a82791c7bbf81eea697c5ba05d7aa59))


### Documentation

* bootstrap MyST-nb infrastructure and Kami theme (Phase 1) ([#35](https://github.com/xshi19/normix/issues/35)) ([1c3563d](https://github.com/xshi19/normix/commit/1c3563d08b39ab426ac742b10a4f1a2a1e791f17))

## [0.2.2](https://github.com/xshi19/normix/compare/v0.2.1...v0.2.2) (2026-05-24)


### Features

* **distributions:** add cdf/ppf with pure-JAX PINV ([#31](https://github.com/xshi19/normix/issues/31)) ([d73c5fc](https://github.com/xshi19/normix/commit/d73c5fcfa7cdbd319e1d1119b8798606f6a163a2))

## [0.2.1](https://github.com/xshi19/normix/releases/tag/v0.2.1) (2026-05-17)


### Features

* add data for testing ([5e2a0a8](https://github.com/xshi19/normix/commit/5e2a0a8b06597810474c8f69e40517790ca41409))
* add SP500 return sample for testing ([9a44bcb](https://github.com/xshi19/normix/commit/9a44bcbd705b81cf61c97facf68667e851cced7c))
* **base:** add NormalMixture and JointNormalMixture base classes ([68b35be](https://github.com/xshi19/normix/commit/68b35be5489f6914fe9607fbd94a2e8cb366c68b))
* **bench:** add GH EM path comparison for Phase 6 ([796880c](https://github.com/xshi19/normix/commit/796880c937ede27fef5295fdfd6a98438e69bad7))
* **benchmarks:** add EM/Bessel/GIG suite with JSON results and compare ([f51f06a](https://github.com/xshi19/normix/commit/f51f06a7b0179d35e607a3d38ab22f2b31509e78))
* **bessel:** Phase 1 — Hankel large-z asymptotic in pure JAX ([ca70328](https://github.com/xshi19/normix/commit/ca70328b9e9fce51ceba7e2a9c1ce253602f765e))
* **bessel:** Phase 2 — numerical quadrature replaces scipy callback ([5fc7a27](https://github.com/xshi19/normix/commit/5fc7a27a5a6d8762112594950a0807f37ca49b93))
* **bessel:** Phase 3 — Olver uniform expansion, zero scipy callbacks ([3fd1385](https://github.com/xshi19/normix/commit/3fd13856a4d948b0e64a69ce08ab72ca48fd42a7))
* CPU Bessel backend for EM hot path (cpu_bessel_design.md) ([#16](https://github.com/xshi19/normix/issues/16)) ([d620007](https://github.com/xshi19/normix/commit/d620007350e1dbe45ed2101a7b7e4117f8cc5a87))
* **dependencies:** add development dependencies and update package configurations ([e5c26b9](https://github.com/xshi19/normix/commit/e5c26b9eb15c3756c072f8c41cabbfd7aab837a6))
* **dependencies:** add yfinance and new packages to project ([f8459c5](https://github.com/xshi19/normix/commit/f8459c5a3fe724f9f1af64a205d07d73a2fe5236))
* **distributions:** add Generalized Hyperbolic distribution ([9afb121](https://github.com/xshi19/normix/commit/9afb12149fa37ba32f7a95715f6f6a3dbe0c72af))
* **distributions:** add KL projections and embeddings for GIG and GH families ([34635da](https://github.com/xshi19/normix/commit/34635daf43ccc41463b6123f969d99a8259e4fa3))
* **distributions:** add Normal-Inverse Gamma and Normal-Inverse Gaussian distributions ([6dd5c07](https://github.com/xshi19/normix/commit/6dd5c07dab27504cb5df98ba241fe5e80870aba7))
* **distributions:** add pdf, cdf, mean, var, std, rvs to all distributions ([89f3481](https://github.com/xshi19/normix/commit/89f34812e9bf776b87893d4a39a04e20811d503d))
* **divergences:** add Hellinger and KL for exponential families ([e870441](https://github.com/xshi19/normix/commit/e8704418e0b33bf6873b84b5bee0422b46b232e7))
* **download:** add script to download S&P 500 stock data ([02382af](https://github.com/xshi19/normix/commit/02382af160179bb5003806f37a9f5645fa7ee820))
* **em:** add comprehensive mixture model EM benchmark script ([fc59cc8](https://github.com/xshi19/normix/commit/fc59cc8a5e2341349d5b462275bdfc0d809eea5c))
* **em:** add MCECM and split M-step via _m_step_subordinator ([d9b09b8](https://github.com/xshi19/normix/commit/d9b09b85265afa58efd5b2cf98ad72595ba47fd1))
* **em:** add NormalMixtureEta and refactor E/M-step API ([764a8c4](https://github.com/xshi19/normix/commit/764a8c4519f0de3f03415c2ee0a4eb58ce0c062d))
* **em:** add Shrinkage combinator and shrinkage target builders ([321a983](https://github.com/xshi19/normix/commit/321a983edb8e591d1b3bd8a25e6d4ce1c9792559))
* **em:** EMResult, verbose dual-loop fitter, default_init API ([2119acb](https://github.com/xshi19/normix/commit/2119acbc29faa9883e522777863878b187fdea4e))
* **em:** factor analysis mixtures, orbit regularizations, SP500 study ([257bd3f](https://github.com/xshi19/normix/commit/257bd3f2049f827409aec348da38e654fc558b06))
* **em:** incremental EM, eta rules, and compute_eta_from_model ([5b6e21a](https://github.com/xshi19/normix/commit/5b6e21a14c129b040c467e0dd7a2f816b907a5ac))
* **em:** NormalMixtureEta from_expectation and marginal replace facade ([c79e24b](https://github.com/xshi19/normix/commit/c79e24bc59c926e7756e750100280ca821e9b93c))
* **em:** Phase 1 EM API generalisation (eta order, AffineRule, MarginalMixture) ([128229b](https://github.com/xshi19/normix/commit/128229bfe29ef3066e769656f53d4006b0b164b0))
* **expectation-to-natural:** enhance expectation-to-natural conversion across distributions ([4ff70f7](https://github.com/xshi19/normix/commit/4ff70f7dc4d300dd33a3fc9df57ad61a21fae9db))
* **gamma,inverse_gamma,inverse_gaussian:** convert rvs methods from scipy/numpy to JAX ([b0e9c27](https://github.com/xshi19/normix/commit/b0e9c2716d19a7d50aa7578b53604dc109433673))
* **gh:** add warm-start, pure-JAX Newton for GIG; profiling scripts and tech notes ([1f951bd](https://github.com/xshi19/normix/commit/1f951bd06cb969523e54c58a3964ac7961d432ac))
* **gig:** add cpu_legacy solver — normix_numpy scipy.kve on CPU, warm-start ([cd32363](https://github.com/xshi19/normix/commit/cd32363a69532252ff3017a94b6e0ff8f45aa3c7))
* **gig:** add JAX-based GIG sampling — Devroye TDR and PINV ([d12a083](https://github.com/xshi19/normix/commit/d12a08350221016571c8c3e920066d9afc3b9097))
* **gig:** add projection to special-case distributions via expectation parameters ([c54043f](https://github.com/xshi19/normix/commit/c54043f781dd970e710bfea940957f9a82675f0a))
* **gig:** analytical Hessian Newton + JAXopt LBFGS solver variants ([706c681](https://github.com/xshi19/normix/commit/706c6817bf775dc449aca3fb49944ad402b0d239))
* **gig:** enhance initialization and conversion methods for special cases ([b8a3a6b](https://github.com/xshi19/normix/commit/b8a3a6bc2aa2aa85d471bfca5e827807e78cc8ac))
* **migration:** implement JAX-based normix package (Phases 0-5) ([fe78846](https://github.com/xshi19/normix/commit/fe788467b45f0080ea413d6e24aa4b3fe865f0af))
* **mixture:** enhance JointNormalMixture with parameter extraction methods ([11c5753](https://github.com/xshi19/normix/commit/11c575323054e3aa6fb20ddadb51ced2fa834f50))
* **mixtures:** implement caching for Cholesky factor of Sigma in JointNormalMixture ([1375fa6](https://github.com/xshi19/normix/commit/1375fa67bed60faa7e02631fc4fee3a01efda5e1))
* **mixtures:** joint from_natural, incremental EM converged, optional x64 ([06fe127](https://github.com/xshi19/normix/commit/06fe1272113680236c3e3548cc43dd9fc1b7dd08))
* **normal:** Phase 7 — MultivariateNormal as ExponentialFamily, jaxopt plan ([34b0921](https://github.com/xshi19/normix/commit/34b0921fce6659a8a1ecc7c870f1784fe1827e8d))
* **notebook:** replicate thesis tables on Hellinger vs parameter error ([018a0f6](https://github.com/xshi19/normix/commit/018a0f68462a3b1d2678d405d65abc08fa866a95))
* **notebooks:** add Bessel function comparison notebook ([b391543](https://github.com/xshi19/normix/commit/b39154314c5a873e07def487e35098c5587e6f1b))
* **notebooks:** add TFP/logbesselk overflow comparison to Bessel notebook ([99c0f5d](https://github.com/xshi19/normix/commit/99c0f5d0aa8b3bbe096c9fce37c554db0fe344af))
* **notebooks:** migrate and standardise 9 distribution notebooks ([00e853e](https://github.com/xshi19/normix/commit/00e853eb84a6fe7b6d69bde18086daf4c9c199ed))
* **notebooks:** revise mixture distribution notebooks with unified visualization ([d6a15f1](https://github.com/xshi19/normix/commit/d6a15f18e4809a0fd6bcd0fd7237f129eb7cb46a))
* **params:** add frozen dataclass parameter containers ([62b4a48](https://github.com/xshi19/normix/commit/62b4a48fc5625968a623f46f2a321acd1e32f820))
* **scripts:** add EM convergence comparison script ([d203f38](https://github.com/xshi19/normix/commit/d203f3809c7e3e255a4c1d6100fe77b1e9cec03c))
* **scripts:** support jax input in GH profiler ([88d1f86](https://github.com/xshi19/normix/commit/88d1f8659114ffcfabf0dc0f6879e5b9d897a447))
* **solvers:** introduce solve_bregman and solve_bregman_multistart for Bregman divergence minimization ([4504249](https://github.com/xshi19/normix/commit/450424900db7fa56a3c2ead44ca6fb51d026e8ae))
* **utils:** lazy-load plotting helpers so matplotlib is optional ([776bc70](https://github.com/xshi19/normix/commit/776bc7089bb8b0772b0dfa0ef9cc76cfc9083659))


### Bug Fixes

* **em:** default m_step_backend to cpu, set cpu e_step for GH fit ([6e1429d](https://github.com/xshi19/normix/commit/6e1429d0dd66bb1e5406a4b7def9215918fcc2b9))
* **gh:** stabilize EM and warm-start; perf(em) CPU E-step for VG/NInvG ([77d9841](https://github.com/xshi19/normix/commit/77d984198dd787a190432f324c2422642fa820b8))
* **gig:** analytical grad for log-partition to avoid jax.where NaN at a→0 ([ee8cf8b](https://github.com/xshi19/normix/commit/ee8cf8b7219d1a32f2800983c40b26fea48cd53b))
* handle scalar observations correctly in JointNormalMixture ([ec72c0a](https://github.com/xshi19/normix/commit/ec72c0acc6ef1c211ce6dec705f8d1ad16cd33bf))
* **ig,em:** rewrite IG CDF in log-space and fix scan iteration count ([02d2a8e](https://github.com/xshi19/normix/commit/02d2a8e307bbf6667ef1a8824706e5d2e6fb53b5))
* **joint:** align GIG natural parameters for JGH and JNIG ([a5b1550](https://github.com/xshi19/normix/commit/a5b1550f84f3e5b2233165b5343088eed74e7a3d))
* resolve docstring formatting issues ([68b35be](https://github.com/xshi19/normix/commit/68b35be5489f6914fe9607fbd94a2e8cb366c68b))
* **scripts:** add repo root to profiling harness path ([56281c8](https://github.com/xshi19/normix/commit/56281c87661e6d2209a95fa0b090002c61b70bfa))
* **variance_gamma:** handle PDF at x=μ (q=0) correctly ([0712d00](https://github.com/xshi19/normix/commit/0712d00f83faeb356dfef7c8fc494a68e505db04))


### Performance

* **em:** CPU digamma Newton for Gamma/InvGamma from_expectation ([56f079a](https://github.com/xshi19/normix/commit/56f079a2b24bd516f08e3508208f5265f62f39b5))
* **em:** scan-based IncrementalEMFitter and Phase 5 benchmarks ([a9bf108](https://github.com/xshi19/normix/commit/a9bf108b850a6f59611e179646c895a7df79a586))
* **solver:** stable jitted Newton for GIG warm-start and Gamma digamma ([1a9c5d5](https://github.com/xshi19/normix/commit/1a9c5d5ea5ef6571bd553ea25fc1fb90a503a2ee))


### Refactoring

* add theta0/maxiter/tol to fit_mle; remove long inline derivation comments ([db780ac](https://github.com/xshi19/normix/commit/db780acc980c3a6be840a46a43f298c66c766229))
* **AGENTS.md:** streamline content and enhance design philosophy section; remove ROADMAP.md and project-overview.mdc ([cd16009](https://github.com/xshi19/normix/commit/cd16009b6b61204ecb16569f51eb44815dad1c54))
* **base:** add cache infrastructure to Distribution ([4251900](https://github.com/xshi19/normix/commit/4251900a1120bcb35f429cf1115104415e6f8fb8))
* **base:** ExponentialFamily with cached_property and backward compat ([de31437](https://github.com/xshi19/normix/commit/de314374d17504c53559d69bce61e0b93c8add6e))
* **bessel:** clean up code formatting and fix test ([3cd737b](https://github.com/xshi19/normix/commit/3cd737bfb55fa9e113ca67fd33cad383c9f6bf90))
* **bessel:** lax.cond for single-branch dispatch; JIT-wrap GIG gradient ([9346ad6](https://github.com/xshi19/normix/commit/9346ad64f40b75e29e9b162a7c84a36187feaf3b))
* centralize _EPS constant, rename L→L_Sigma and _conditional_expectations_impl ([f54b93d](https://github.com/xshi19/normix/commit/f54b93dc188751759e363b5fd326d7b18c1d34a7))
* **constants:** add GIG_THETA_PERTURB, GIG_CLAMP_*, GIG_P_MAX ([d9d53e5](https://github.com/xshi19/normix/commit/d9d53e5b7af5b6d6772378556850b646a9f90298))
* delete legacy doc files before migration ([099a743](https://github.com/xshi19/normix/commit/099a74333a85de29c4827cdc3df27baa39bddd68))
* **distributions:** colocate factor mixtures and inline GIG RVS ([a3e6022](https://github.com/xshi19/normix/commit/a3e6022afb7e6749e6b34724764e0d05dc2aee1b))
* **distributions:** remove legacy CPU solver and update documentation ([6e650ae](https://github.com/xshi19/normix/commit/6e650ae3673f36f47810b4f959a4c2b8fc6f03ff))
* **distributions:** rename GIG→GeneralizedInverseGaussian, centralize constants, add Bregman solvers ([2745651](https://github.com/xshi19/normix/commit/274565176f64510ff48e48380afc1972f03f6d3e))
* **em_shrinkage_demo:** simplify slice controls and enhance documentation ([f56efe7](https://github.com/xshi19/normix/commit/f56efe788e0b37feb5fcd7cef62c36710c53df9e))
* **em:** m_step_subordinator naming; JIT-safe GH on jax backend ([6a4af9f](https://github.com/xshi19/normix/commit/6a4af9f4d039ff6e1c05c2034f86ad31f0a2dd98))
* **em:** use parameter change for convergence, NIG warm start for GH ([e516372](https://github.com/xshi19/normix/commit/e516372ff1a342e1d569cbf0a8ab2aebe7bc9fcd))
* **exponential_family:** implement log-partition triad architecture ([4052d4b](https://github.com/xshi19/normix/commit/4052d4bb4c97471479ce5264410d7be682848f60))
* foundational cleanups across codebase ([f5e1245](https://github.com/xshi19/normix/commit/f5e1245d7f466344fb642b7f2ad8e2e2d5fd5870))
* **gamma,inverse_gamma,inverse_gaussian:** add analytical triad methods ([4052d4b](https://github.com/xshi19/normix/commit/4052d4bb4c97471479ce5264410d7be682848f60))
* **gh:** JAX-native default_init for GeneralizedHyperbolic ([#26](https://github.com/xshi19/normix/issues/26)) ([ac45107](https://github.com/xshi19/normix/commit/ac4510720ba152a05eea61d3225dc6c25b4b431a))
* **gig:** migrate to triad architecture, clean up module-level functions ([4052d4b](https://github.com/xshi19/normix/commit/4052d4bb4c97471479ce5264410d7be682848f60))
* **gig:** use from_expectation_params in special-case projections ([f1b345e](https://github.com/xshi19/normix/commit/f1b345ec98075fb5d1e4d825d4179fa87fb91b87))
* **hygiene:** Phase 5 — centralize x64 config, add return types, GIG tests, log_kv examples ([992d063](https://github.com/xshi19/normix/commit/992d063e1e3b4004f775eb9dee54b637a7ab032f))
* **joint-mixtures:** migrate Joint{VG,NInvG,NIG,GH} to internal attrs ([f90aab1](https://github.com/xshi19/normix/commit/f90aab192a7c15f18207558e77249a1de00e1f23))
* **joint:** lift shared natural_params and theta-parsing into JointNormalMixture ([9ef80b1](https://github.com/xshi19/normix/commit/9ef80b131115857854e9fcae88397637558ae2cb))
* **joint:** Phase 4 — remove dead code, add joint EF tests, update docs ([12c2270](https://github.com/xshi19/normix/commit/12c2270668561cb71b9cbbd4f78bc2dee6029ca9))
* **marginal-mixtures:** migrate VG, NInvG, NIG, GH to direct attr access ([80b7eba](https://github.com/xshi19/normix/commit/80b7eba4b621a9d57a4680c911b9794d2fe2367c))
* **marginal:** lift fit, _initialize, m_step, regularize into NormalMixture ([e3ea5a9](https://github.com/xshi19/normix/commit/e3ea5a9d46245c0cd5570c71dd94dcd796975dd1))
* **mixture-base:** JointNormalMixture with cached Cholesky properties ([f11bc28](https://github.com/xshi19/normix/commit/f11bc2849f2458b7efae897e1767aaed45934c44))
* **mixture-base:** NormalMixture using cached_property from Distribution ([c2f34b8](https://github.com/xshi19/normix/commit/c2f34b8f69941ebfd377857fbaee2b16e1ad253f))
* **mixtures:** clean up JointGH expectation-to-natural to clearly use GIG method ([eb3e6a5](https://github.com/xshi19/normix/commit/eb3e6a50a6c61dcf45ead8008ab882ce2875b2a2))
* **mixtures:** joint natural params via from_natural ([1ccbecf](https://github.com/xshi19/normix/commit/1ccbecf08917d7151a6cd1491ff4ab9c5390768b))
* **mixture:** update Cholesky factor handling in JointNormalMixture and related distributions ([6a18ba2](https://github.com/xshi19/normix/commit/6a18ba2cd5b6751e8764723bf4f3553bd2ddf9dd))
* move _bessel.py → utils/bessel.py, rename gig.py → generalized_inverse_gaussian.py ([85af01e](https://github.com/xshi19/normix/commit/85af01e9c012ecf8cf20f364ef0f1d40cb7ff655))
* **mvn:** Cholesky-first storage, eliminate np.linalg.inv from logpdf ([2e5f4aa](https://github.com/xshi19/normix/commit/2e5f4aa0e0abc3e77f2685f0d3c569bfc23f7193))
* **params:** enhance parameter access with _ParamsBase mixin ([748c16f](https://github.com/xshi19/normix/commit/748c16fe0f1606fbd6cf2c455e27637e2dedb046))
* redesign parameter storage architecture ([9103e66](https://github.com/xshi19/normix/commit/9103e667259123b2e020a2b23c2b6a0732685b2e))
* remove _natural_params tuple from univariate distributions and fix docstrings ([8583446](https://github.com/xshi19/normix/commit/8583446032246a44f11611626737df49e1c65071))
* remove deprecated wrappers, dummy instances, and simplify internal structure ([170d43b](https://github.com/xshi19/normix/commit/170d43b0474757aba72c6c6a50fa54af1a72f9cc))
* remove normix_numpy and clean up numpy-version references ([b2b8f59](https://github.com/xshi19/normix/commit/b2b8f595277c16be76461ac83965a9b738ef4eee))
* rename package from pygh to normix ([1f251e7](https://github.com/xshi19/normix/commit/1f251e7e12adbc6a595f3c9e344d0db3848dc445))
* replace 'mixing distribution' terminology with 'subordinator distribution' ([c28612e](https://github.com/xshi19/normix/commit/c28612e5e7e2dac06295c059fe1153d1c3e3d2e9))
* replace numerical derivatives with log_kv_derivative_v in mixture distributions ([5af6a9e](https://github.com/xshi19/normix/commit/5af6a9e4ebc90788c86a70d97dc93fc0c56422c3))
* **rules:** update best practices and coding style for JAX-based development ([162a1ba](https://github.com/xshi19/normix/commit/162a1bafa682f10cc9d3b50ddd78e011af7d0c71))
* **solver:** JAX (lower, upper) bounds and vectorized _setup_reparam ([a240c3f](https://github.com/xshi19/normix/commit/a240c3f1ee1763c43c91714429159fad8fdf84b2))
* **solvers,exponential_family:** remove deprecated wrappers, dummy instances, and simplify _cpu_solve ([28f56bb](https://github.com/xshi19/normix/commit/28f56bb3a6f2a215a4f974fcc1e5beb7511a7044))
* **solvers:** replace grad_hess_fn with separate grad_fn + hess_fn ([4052d4b](https://github.com/xshi19/normix/commit/4052d4bb4c97471479ce5264410d7be682848f60))
* streamline initialization in mixture distributions ([0e7f7d8](https://github.com/xshi19/normix/commit/0e7f7d80d0de21a28c3d13baf91c2f4554c579d3))
* unify Greek-letter naming, add Cholesky logpdf, optimize expectation params ([8b9bb5b](https://github.com/xshi19/normix/commit/8b9bb5b95b3929f9088ea1f492dffd4b1151d131))
* **univariate:** migrate to internal attributes + dataclass params ([1e245b0](https://github.com/xshi19/normix/commit/1e245b076e14712d0b07738c2a74c20e7d8e8948))
* update EM M-steps to use _set_internal fast path ([670ee9f](https://github.com/xshi19/normix/commit/670ee9fe9c5d344fc5754f85ee209957d6732a06))
* update GIG and BatchEMFitter to use backend and method parameters ([9ebb09e](https://github.com/xshi19/normix/commit/9ebb09e3f83f35dd7e34355421cb81f7719996da))
* update InverseGaussian and related distributions to use delta and eta parameters ([e3e8a31](https://github.com/xshi19/normix/commit/e3e8a31320dcfbe8b9fd5783cf2460841574e281))
* **utils:** split into plotting.py and validation.py ([c20543d](https://github.com/xshi19/normix/commit/c20543d9fc51af38a4acc66f52b8875ad9f0bcfc))
* **vg,nig,ninvg:** replace GH delegation with analytical formulas ([836a214](https://github.com/xshi19/normix/commit/836a214c58890f685732f7687c4191892f88258d))


### Documentation

* add AGENTS.md and update project documentation ([448a311](https://github.com/xshi19/normix/commit/448a311c4266ea316fb345590d6dbce1c0f853a3))
* add Appendix D — porting bessel.py to JAX without logbesselk ([2938d31](https://github.com/xshi19/normix/commit/2938d3185880cd9408e1ac0296358fd2356c4fa4))
* add architecture reference page and clean up leftover _natural_params ([3f4b5ed](https://github.com/xshi19/normix/commit/3f4b5edaa2eff732629b3ab44a39bd1760d854e3))
* add comprehensive efax architecture analysis ([0e680f1](https://github.com/xshi19/normix/commit/0e680f16c51e814d49f06d69779f27cebe408d6e))
* add comprehensive JAX distribution ecosystem survey ([0eeaefb](https://github.com/xshi19/normix/commit/0eeaefb7456bee769d54fcc33e940f091245966c))
* add JAX design exploration (Equinox, FlowJAX analysis) ([d16d7c7](https://github.com/xshi19/normix/commit/d16d7c7b4f77d8dd284ce7f6cb072729b7fcc38f))
* add JAX ecosystem research for EM algorithm design ([1c04370](https://github.com/xshi19/normix/commit/1c04370ec229dac7a09b5e3407fc28f6d3157b97))
* add JAX EM algorithm design research ([2f51777](https://github.com/xshi19/normix/commit/2f517773fff20b63bac7be52242ae56abbe9ba6d))
* add new sections for CVaR derivatives, effective number of bets, factor analysis, generalized ENB, mean-risk optimization, online EM, shrinkage, and transaction costs ([6ff608d](https://github.com/xshi19/normix/commit/6ff608d4c40d78ddef4af6f065e32f309c7708af))
* add parameter storage redesign plan ([17ac358](https://github.com/xshi19/normix/commit/17ac3584ddeb291d8e47c62b2dfaef645e5e75c2))
* add tech note on TFP log_bessel_kve crash investigation ([9ebfe3b](https://github.com/xshi19/normix/commit/9ebfe3b534848795cd97dad3fb06765200a5d44b))
* **agent:** add docs publish skill ([2eb9ac9](https://github.com/xshi19/normix/commit/2eb9ac9868432632630671e921bf8d6b55ffc326))
* **agents:** mention bench_gh_paths in benchmarks context map ([e4422d2](https://github.com/xshi19/normix/commit/e4422d28904268d2c4ace514235bfa0b438d8925))
* **api:** format exponential-family docstrings for Sphinx math ([726dc01](https://github.com/xshi19/normix/commit/726dc018aa937e59657a354c005f9e8a4a5d3201))
* **arch:** add shrinkage_targets to fitting module tree ([5be0005](https://github.com/xshi19/normix/commit/5be0005f7f070e7ce5f67c36e8f111620ce88572))
* **arch:** document divergences module and three-tier design ([b4623e4](https://github.com/xshi19/normix/commit/b4623e4c7b89e0faa98768c56af5e1befffd9098))
* **architecture:** clarify terminology for MultivariateNormal and JointGeneralizedHyperbolic ([5bda42d](https://github.com/xshi19/normix/commit/5bda42d8bafa12c48258aa0fe536e59f9cc34665))
* **arch:** link distribution conversions tech note from navigation ([a82b2e1](https://github.com/xshi19/normix/commit/a82b2e18e9a6d1c6e88093a08643aadca61a29d5))
* **arch:** Phase 4 JIT Newton cache and investigation status ([cf48b7d](https://github.com/xshi19/normix/commit/cf48b7d7152044574c651ac6facbf62a0a14a514))
* **bessel:** add comparison script and accuracy figures ([12a3294](https://github.com/xshi19/normix/commit/12a3294ad2e9131fbce84f03695d381d48eb366c))
* create Sphinx documentation for JAX version ([d74a15f](https://github.com/xshi19/normix/commit/d74a15f99454db18e1cb02b3484b301dc677fe81))
* **design:** add CPU-based Bessel design report for EM hot path ([638554a](https://github.com/xshi19/normix/commit/638554aeb5f751859011725c3913f3283df88aeb))
* **design:** add fitters redesign document and update EM fitter descriptions ([94df008](https://github.com/xshi19/normix/commit/94df0085cfd7b1ae761b5c9efd774ce3e0e760d0))
* **design:** add log-partition triad redesign proposal ([6fc96f5](https://github.com/xshi19/normix/commit/6fc96f58ec21be49e99ff5ee17f518cd5802c0e4))
* **design:** clarify simplicity criterion for special-case distributions ([cf06239](https://github.com/xshi19/normix/commit/cf062396ca4c80eacd11acff0f4acaee177bd4cd))
* **design:** expand fitters_redesign for E/M decomposition and efax ([ae11c6e](https://github.com/xshi19/normix/commit/ae11c6efe5a1dd22851c5270928ee4d90a56fdac))
* **design:** layer EtaUpdateRule predictor over AffineRule ([a52ce60](https://github.com/xshi19/normix/commit/a52ce6032cfe1b576a04b4fadd521ee87757cc11))
* **design:** mark EM covariance Phases 1-2.5 complete ([5be1d12](https://github.com/xshi19/normix/commit/5be1d12970e81438d6dbf9b9fd62e8929a386f75))
* **design:** refine Design Philosophy with four prioritised principles ([f89ef5f](https://github.com/xshi19/normix/commit/f89ef5f81520585b8a571d6d1ef5b45fd08a5167))
* **design:** reorganise docs/design into topical files; archive implemented proposals ([ed69b35](https://github.com/xshi19/normix/commit/ed69b3513cfed46bdc540d5c9181c42b5fc8a0d3))
* **design:** revise CPU Bessel design — backend parameter, class methods only ([13167ee](https://github.com/xshi19/normix/commit/13167ee5bbea8f8d12f3727ff1181a74ad87f107))
* **design:** split EM covariance and finance architecture docs ([70bca87](https://github.com/xshi19/normix/commit/70bca874813f5202ae9eba07e96749edd61d95d5))
* detailed design — Equinox, FlowJAX, GMMX EM, and batch/online fitting ([14e92ba](https://github.com/xshi19/normix/commit/14e92ba5a76e77b5d08e579df81d5dd6f9c48dc4))
* **em:** sync ARCHITECTURE and design docs with fitter/solver API ([0ea57b4](https://github.com/xshi19/normix/commit/0ea57b414b38da8b20f6c420c51616cb820d9bdc))
* **em:** update all references to new e_step/m_step/fitter API ([06bd40b](https://github.com/xshi19/normix/commit/06bd40bc23410197d0361ca7fb1e5228c90016f2))
* **em:** η→model API, penalised EM, shrinkage demo ([e1f582d](https://github.com/xshi19/normix/commit/e1f582db82ebd9a82d8ac7c79928d5a987b0e30e))
* fix README examples and __init__ docstring ([e8db92a](https://github.com/xshi19/normix/commit/e8db92a429dc7222311ee37b82813d8c612dcaad))
* improve Sphinx documentation ([68b35be](https://github.com/xshi19/normix/commit/68b35be5489f6914fe9607fbd94a2e8cb366c68b))
* **investigations:** add test suite performance investigation ([15d8f94](https://github.com/xshi19/normix/commit/15d8f944fe1019ef40e99b762c42c9c03ade96e6))
* **investigations:** close Phase 6 benchmark policy with GH path results ([36889b7](https://github.com/xshi19/normix/commit/36889b73441460b199ebc7797d8ac6ac070c3eca))
* **investigations:** record Phase 3 EM consolidation status ([8cf4c58](https://github.com/xshi19/normix/commit/8cf4c58d296bc5bd731cf6630563d86990ee9832))
* **investigation:** summarize GH GPU slowdown analysis ([69815e0](https://github.com/xshi19/normix/commit/69815e0a5b01b779aaf65fff3c38b2331801a883))
* JAX Bessel function & optimization ecosystem research ([bdbde2e](https://github.com/xshi19/normix/commit/bdbde2e2c9d57a5a6129d9a026c50cc91bf1b914))
* JAX distribution packages survey and design recommendation ([9e7e6e3](https://github.com/xshi19/normix/commit/9e7e6e3fc5a5a883a85d868d1fe8e1fa89b3acd1))
* JAX migration feasibility report ([07b577b](https://github.com/xshi19/normix/commit/07b577b5f08ed354a1d091b174a9990a5e51c128))
* joint from_natural, EMResult fields, review follow-up ([425c826](https://github.com/xshi19/normix/commit/425c82634742613d56e159967d2f89ca7a040173))
* merge design docs → design.md; update ARCHITECTURE.md and README ([ff38f01](https://github.com/xshi19/normix/commit/ff38f01798e057406db6f3642a8b0dbb4cb07ac7))
* **notebook:** add distribution_conversions demo ([7545af9](https://github.com/xshi19/normix/commit/7545af9441bfa97ec39bed8b893987943df2bdb2))
* **notebook:** add S&P 500 index empirical study ([9c4b352](https://github.com/xshi19/normix/commit/9c4b3525552b6154ec519c9955f40054fb5ed888))
* **notebook:** re-execute all 9 notebooks with refactored codebase ([da42453](https://github.com/xshi19/normix/commit/da424530e3bcfc36898c25bca937bc25b0468cbf))
* **notebook:** refresh GH and GIG distribution notebooks ([d009cb1](https://github.com/xshi19/normix/commit/d009cb1ca83e05279622a3ea7183623370a54b20))
* **notebook:** refresh GIG, NInvGam, and SP500 study notebooks ([6134ef8](https://github.com/xshi19/normix/commit/6134ef8b6f200c4e325ebbf583b62fac3ba9ac4c))
* **notebook:** use default_init for EM examples ([386546d](https://github.com/xshi19/normix/commit/386546d1616d917402892ea4cabbad9c06e2990b))
* **plans:** add package improvement roadmap from review analysis ([c3c1c74](https://github.com/xshi19/normix/commit/c3c1c748bee5db962e7c4c09ebc983757262ed9b))
* **plans:** mark Phase 2 fitter repair as done in roadmap ([95872d5](https://github.com/xshi19/normix/commit/95872d5867c10638bb6ab3aae4b135618e3602e6))
* **plans:** mark Phase 3 complete in package improvement roadmap ([dfeaa54](https://github.com/xshi19/normix/commit/dfeaa54be1aab3df1cadbb51821566e6e1c1ad16))
* **readme:** document PyPI install and plotting extra ([ae18f84](https://github.com/xshi19/normix/commit/ae18f843750a29d8646f39e81bda69e7ffa49223))
* **readme:** enable JAX float64 support and update code examples ([74caee3](https://github.com/xshi19/normix/commit/74caee3b7ca5f899fdd302af7367b5dd5316878c))
* **review:** add comprehensive package review for normix ([5dfc2a6](https://github.com/xshi19/normix/commit/5dfc2a6f530e8503c47c611f0e07ef5e3c701cec))
* **rules:** split maintain-* rules, add agent design doc and skills ([f373195](https://github.com/xshi19/normix/commit/f373195cc7df4f98b556d8bd0a362be85f1f58eb))
* **rules:** update coding conventions, ARCHITECTURE, design.md, benchmark script ([543b86e](https://github.com/xshi19/normix/commit/543b86eb796cae8503f2ce063b8d84cb8cc83d5b))
* **tech_notes:** diagnose JAX vs NumPy overhead for GIG solver ([e7a88c1](https://github.com/xshi19/normix/commit/e7a88c1b6f451ae1c7a00d3142aac70f320ba1c3))
* **tech_notes:** rerun EM profiling with pure-JAX Bessel architecture ([627a483](https://github.com/xshi19/normix/commit/627a483a4fa0f828ec00219881f603adaf3cab9c))
* **tech,arch:** add GIG RVS tech note, update architecture ([01c6b12](https://github.com/xshi19/normix/commit/01c6b124f3209d2797ea7bf06f0a7b77a22e2044))
* **tech:** add distribution conversions note (KL projection and bridges) ([c558e32](https://github.com/xshi19/normix/commit/c558e322a908c59fdf3f5b19567349e312774127))
* **theory:** add GIG random variate generation algorithm review ([3d9008f](https://github.com/xshi19/normix/commit/3d9008f905daa4133f3d4a59abf9413448b02ed5))
* **theory:** add R GeneralizedHyperbolic package analysis and PINV m… ([75d0f83](https://github.com/xshi19/normix/commit/75d0f83cfffd4c9c2ef47d11553c8e3a3a4fc0e4))
* **theory:** add R GeneralizedHyperbolic package analysis and PINV method review ([1eb103c](https://github.com/xshi19/normix/commit/1eb103ceb8e51945ad020c746f5935ac290d3692))
* update architecture docs, add tech_notes, tighten coding rules ([6059f92](https://github.com/xshi19/normix/commit/6059f9292750d35a2e74db1b4fd73a407df140ef))
* update ARCHITECTURE, design, AGENTS, rules, migration plan for triad architecture ([728c0cd](https://github.com/xshi19/normix/commit/728c0cd1418975ddddf8e0cbf7843971dca6a01b))
* update ARCHITECTURE.md to reflect new solver API names ([935d3e5](https://github.com/xshi19/normix/commit/935d3e55a38dd377b7077e662f6a75ef5c8ef807))
* update docstrings with proper LaTeX formatting ([49c31e3](https://github.com/xshi19/normix/commit/49c31e347ad51d53cf90e8ac074a7d2f5c7a06e4))
* update em_gpu_profiling.md for CPU backend; minor notebook update ([781a4ae](https://github.com/xshi19/normix/commit/781a4aeb7a25fab8553dec3b36abd9a538716fe4))
* update ROADMAP.md and project-overview.mdc for parameter storage redesign ([848b056](https://github.com/xshi19/normix/commit/848b0568e201f0d42a7e997a7daac12457f9074e))
