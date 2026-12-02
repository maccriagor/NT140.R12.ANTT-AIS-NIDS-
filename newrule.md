## Week 4 ablation: 6-of-30 window collection vs run-of-4

**Status:** the window rule fixes collection starvation on all three real classes but does not improve held-out routing, and the Hulk and slowloris results are limited by payload overlap with known DoS classes, not by collection. Real classes: seed 42 only, independent episodes, a second look at the real unknowns (informed by Week 3). k=6, W=30, cap=320 were fixed in advance and not changed.

**Setup:** detector, calibration (coverage 0.95), update hyperparameters and gate thresholds unchanged. Window rule collects only flagged packets, deduplicated, truncated to the first 320 in stream order. Closed-set accuracy 0.989 to 0.995 on all checkpoints. The run4 baseline reproduces the Week 3 yields.

**Pseudo-unknown sweep (5 classes x 3 seeds, raw attack share):** window never worse than run4. Better in 14/15 (softmax), 10/15 (kNN), 9/15 (hybrid); mean gain +0.26, +0.19, +0.13. Hybrid purity falls by 0.056 on average (up to 0.22 on PortScan); 875 spurious windows over the sweep. XSS seed 7 (hybrid): window collects 12 packets, all BENIGN; run4 collects none.

**Real classes, seed 42 (raw attack share run4 -> window; hybrid unless noted):**
| Class | Collected | Gate (run4 / window) | New-class val acc | Held-out routed |
|---|---|---|---|---|
| Bot | 0.224 -> 0.556 | accept / accept | 0.933 -> 1.000 | 0.506 -> 0.506 |
| Hulk (softmax) | 0.001 -> 0.059 | none / REJECT (drop 0.070) | n/a -> 0.219 | 0 -> 0 |
| slowloris (softmax) | 0.009 -> 0.201 | accept / accept (drop 0.035) | 0.741 -> 0.594 | 0.158 -> 0.160 |
Purity 1.0 (Bot softmax 0.994), 0 spurious windows, max forgetting 0.000 everywhere, old-only drop about 0.

**Reading:**
1. Collection is fixed (Bot 22% -> 56%, slowloris 0.9% -> 20%, Hulk 0.07% -> 5.9%) but routing is unchanged for Bot and slowloris, and Hulk is still not learned. Ten times more training data (27 -> 288 packets) changes nothing for slowloris.
2. Hulk and slowloris are not unfamiliar to the detector. Before any update, the model routes 95% of distinct Hulk rows and 98% of distinct slowloris rows to DoS Slowhttptest (the rest to GoldenEye); all Hulk rows and 9,996 of 10,000 slowloris rows share a C1 template with a known row. Flag rates (0.11, 0.21) are close to the known false-unknown rate (0.047), so little signal exists for any collection rule to select. This confirms the Week 3 data-quality finding.
3. Hulk is rejected because its new-class validation accuracy is 7/32; with old classes unchanged the gate effectively requires at least 14/32 (about 0.435). slowloris passed with 19/32. No old class shows forgetting, but the old-class validation data does not contain the contested Hulk templates, so this does not exclude overlap damage.
4. Bot is detector-limited, not template-limited: its rows are classified as BENIGN (95.5%). Routing (0.506) is about the pre-update flag rate (0.541), so the update appears to learn the packets the detector already flags (hypothesis, three points, one seed).

**Limitations:** one seed on the real classes; gate validation sets are 32 rows (window arm, confirmed; run4 sizes of 30 for Bot and 27 for slowloris inferred), so gate accuracies carry a standard error of about 0.09; gate validation rows are flagged packets only, so gate accuracy overstates routing (Bot 1.000 vs 0.506); the benign negative test was rejected in both arms (new-class accuracy 0.000) but ran on the last-episode model, not the pristine one; the pseudo sweep shows a window buffer can be benign-only (XSS seed 7).

**Next:** (a) seeds 7 and 123 on the real classes; (b) payload-grouped splits; (c) use ttl, total_len and t_delta, since payload alone cannot separate Hulk and slowloris from Slowhttptest and GoldenEye.
