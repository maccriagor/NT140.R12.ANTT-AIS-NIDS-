I split this into two groups, because I read some files in full and know the others only from your result notes.

- **Read as source (the `mlp` branch).** `skeleton.py`, `preprocess.py`, `pipeline.py`, `demo.py`, `plots.py`, `models/`, `tests/`. Your working copy has changed since: `pipeline.py` and `skeleton.py` now carry the window rule and the `--dedup-known` option, so function names may differ.
- **Known only from `results_week3.md` and `newrule.md`.** The Week 3 and Week 4 scripts. I haven't seen their source, so those descriptions are less certain.

## Core pipeline

| File | Functions |
|---|---|
| `skeleton.py` | Shared base. Loads `capped_sample.pkl` (`load_sample`), separates known from unknown classes (`split_known_unknown`), builds the label map, and makes the 70/15/15 splits and their fingerprint (`make_splits`, `load_or_make_splits`). Defines the model contract (`build_model`, `check_interface`, `to_input`). Training and evaluation: `train_one_epoch`, `predict`, `fit`, `evaluate`, `save_confusion`, `log_result` (appends to `results.md`). `main()` is the command-line entry for training one model. |
| `preprocess.py` | C1 payload-conflict cleaning. `_canonical_payload_key` maps a row to a template key or MD5, `resolve_payload_conflicts` keeps only majority-label rows, `print_dedup_stats` prints before/after counts. The working copy adds the known-only variant (`--dedup-known`). |
| `pipeline.py` | The AIS-NIDS system. Detector: `fit_temperature`, `predict_conf`, `calibrate_threshold`, `detect_unknown`, `unknown_detection_report`. Stream: `StreamCollector`, `collect_unknown_runs` (the run-of-4 rule; the working copy adds the 6-of-30 window). Memory: `MemoryModule` (ILD1 and VD1). Update: `extend_head`, `restore_backbone`, `UpdateConfig`, `incremental_update` (perturbation, weight alignment, refinement with KD and L2). Gate: `per_class_accuracy`, `evaluate_forgetting`, `evaluate_avg_accuracy`, `gate`, `print_gate`. Episodes: `learn_candidate`, `run_episode`, `benign_negative_test`; `main()` runs the three classes in sequence. |
| `models/mlp.py` | The `MLP` class (`1500 -> 512 -> 256 -> head`). |
| `models/registry.py` | `register`, the decorator that makes `build_model("mlp", n)` work. |
| `demo.py` | End-to-end demo for the presentation: prints stream profiles (`stream_profile`, `banner`) and runs detect, collect, update and gate without manual steps. |
| `plots.py` | Report figures and tables: `plot_confidence_histogram`, `plot_avg_incremental_accuracy`, `build_tables`. |

## Tests

| File | Functions |
|---|---|
| `tests/test_stream.py` | Checks the collector discards a run of 3, keeps a run of 4, flushes at the end of the stream, and handles interleaved runs. |
| `tests/test_update.py` | Checks `extend_head` keeps the old rows, `restore_backbone` restores weights and keeps the head, and temperature scaling is monotonic. |
| `tests/test_pipeline_short.py` | Short unknown runs trigger no update. |
| `tests/test_scorer.py` (and the root copy `test_scorer.py`) | Synthetic tests for the Week 3 scorers. |

## Week 3 and Week 4 scripts (from your notes)

| File | Function |
|---|---|
| `diagnostic.py` | Separability diagnostic: AUROC and TPR at 5% FPR for softmax, max logit, energy, Mahalanobis, kNN and the oracle probe, split into shared and distinct rows. Writes `diag_auroc_seed42.csv`. |
| `scorers.py` | `FeatureScorer` (kNN or k-means on the 256-d features, per-predicted-class thresholds) and `HybridScorer` (softmax OR kNN). Not wired into `pipeline.py`. |
| `pseudo_unknown.py` | Retrains a 10-class model with one known class held out and compares scorers (and collection rules) on it. |
| `pseudo_sweep.py` | Runs that experiment over 5 held-out classes and 3 seeds. Writes `pseudo_sweep_all.csv` and the `pseudo_pseudo_*.csv` files. |
| `real_unknown_eval.py` | Evaluates Bot, Hulk and slowloris with the chosen scorer and collection rule (run4 vs window). Writes `real_unknown_seed42_*.csv`. |
| `check_scorer_know.py` | Not in my notes, 896 bytes. It looks like a small check, so read it before deciding whether to push or delete it. |

For the Week 3 and Week 4 scripts, run `Select-String -Path *.py -Pattern "^def |^class "` to list the exact functions in your working copy.
