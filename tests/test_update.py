"""Unit tests for extend_head, restore_backbone, and incremental update mechanics (Plan Week 4.3 / P2)."""
import copy
import numpy as np
import torch
import torch.nn as nn

import pipeline as pl
import skeleton as sk


def test_extend_head_preserves_old_rows():
    torch.manual_seed(42)
    old_head = nn.Linear(256, 11)
    new_head = pl.extend_head(old_head)

    assert new_head.in_features == 256
    assert new_head.out_features == 12
    assert torch.equal(new_head.weight[:-1], old_head.weight)
    assert torch.equal(new_head.bias[:-1], old_head.bias)

    # Check forward pass on first 11 logits matches exactly
    x = torch.randn(8, 256)
    with torch.no_grad():
        out_old = old_head(x)
        out_new = new_head(x)
    assert torch.allclose(out_old, out_new[:, :-1], atol=1e-6)


def test_restore_backbone_restores_exact_weights_and_keeps_head():
    sk.set_seed(42)
    model_b = sk.build_model("mlp", 11)
    model_u = copy.deepcopy(model_b)
    model_u.head = pl.extend_head(model_u.head)

    # Perturb all weights in model_u
    with torch.no_grad():
        for p in model_u.parameters():
            p.add_(torch.randn_like(p) * 0.5)
        head_weight_after_perturb = model_u.head.weight.clone()
        head_bias_after_perturb = model_u.head.bias.clone()

    pl.restore_backbone(model_u, model_b)

    # Backbone must match model_b exactly
    for (kb, pb), (ku, pu) in zip(model_b.backbone.named_parameters(), model_u.backbone.named_parameters()):
        assert kb == ku
        assert torch.equal(pb, pu), f"backbone parameter {kb} was not restored"

    # Head must still hold the perturbed values
    assert torch.equal(model_u.head.weight, head_weight_after_perturb)
    assert torch.equal(model_u.head.bias, head_bias_after_perturb)


def test_temperature_scaling_monotonic():
    sk.set_seed(42)
    model = sk.build_model("mlp", 5)
    X = np.random.randint(0, 256, size=(32, 1500), dtype=np.uint8)
    conf_t1, pred_t1 = pl.predict_conf(model, X, temperature=1.0)
    conf_t2, pred_t2 = pl.predict_conf(model, X, temperature=2.0)

    # Temperature scaling preserves argmax predictions while softening confidence (>1.0)
    assert np.array_equal(pred_t1, pred_t2)
    assert np.all(conf_t2 <= conf_t1 + 1e-6)


def _make_deterministic_mlp(n_classes: int, new_correct_mask: bool = True) -> nn.Module:
    """Build an MLP whose argmax matches the active byte index (0..n_classes-1)."""
    model = sk.build_model("mlp", n_classes)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        for c in range(n_classes):
            model.backbone[0].weight[c, c] = 10.0
            model.backbone[2].weight[c, c] = 1.0
            model.head.weight[c, c] = 1.0
        if not new_correct_mask and n_classes > 0:
            model.head.weight[-1].zero_()
            model.head.bias[-1] = -5.0
    model.eval()
    return model


def _make_encoded_split(counts: list, correct_counts: list, wrong_target: int = 0):
    """Create (X uint8, y int64) where correct rows activate their own byte and wrong rows activate another class."""
    xs, ys = [], []
    n_classes = len(counts)
    for c, (total, ok) in enumerate(zip(counts, correct_counts)):
        x_c = np.zeros((total, 1500), dtype=np.uint8)
        x_c[:ok, c] = 255
        if ok < total:
            alt = (c + 1) % max(2, n_classes)
            if alt == c:
                alt = wrong_target
            x_c[ok:, alt] = 255
        xs.append(x_c)
        ys.append(np.full(total, c, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def test_gate_strict_rejects_zero_acc_new_class_with_1289_old_packets():
    # 11 old classes totaling 1,289 packets at ~99% accuracy (10x100 with 99/100 + 1x289 with 286/289 = 1276/1289)
    old_counts = [100] * 10 + [289]
    old_ok = [99] * 10 + [286]
    assert sum(old_counts) == 1289
    vd1 = _make_encoded_split(old_counts, old_ok)

    model_old = _make_deterministic_mlp(11)
    model_new_zero = _make_deterministic_mlp(12, new_correct_mask=False)

    # 20 packets of the new class (label 11), all misclassified (0% accuracy)
    X_new_20 = np.zeros((20, 1500), dtype=np.uint8)
    X_new_20[:, 11] = 255
    vd_new_zero = (X_new_20, np.full(20, 11, dtype=np.int64))

    # Strict gate must reject both with min_support=20 and min_support=30 (where 20 < 30 previously hid new_class_acc)
    for ms in (20, 30):
        res = pl.gate(model_old, model_new_zero, vd1, vd_new_zero, min_support=ms, gate_mode="strict")
        assert not res.accept
        assert res.new_class_acc == 0.0
        assert res.max_forgetting == 0.0
        assert res.old_only_drop == 0.0
        assert res.avg_old > 0.989
        assert "new_class_acc" in res.reason

    # Merged vd1 (vd_new=None) must also reject under strict mode
    vd_merged = (np.concatenate([vd1[0], vd_new_zero[0]]), np.concatenate([vd1[1], vd_new_zero[1]]))
    res_merged = pl.gate(model_old, model_new_zero, vd_merged, min_support=30, gate_mode="strict")
    assert not res_merged.accept
    assert res_merged.new_class_acc == 0.0

    # At 45% (9/20) on new class, combined drop is 0.045 <= 0.05 so standard passes, while strict rejects (< 50%)
    model_new_valid = _make_deterministic_mlp(12, new_correct_mask=True)
    X_new_45 = np.zeros((20, 1500), dtype=np.uint8)
    X_new_45[:9, 11] = 255
    X_new_45[9:, 0] = 255
    vd_new_45 = (X_new_45, np.full(20, 11, dtype=np.int64))

    res_std_45 = pl.gate(model_old, model_new_valid, vd1, vd_new_45, min_support=20, gate_mode="standard")
    res_strict_45 = pl.gate(model_old, model_new_valid, vd1, vd_new_45, min_support=20, gate_mode="strict")
    assert res_std_45.accept
    assert not res_strict_45.accept
    assert abs(res_strict_45.new_class_acc - 0.45) < 1e-6

    # At exactly 50% (10/20) on new class with 0% old forgetting, strict gate accepts
    X_new_50 = np.zeros((20, 1500), dtype=np.uint8)
    X_new_50[:10, 11] = 255
    X_new_50[10:, 0] = 255
    vd_new_50 = (X_new_50, np.full(20, 11, dtype=np.int64))
    res_strict_50 = pl.gate(model_old, model_new_valid, vd1, vd_new_50, min_support=20, gate_mode="strict")
    assert res_strict_50.accept
    assert abs(res_strict_50.new_class_acc - 0.50) < 1e-6

    # Conversely, if old classes drop > 5% (~0.99 -> ~0.939) while new class gets 100%, strict still rejects
    vd1_split_src_xs, vd1_split_src_ys = [], []
    for c, total in enumerate(old_counts):
        x_c = np.zeros((total, 1500), dtype=np.uint8)
        n_stable = 94 if c < 10 else 270
        n_drift = 5 if c < 10 else 16
        x_c[:n_stable, c] = 255
        x_c[n_stable:n_stable + n_drift, 12 + c] = 255
        x_c[n_stable + n_drift:, (c + 1) % 11] = 255
        vd1_split_src_xs.append(x_c)
        vd1_split_src_ys.append(np.full(total, c, dtype=np.int64))
    vd1_drift = (np.concatenate(vd1_split_src_xs, axis=0), np.concatenate(vd1_split_src_ys, axis=0))

    model_old_drift = _make_deterministic_mlp(11)
    model_new_drift = _make_deterministic_mlp(12, new_correct_mask=True)
    with torch.no_grad():
        for c in range(11):
            model_old_drift.backbone[0].weight[c, 12 + c] = 10.0
            model_new_drift.backbone[0].weight[(c + 1) % 11, 12 + c] = 10.0

    X_new_100 = np.zeros((20, 1500), dtype=np.uint8)
    X_new_100[:, 11] = 255
    vd_new_100 = (X_new_100, np.full(20, 11, dtype=np.int64))
    res_std_old_drop = pl.gate(model_old_drift, model_new_drift, vd1_drift, vd_new_100, min_support=20, gate_mode="standard")
    res_strict_old_drop = pl.gate(model_old_drift, model_new_drift, vd1_drift, vd_new_100, min_support=20, gate_mode="strict")
    assert res_std_old_drop.accept
    assert not res_strict_old_drop.accept
    assert res_strict_old_drop.old_only_drop > 0.05
    assert "drop(old)" in res_strict_old_drop.reason


def test_min_samples_blocks_small_stream_early():
    sk.set_seed(42)
    model = sk.build_model("mlp", 4)
    X_tr = np.random.randint(0, 256, size=(80, 1500), dtype=np.uint8)
    y_tr = np.repeat(np.arange(4, dtype=np.int64), 20)
    X_va = np.random.randint(0, 256, size=(40, 1500), dtype=np.uint8)
    y_va = np.repeat(np.arange(4, dtype=np.int64), 10)
    memory = pl.MemoryModule.build((X_tr, y_tr), (X_va, y_va), ild_min_per_class=5, vd_min_per_class=5, seed=42)
    vd_len_before = len(memory.vd1_y)

    # Stream has a valid run of 50 unknown packets (>= min_run=4), but < min_samples=100
    X_stream = np.random.randint(0, 256, size=(80, 1500), dtype=np.uint8)
    orig_detect = pl.detect_unknown
    try:
        def fake_detect(m, x, t, temperature=1.0):
            n = len(x)
            flags = np.zeros(n, dtype=bool)
            flags[10:60] = True
            return np.full(n, 0.4, dtype=np.float32), np.zeros(n, dtype=np.int64), flags

        pl.detect_unknown = fake_detect
        class_names = ["BENIGN", "A", "B", "C"]
        model_out, log = pl.run_episode(
            model, memory, X_stream, t=0.9, class_names=class_names,
            cfg=pl.UpdateConfig(refine_epochs=1), min_run=4
        )
        assert not log.accepted
        assert log.n_collected == 50
        assert log.gate is None
        assert len(class_names) == 4
        assert pl.n_outputs(model_out) == 4
        assert "too few collected packets, nothing learned" in log.notes
    finally:
        pl.detect_unknown = orig_detect

    # Direct learn_candidate call with 50 packets (< min_samples=100) must also block before training
    X_cand = np.random.randint(0, 256, size=(50, 1500), dtype=np.uint8)
    class_names_2 = ["BENIGN", "A", "B", "C"]
    model_out_2, res, accepted = pl.learn_candidate(
        model, memory, X_cand, class_names_2, pl.UpdateConfig(refine_epochs=1), "Unknown-1"
    )
    assert not accepted
    assert not res.accept
    assert "too few collected packets" in res.reason
    assert pl.n_outputs(model_out_2) == 4
    assert len(class_names_2) == 4
    assert len(memory.vd1_y) == vd_len_before


def test_split_new_class_uses_20_percent_or_min_50():
    sk.set_seed(42)
    X_tr = np.random.randint(0, 256, size=(80, 1500), dtype=np.uint8)
    y_tr = np.repeat(np.arange(4, dtype=np.int64), 20)
    X_va = np.random.randint(0, 256, size=(40, 1500), dtype=np.uint8)
    y_va = np.repeat(np.arange(4, dtype=np.int64), 10)
    memory = pl.MemoryModule.build((X_tr, y_tr), (X_va, y_va), ild_min_per_class=5, vd_min_per_class=30, seed=42)

    assert memory.vd_frac == 0.10
    assert memory.vd_min_per_class == 30
    assert memory.vd_new_frac == 0.20
    assert memory.vd_new_min == 50

    X_150 = np.random.randint(0, 256, size=(150, 1500), dtype=np.uint8)
    X_tr_150, (X_vd_150, y_vd_150) = memory.split_new_class(X_150, new_label=4)
    assert len(X_vd_150) == 50
    assert len(X_tr_150) == 100
    assert np.all(y_vd_150 == 4)

    X_400 = np.random.randint(0, 256, size=(400, 1500), dtype=np.uint8)
    X_tr_400, (X_vd_400, y_vd_400) = memory.split_new_class(X_400, new_label=4)
    assert len(X_vd_400) == 80
    assert len(X_tr_400) == 320
    assert np.all(y_vd_400 == 4)
