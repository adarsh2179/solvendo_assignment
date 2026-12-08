"""5-fold GroupKFold CV for the 2-regime matcher (Structural Rules + Name Classifier)."""
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.blocking import CandidateBlocker, prepare_records
from src.features import (
    FEATURE_NAMES,
    add_query_relative_features,
    build_aux,
    build_idf,
    compute_name_features,
    compute_struct_flags,
    is_structural_match,
)


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def best_f1_threshold(y_true, probs, struct_tp, struct_fp, total_pos):
    """Find probability threshold maximizing combined Regime 1 + Regime 2 F1."""
    best_t, best_f1, best_p, best_r = 0.5, 0.0, 0.0, 0.0
    for t in np.linspace(0.10, 0.95, 86):
        pred = probs >= t
        tp = struct_tp + int(np.sum((pred == 1) & (y_true == 1)))
        fp = struct_fp + int(np.sum((pred == 1) & (y_true == 0)))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / total_pos if total_pos else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        if f1 > best_f1:
            best_t, best_f1, best_p, best_r = float(t), float(f1), float(p), float(r)
    return best_t, best_f1, best_p, best_r


def main():
    t0 = time.perf_counter()
    raw_a = load_csv(ROOT / "data" / "register_a.csv")
    raw_b = load_csv(ROOT / "data" / "register_b.csv")
    with open(ROOT / "data" / "sample_key.csv", newline="", encoding="utf-8") as f:
        sk_rows = list(csv.DictReader(f))

    recs_b, df_b = prepare_records(raw_b)
    recs_a, _ = prepare_records(raw_a, df_counts=df_b)
    blocker = CandidateBlocker(recs_b, df_b)

    df_all = df_b.copy()
    for a in recs_a:
        for t in set(a.core_tokens):
            df_all[t] += 1
    n_docs = len(recs_a) + len(recs_b)
    idf = build_idf(df_all, n_docs)
    aux_a = build_aux(recs_a, idf, n_docs)
    aux_b = build_aux(recs_b, idf, n_docs)

    id_to_a = {r.record_id: r for r in recs_a}
    id_to_bidx = {r.record_id: r.idx for r in recs_b}
    sk_a_ids = sorted({r["a_record_id"].strip() for r in sk_rows})
    pos_set = {
        (r["a_record_id"].strip(), r["b_record_id"].strip())
        for r in sk_rows
        if r["b_record_id"].strip()
    }
    total_pos = len(pos_set)

    struct_tp = 0
    struct_fp = 0
    struct_fp_list = []

    X_list = []
    y_list = []
    groups = []
    meta = []

    t_feat0 = time.perf_counter()
    n_cands = 0
    for g_idx, aid in enumerate(sk_a_ids):
        a = id_to_a[aid]
        aa = aux_a[a.idx]
        cands = blocker.candidates_for(a)
        n_cands += len(cands)
        a_rows = []
        a_labels = []
        a_meta = []
        for bi in cands:
            b = recs_b[bi]
            flags = compute_struct_flags(a, b)
            label = 1 if (aid, b.record_id) in pos_set else 0

            if is_structural_match(flags):
                if label == 1:
                    struct_tp += 1
                else:
                    struct_fp += 1
                    struct_fp_list.append((aid, b.record_id))
                continue

            if not (a.core_spaceless and b.core_spaceless):
                continue

            feats = compute_name_features(a, b, aa, aux_b[bi], flags)
            # Gate Regime 2 to plausible name matches so unrelated jur+date pairs don't corrupt weights
            # indices: char3_jaccard=3, core_edit_sim=4, brand_edit_sim=5, prefix_match=9
            if feats[4] >= 0.58 or feats[3] >= 0.28 or feats[5] >= 0.72 or feats[9] == 1.0:
                a_rows.append(feats)
                a_labels.append(label)
                a_meta.append((aid, b.record_id))

        add_query_relative_features(a_rows)
        for feats, label, m in zip(a_rows, a_labels, a_meta):
            X_list.append(feats)
            y_list.append(label)
            groups.append(g_idx)
            meta.append(m)

    t_feat1 = time.perf_counter()
    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)
    groups = np.array(groups, dtype=np.int32)

    blocked_pos = struct_tp + int(np.sum(y))
    print(f"Prep+block+feat on 2,500 queries ({n_cands:,} cands) in {t_feat1-t0:.2f}s (feat={t_feat1-t_feat0:.2f}s)")
    print(f"Blocking recall: {blocked_pos}/{total_pos} ({100*blocked_pos/total_pos:.2f}%)")
    print(f"Regime 1 Structural matches: TP={struct_tp}, FP={struct_fp}")
    for aid, bid in struct_fp_list:
        print("  STRUCT FP:", aid, bid, id_to_a[aid], recs_b[id_to_bidx[bid]])

    gkf = GroupKFold(n_splits=5)
    oof_lr = np.zeros(len(y), dtype=np.float64)
    oof_gb = np.zeros(len(y), dtype=np.float64)
    fold_idx = np.zeros(len(y), dtype=np.int32)

    for f_no, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        fold_idx[va_idx] = f_no
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[tr_idx])
        X_va_s = scaler.transform(X[va_idx])

        lr = LogisticRegression(C=0.5, max_iter=1000)
        lr.fit(X_tr_s, y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_va_s)[:, 1]

        gb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.06, random_state=42)
        gb.fit(X[tr_idx], y[tr_idx])
        oof_gb[va_idx] = gb.predict_proba(X[va_idx])[:, 1]

    t_lr, f1_lr, p_lr, r_lr = best_f1_threshold(y, oof_lr, struct_tp, struct_fp, total_pos)
    t_gb, f1_gb, p_gb, r_gb = best_f1_threshold(y, oof_gb, struct_tp, struct_fp, total_pos)
    print(f"\n5-Fold OOF Combined (Struct + LR):   thr={t_lr:.2f} | P={p_lr:.4f} | R={r_lr:.4f} | F1={f1_lr:.4f}")
    print(f"5-Fold OOF Combined (Struct + GBDT): thr={t_gb:.2f} | P={p_gb:.4f} | R={r_gb:.4f} | F1={f1_gb:.4f}")

    # Per-fold breakdown at fixed threshold t_lr (using all sample_key A-IDs assigned to each fold)
    fold_f1s = []
    # Map every sk A-ID to its fold (even if it had 0 Regime-2 candidates)
    aid_to_fold = {aid: g_idx % 5 for g_idx, aid in enumerate(sk_a_ids)}
    # Better: use GroupKFold over sk_a_ids directly or match groups from fold_idx
    a_to_f = {}
    for i, (aid, _) in enumerate(meta):
        a_to_f[aid] = int(fold_idx[i])
    for f_no in range(5):
        f_aids = {aid for aid, f in a_to_f.items() if f == f_no}
        f_pos = sum(1 for (aid, _) in pos_set if aid in f_aids)
        # Approximate fold struct TP on those A-IDs
        f_stp = sum(
            1 for aid in f_aids
            for bi in blocker.candidates_for(id_to_a[aid])
            if (aid, recs_b[bi].record_id) in pos_set
            and is_structural_match(compute_struct_flags(id_to_a[aid], recs_b[bi]))
        )
        mask = fold_idx == f_no
        pred_f = oof_lr[mask] >= t_lr
        tp = f_stp + int(np.sum((pred_f == 1) & (y[mask] == 1)))
        fp = int(np.sum((pred_f == 1) & (y[mask] == 0)))
        pf = tp / (tp + fp) if (tp + fp) else 0.0
        rf = tp / f_pos if f_pos else 0.0
        f1f = 2 * pf * rf / (pf + rf) if (pf + rf) else 0.0
        fold_f1s.append(f1f)
        print(f"  Fold {f_no+1}: P={pf:.4f} | R={rf:.4f} | F1={f1f:.4f} (pos={f_pos}, tp={tp}, fp={fp})")
    print(f"  Fold F1 mean={np.mean(fold_f1s):.4f}, std={np.std(fold_f1s):.4f}")

    # Inspect OOF LR errors
    pred_lr = oof_lr >= t_lr
    fps = [i for i in range(len(y)) if pred_lr[i] == 1 and y[i] == 0]
    fns = [i for i in range(len(y)) if pred_lr[i] == 0 and y[i] == 1]
    print(f"\nOOF LR Errors: FP={len(fps)}, FN_in_name_regime={len(fns)}, unblocked_or_dropped_noname={total_pos - blocked_pos}")

    print("\n--- All OOF False Positives ---")
    for i in fps[:25]:
        aid, bid = meta[i]
        a, b = id_to_a[aid], recs_b[id_to_bidx[bid]]
        print(f"  p={oof_lr[i]:.3f} | {aid}<->{bid}")
        print(f"    A: {a.raw_name!r} | {a.jur} | {a.city_full or a.city_code3} | {a.street_norm!r} | {a.dates or a.year} | {a.ref}")
        print(f"    B: {b.raw_name!r} | {b.jur} | {b.city_full or b.city_code3} | {b.street_norm!r} | {b.dates or b.year} | {b.ref}")

    print("\n--- OOF False Negatives (Name Regime, up to 25) ---")
    for i in fns[:25]:
        aid, bid = meta[i]
        a, b = id_to_a[aid], recs_b[id_to_bidx[bid]]
        print(f"  p={oof_lr[i]:.3f} | {aid}<->{bid}")
        print(f"    A: {a.raw_name!r} | {a.jur} | {a.city_full or a.city_code3} | {a.street_norm!r} | {a.dates or a.year} | {a.ref}")
        print(f"    B: {b.raw_name!r} | {b.jur} | {b.city_full or b.city_code3} | {b.street_norm!r} | {b.dates or b.year} | {b.ref}")

    scaler_full = StandardScaler()
    X_s = scaler_full.fit_transform(X)
    lr_full = LogisticRegression(C=0.5, max_iter=1000)
    lr_full.fit(X_s, y)
    w_raw = lr_full.coef_[0] / scaler_full.scale_
    b_raw = float(lr_full.intercept_[0] - np.sum(lr_full.coef_[0] * scaler_full.mean_ / scaler_full.scale_))
    print("\n--- Learned Pure-Python Linear Weights (Name Regime) ---")
    for name, w in zip(FEATURE_NAMES, w_raw):
        print(f"  {name:<24}: {w:+.8f}")
    print(f"  {'BIAS':<24}: {b_raw:+.8f}")
    print(f"  {'THRESHOLD':<24}: {t_lr:.2f} (logit={math.log(t_lr/(1-t_lr)):+.8f})")


if __name__ == "__main__":
    main()
