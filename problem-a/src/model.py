"""Calibrated logistic scoring weights learned via 5-fold GroupKFold CV."""
from __future__ import annotations

# Aligned with src.features.FEATURE_NAMES (26 features)
WEIGHTS = (
    0.92818835,   # exact_core_spaceless
    0.72464282,   # exact_core_str
    -3.02373246,  # idf_cosine
    7.04859255,   # char3_jaccard
    7.29664969,   # core_edit_sim
    -0.41403577,  # brand_edit_sim
    3.56894945,   # brand_is_transposition
    4.88836530,   # first_char_match
    -2.88230848,  # nonbrand_edit_sim
    3.02159052,   # prefix_match
    0.28382700,   # tok_len_ratio
    -0.70177302,  # legal_match
    0.00000000,   # legal_conflict
    0.00000000,   # ref_match
    -0.17709540,  # jur_match
    0.66785655,   # city_match
    -9.32322847,  # city_conflict
    2.63303897,   # street_match
    -1.80783765,  # street_conflict
    1.92548697,   # date_exact
    -5.14639131,  # date_conflict
    1.74547940,   # year_match
    -3.73731390,  # year_conflict
    -1.97652108,  # any_conflict
    0.54034128,   # num_struct_matches
    -1.95693774,  # delta_best_core
)

BIAS = -13.79579437
# Optimal OOF F1 probability threshold 0.36 -> logit = ln(0.36 / 0.64)
THRESHOLD_LOGIT = -0.57536414


def score_logit(feats: list[float]) -> float:
    """Compute raw linear logit for a feature vector."""
    total = BIAS
    for w, x in zip(WEIGHTS, feats):
        if x != 0.0:
            total += w * x
    return total
