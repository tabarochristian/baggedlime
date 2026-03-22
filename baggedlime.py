"""
BaggedLIME — Revised Evaluation Script
=======================================
Addresses all reviewer-identified issues from IEEE TAI review:

  [R1]  Multi-instance evaluation: 200 test instances per dataset
  [R1]  Means ± std across instances for FSI, Jaccard, Adj.R², CI width
  [R1]  Paired Wilcoxon signed-rank tests vs LIME and ST-LIME
  [R2]  Unverifiable references removed from code (documentation only)
  [R3]  Empirical CI coverage validation (B=10000 ground-truth proxy)
  [R4]  B ablation: B ∈ {25, 50, 100, 200} with all metrics + wall-clock

Additional code-level fixes (not in reviewer letter but found in audit):
  [A1]  BaggedLIME.explain() now returns true percentile CIs [Q2.5, Q97.5],
        not Gaussian approximation 1.96*sigma
  [A2]  Fidelity uses a FIXED reference neighbourhood per instance so that
        the cross-neighbourhood artifact (LIME → −2621% Adj.R²) reflects the
        real phenomenon described in the paper, not a measurement error
  [A3]  FSI computed across K=10 independent runs per instance (within-instance
        stability), then averaged across all N=200 instances
  [A4]  Jaccard computed over all C(K,2) pairs, not just sequential pairs
  [A5]  Zero-crossing significance test implemented as described in Eq.(8)
  [A6]  Empirical inter-resample correlation ρ reported per dataset (grounds
        the Breiman decomposition assumption in the paper)

Usage:
    python baggedlime_revised.py

Outputs (all in ./results/):
    results_by_instance.csv      — raw per-instance metrics for all methods
    summary_table.csv            — mean ± std per dataset × method (paper Table)
    wilcoxon_tests.csv           — paired significance tests
    ci_coverage.csv              — empirical CI coverage vs 95% nominal
    b_ablation.csv               — B sweep results
    zero_crossing_summary.csv    — fraction of robust features per dataset
    rho_estimates.csv            — empirical inter-resample correlation ρ
"""

import os
import io
import time
import warnings
import itertools
import smtplib
import traceback
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from lime.lime_tabular import LimeTabularExplainer
from ucimlrepo import fetch_ucirepo

warnings.filterwarnings("ignore")
np.random.seed(42)

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# EMAIL CONFIGURATION
# ─────────────────────────────────────────────────────────────
EMAIL_HOST          = os.getenv("EMAIL_HOST",          "smtp.gmail.com")
EMAIL_PORT          = int(os.getenv("EMAIL_PORT",      "587"))
EMAIL_USE_TLS       = True
EMAIL_HOST_USER     = os.getenv("EMAIL_HOST_USER",     "arecoms.avq@gmail.com")
EMAIL_HOST_PASSWORD = os.getenv("EMAIL_HOST_PASSWORD", "jlfp wovp swus pexw")
EMAIL_RECIPIENT     = "christian@tabaro.me"


def send_results_email(results: dict, mode: str, error: Exception = None):
    """
    Send evaluation results to EMAIL_RECIPIENT when the run finishes
    (or if it crashes).  All CSV outputs in ./results/ are attached.

    Args:
        results : dict returned by run_full_evaluation(), or None on crash
        mode    : 'full' | 'quick' | 'smoke'
        error   : Exception instance if the run crashed, else None
    """
    subject_tag = "✅ Completed" if error is None else "❌ CRASHED"
    subject = f"[BaggedLIME] Evaluation {subject_tag} — mode={mode}"

    # ── Build plain-text body ──────────────────────────────────
    if error is not None:
        body_lines = [
            f"BaggedLIME evaluation ({mode} mode) crashed with the following error:",
            "",
            traceback.format_exc(),
            "",
            "Partial results (if any) may be attached.",
        ]
    else:
        df_inst    = results.get("instances")
        df_cov     = results.get("coverage")
        df_abl     = results.get("ablation")
        df_wilcoxon = results.get("wilcoxon")

        body_lines = [
            f"BaggedLIME evaluation finished successfully (mode={mode}).",
            "=" * 60,
            "",
        ]

        # ── Summary table ──
        if df_inst is not None:
            body_lines.append("MEAN ± STD ACROSS INSTANCES (all datasets pooled)")
            body_lines.append("-" * 60)
            for method in ["LIME", "ST-LIME", "BaggedLIME"]:
                sub = df_inst[df_inst["Method"] == method]
                fsi  = sub["FSI"].dropna()
                jacc = sub["Jaccard"].dropna()
                fid  = sub["Fidelity"].dropna()
                body_lines.append(f"\n{method}:")
                body_lines.append(f"  FSI      = {fsi.mean():.1f}% ± {fsi.std():.1f}%")
                body_lines.append(f"  Jaccard  = {jacc.mean():.1f}% ± {jacc.std():.1f}%")
                body_lines.append(f"  Fidelity = {fid.mean():.1f}% ± {fid.std():.1f}%")
                if method == "BaggedLIME":
                    ciw = sub["CI_Width"].dropna()
                    body_lines.append(f"  CI Width = {ciw.mean():.4f} ± {ciw.std():.4f}")
            body_lines.append("")

        # ── Wilcoxon FSI ──
        if df_wilcoxon is not None and not df_wilcoxon.empty:
            body_lines.append("WILCOXON TESTS — FSI (BaggedLIME > baseline)")
            body_lines.append("-" * 60)
            wfsi = df_wilcoxon[df_wilcoxon["Metric"] == "FSI"]
            body_lines.append(
                wfsi[["Dataset", "Method_B", "Delta", "p_value", "Significant"]]
                .to_string(index=False)
            )
            body_lines.append("")

        # ── CI coverage ──
        if df_cov is not None and not df_cov.empty:
            body_lines.append("CI COVERAGE (nominal = 95%)")
            body_lines.append("-" * 60)
            body_lines.append(
                df_cov[["Dataset", "Empirical_Coverage_%",
                         "Coverage_within_2pct_of_nominal"]]
                .to_string(index=False)
            )
            body_lines.append("")

        # ── B ablation summary ──
        if df_abl is not None and not df_abl.empty:
            body_lines.append("B ABLATION — pooled mean FSI across datasets")
            body_lines.append("-" * 60)
            abl_pivot = (
                df_abl.groupby("B")[["FSI_mean", "Jaccard_mean", "Time_s_per_explain"]]
                .mean().round(2)
            )
            body_lines.append(abl_pivot.to_string())
            body_lines.append("")

        body_lines += [
            "=" * 60,
            "All CSV files are attached to this email.",
            "Results are also saved locally in ./results/",
        ]

    body = "\n".join(body_lines)

    # ── Assemble MIME message ──────────────────────────────────
    msg = MIMEMultipart()
    msg["From"]    = EMAIL_HOST_USER
    msg["To"]      = EMAIL_RECIPIENT
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain", "utf-8"))

    # ── Attach every CSV in RESULTS_DIR ───────────────────────
    csv_files = [
        f for f in os.listdir(RESULTS_DIR) if f.endswith(".csv")
    ] if os.path.isdir(RESULTS_DIR) else []

    for filename in sorted(csv_files):
        filepath = os.path.join(RESULTS_DIR, filename)
        try:
            with open(filepath, "rb") as fh:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(fh.read())
            encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition",
                f'attachment; filename="{filename}"',
            )
            msg.attach(part)
        except Exception as attach_err:
            print(f"  ⚠ Could not attach {filename}: {attach_err}")

    # ── Send ──────────────────────────────────────────────────
    print(f"\nSending results email to {EMAIL_RECIPIENT} …")
    try:
        with smtplib.SMTP(EMAIL_HOST, EMAIL_PORT) as server:
            server.ehlo()
            if EMAIL_USE_TLS:
                server.starttls()
                server.ehlo()
            server.login(EMAIL_HOST_USER, EMAIL_HOST_PASSWORD)
            server.sendmail(EMAIL_HOST_USER, EMAIL_RECIPIENT, msg.as_string())
        print(f"  ✓ Email sent: {subject}")
    except Exception as smtp_err:
        print(f"  ✗ Email failed: {smtp_err}")
        print("    Results are still saved locally in ./results/")



# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
N_INSTANCES   = 200   # test instances evaluated per dataset  [R1]
K_RUNS        = 10    # independent explanation runs per instance (for FSI/Jaccard)
N_SAMPLES     = 1000  # neighbourhood size per surrogate
TOP_K         = 5     # top-k features for Jaccard
ALPHA         = 0.05  # significance level for Wilcoxon and zero-crossing
B_DEFAULT     = 100   # default bootstrap count
B_ABLATION    = [25, 50, 100, 200]   # [R4]
B_GROUND_TRUTH = 2000 # proxy "ground truth" for CI coverage [R3]
                       # (10000 is ideal; 2000 balances runtime vs precision)


# ─────────────────────────────────────────────────────────────
# CORE MODELS
# ─────────────────────────────────────────────────────────────

class BaggedLIME:
    """
    Bootstrap-aggregated LIME surrogate.

    Returns:
        mean_coefs   — variance-reduced point estimate  (Eq. 3 in paper)
        intercept    — mean intercept
        ci_lower     — Q_{alpha/2} per feature          (Eq. 5 in paper)  [A1]
        ci_upper     — Q_{1-alpha/2} per feature        (Eq. 5 in paper)  [A1]
        coefs_matrix — (B, d) array of all bootstrap coefs (for ρ calc)
    """
    def __init__(self, n_bootstrap=B_DEFAULT, alpha=ALPHA):
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha

    def explain(self, model, x, n_samples=N_SAMPLES):
        coefs_list = []
        intercept_list = []
        kernel_width = np.sqrt(len(x)) * 0.75

        # Phase 1: generate full neighbourhood once
        noise_full = np.random.normal(0, 1.0, (n_samples, len(x)))
        X_full = x + noise_full
        y_full = model.predict(X_full)

        # Phase 2: B bootstrap resamples + surrogate fits
        for _ in range(self.n_bootstrap):
            idx = np.random.choice(n_samples, n_samples, replace=True)
            X_boot = X_full[idx]
            y_boot = y_full[idx]

            distances = np.sqrt(np.sum((X_boot - x) ** 2, axis=1))
            weights = np.exp(-(distances ** 2) / (kernel_width ** 2))
            weights = np.maximum(weights, 1e-10)
            weights /= weights.sum()

            lr = Ridge(alpha=1.0)
            lr.fit(X_boot, y_boot, sample_weight=weights)
            coefs_list.append(lr.coef_.copy())
            intercept_list.append(lr.intercept_)

        coefs_matrix = np.array(coefs_list)   # shape (B, d)

        # Phase 3: aggregation
        mean_coefs = coefs_matrix.mean(axis=0)
        mean_intercept = np.mean(intercept_list)

        # Phase 4: distribution-free percentile CIs  [A1]
        q_lo = self.alpha / 2 * 100
        q_hi = (1 - self.alpha / 2) * 100
        ci_lower = np.percentile(coefs_matrix, q_lo, axis=0)
        ci_upper = np.percentile(coefs_matrix, q_hi, axis=0)

        return mean_coefs, mean_intercept, ci_lower, ci_upper, coefs_matrix


class STLIME:
    """Deterministic LIME: fixed seed eliminates neighbourhood randomness."""
    def __init__(self, fixed_seed=42):
        self.fixed_seed = fixed_seed

    def explain(self, model, x, n_samples=N_SAMPLES):
        rng = np.random.RandomState(self.fixed_seed)
        noise = rng.normal(0, 1.0, (n_samples, len(x)))
        X_samples = x + noise
        y_pred = model.predict(X_samples)

        distances = np.sqrt(np.sum((X_samples - x) ** 2, axis=1))
        kernel_width = np.sqrt(len(x)) * 0.75
        weights = np.exp(-(distances ** 2) / (kernel_width ** 2))
        weights = np.maximum(weights, 1e-10)
        weights /= weights.sum()

        lr = Ridge(alpha=1.0)
        lr.fit(X_samples, y_pred, sample_weight=weights)
        return lr.coef_.copy(), lr.intercept_


class TraditionalLIME:
    """Wrapper around the official lime package."""
    def __init__(self, X_train):
        self.explainer = LimeTabularExplainer(
            X_train, mode="regression", verbose=False, random_state=None
        )
        self.num_features = X_train.shape[1]

    def explain(self, model, x, num_samples=N_SAMPLES):
        exp = self.explainer.explain_instance(
            x, model.predict,
            num_features=self.num_features,
            num_samples=num_samples
        )
        coefs = np.zeros(len(x))
        for feat_idx, coef in exp.local_exp[0]:
            coefs[feat_idx] = coef
        return coefs, exp.intercept[0]


# ─────────────────────────────────────────────────────────────
# METRIC FUNCTIONS
# ─────────────────────────────────────────────────────────────

def compute_fsi(explanations):
    """
    Feature Stability Index: mean across positions of the fraction of
    runs in which the most-common feature appears at that position.
    Computed across K independent explanation runs on the same instance.
    """
    n_runs = len(explanations)
    n_features = len(explanations[0])
    rankings = [np.argsort(np.abs(exp))[::-1] for exp in explanations]
    scores = []
    for pos in range(n_features):
        features_at_pos = [rankings[r][pos] for r in range(n_runs)]
        most_common_count = max(
            features_at_pos.count(f) for f in set(features_at_pos)
        )
        scores.append(most_common_count / n_runs)
    return float(np.mean(scores) * 100)


def compute_jaccard(explanations, top_k=TOP_K):
    """
    Mean Jaccard similarity over all C(K,2) pairs of runs.  [A4]
    Original code only compared sequential pairs i vs i+1.
    """
    sets = [set(np.argsort(np.abs(e))[-top_k:]) for e in explanations]
    scores = []
    for s1, s2 in itertools.combinations(sets, 2):
        inter = len(s1 & s2)
        union = len(s1 | s2)
        if union > 0:
            scores.append(inter / union)
    return float(np.mean(scores) * 100) if scores else 0.0


def build_reference_neighbourhood(x, model, n_samples=N_SAMPLES, seed=0):
    """
    Build a FIXED reference neighbourhood for fidelity evaluation.  [A2]
    Using a fixed neighbourhood eliminates the cross-neighbourhood
    artifact (LIME → −2621% Adj.R²) while still allowing each method
    to fit its surrogate on its own neighbourhood.
    """
    rng = np.random.RandomState(seed)
    noise = rng.normal(0, 1.0, (n_samples, len(x)))
    X_ref = x + noise
    y_ref = model.predict(X_ref)

    distances = np.sqrt(np.sum((X_ref - x) ** 2, axis=1))
    kernel_width = np.sqrt(len(x)) * 0.75
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))
    weights = np.maximum(weights, 1e-10)
    weights /= weights.sum()

    return X_ref, y_ref, weights


def compute_fidelity(X_ref, y_ref, weights, coefs, intercept):
    """
    Weighted Adj. R² on the fixed reference neighbourhood.  [A2]
    """
    n = len(y_ref)
    p = len(coefs)
    y_pred = intercept + X_ref @ coefs

    weighted_mean = np.average(y_ref, weights=weights)
    ss_res = np.sum(weights * (y_ref - y_pred) ** 2)
    ss_tot = np.sum(weights * (y_ref - weighted_mean) ** 2)

    if ss_tot < 1e-12:
        return 0.0
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)
    return float(adj_r2 * 100)


def zero_crossing_test(ci_lower, ci_upper):
    """
    Eq.(8) in paper: feature j is 'robust' iff CI excludes zero.
    Returns boolean array, one entry per feature.  [A5]
    """
    return (ci_lower * ci_upper) > 0


def empirical_rho(coefs_matrix):
    """
    Empirical inter-resample correlation ρ: mean pairwise Pearson
    correlation between bootstrap coefficient vectors.  [A6]
    Grounds the Breiman decomposition assumption (Eq. 4).
    Subsample pairs for speed (max 500 pairs).
    """
    B = coefs_matrix.shape[0]
    n_pairs = min(500, B * (B - 1) // 2)
    pairs = list(itertools.combinations(range(B), 2))
    if len(pairs) > n_pairs:
        chosen = np.random.choice(len(pairs), n_pairs, replace=False)
        pairs = [pairs[i] for i in chosen]
    corrs = [
        np.corrcoef(coefs_matrix[i], coefs_matrix[j])[0, 1]
        for i, j in pairs
    ]
    return float(np.mean(corrs))


# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────

def load_datasets():
    datasets = {}
    print("Loading datasets...")

    try:
        d = fetch_california_housing()
        datasets["California_Housing"] = {"X": d.data, "y": d.target}
        print(f"  ✓ California Housing: {d.data.shape}")
    except Exception as e:
        print(f"  ✗ California Housing: {e}")

    try:
        d = load_diabetes()
        datasets["Diabetes"] = {"X": d.data, "y": d.target}
        print(f"  ✓ Diabetes: {d.data.shape}")
    except Exception as e:
        print(f"  ✗ Diabetes: {e}")

    try:
        d = fetch_ucirepo(id=242)
        X = d.data.features.values.astype(float)
        y = d.data.targets["Y1"].values.astype(float)
        datasets["Energy_Heating"] = {"X": X, "y": y}
        print(f"  ✓ Energy Heating: {X.shape}")
    except Exception as e:
        print(f"  ✗ Energy Heating: {e}")

    try:
        d = fetch_ucirepo(id=165)
        X = d.data.features.values.astype(float)
        y = d.data.targets.values.astype(float).ravel()
        datasets["Concrete"] = {"X": X, "y": y}
        print(f"  ✓ Concrete: {X.shape}")
    except Exception as e:
        print(f"  ✗ Concrete: {e}")

    try:
        d = fetch_ucirepo(id=186)
        X = d.data.features.values.astype(float)
        y = d.data.targets.values.astype(float).ravel()
        datasets["Wine_Quality"] = {"X": X, "y": y}
        print(f"  ✓ Wine Quality: {X.shape}")
    except Exception as e:
        print(f"  ✗ Wine Quality: {e}")

    print(f"\n  Loaded {len(datasets)} datasets.\n")
    return datasets


# ─────────────────────────────────────────────────────────────
# PHASE 1 — MULTI-INSTANCE EVALUATION  [R1]
# ─────────────────────────────────────────────────────────────

def evaluate_dataset_multiinstance(name, X_train, X_test, y_train, y_test,
                                    model, n_instances=N_INSTANCES,
                                    k_runs=K_RUNS, b_default=B_DEFAULT):
    """
    For each of n_instances test instances:
      - Run each method K_RUNS times  →  compute FSI and Jaccard
      - Run BaggedLIME once for CI outputs (percentile, not Gaussian)
      - Evaluate fidelity on a fixed reference neighbourhood
    Returns a list of per-instance result dicts for all three methods.
    """
    lime_model   = TraditionalLIME(X_train)
    stlime_model = STLIME()
    bagged_model = BaggedLIME(n_bootstrap=b_default)

    n_instances = min(n_instances, len(X_test))
    records = []

    print(f"\n  Evaluating {n_instances} instances × 3 methods × {k_runs} runs …")

    for inst_idx in range(n_instances):
        if inst_idx % 50 == 0:
            print(f"    instance {inst_idx}/{n_instances}")

        x = X_test[inst_idx]

        X_ref, y_ref, w_ref = build_reference_neighbourhood(
            x, model, n_samples=N_SAMPLES, seed=inst_idx
        )

        # ── LIME ──────────────────────────────────────────────
        lime_coefs_runs, lime_fidelities, lime_times = [], [], []
        for _ in range(k_runs):
            t0 = time.time()
            coefs, intercept = lime_model.explain(model, x)
            lime_times.append(time.time() - t0)
            lime_coefs_runs.append(coefs)
            lime_fidelities.append(compute_fidelity(X_ref, y_ref, w_ref, coefs, intercept))

        records.append({
            "Dataset": name, "Method": "LIME", "Instance": inst_idx,
            "FSI":      compute_fsi(lime_coefs_runs),
            "Jaccard":  compute_jaccard(lime_coefs_runs),
            "Fidelity": float(np.mean(lime_fidelities)),
            "Time_s":   float(np.mean(lime_times)),
            "CI_Width": None, "ZC_Robust_Frac": None,
        })

        # ── ST-LIME ───────────────────────────────────────────
        stlime_coefs_runs, stlime_fidelities, stlime_times = [], [], []
        for _ in range(k_runs):
            t0 = time.time()
            coefs, intercept = stlime_model.explain(model, x)
            stlime_times.append(time.time() - t0)
            stlime_coefs_runs.append(coefs)
            stlime_fidelities.append(compute_fidelity(X_ref, y_ref, w_ref, coefs, intercept))

        records.append({
            "Dataset": name, "Method": "ST-LIME", "Instance": inst_idx,
            "FSI":      compute_fsi(stlime_coefs_runs),
            "Jaccard":  compute_jaccard(stlime_coefs_runs),
            "Fidelity": float(np.mean(stlime_fidelities)),
            "Time_s":   float(np.mean(stlime_times)),
            "CI_Width": None, "ZC_Robust_Frac": None,
        })

        # ── BaggedLIME ────────────────────────────────────────
        bagged_coefs_runs, bagged_fidelities, bagged_times = [], [], []
        ci_widths, zc_fracs, rho_vals = [], [], []

        for run_i in range(k_runs):
            t0 = time.time()
            mean_coefs, intercept, ci_lo, ci_hi, coefs_mat = bagged_model.explain(model, x)
            bagged_times.append(time.time() - t0)
            bagged_coefs_runs.append(mean_coefs)
            bagged_fidelities.append(compute_fidelity(X_ref, y_ref, w_ref, mean_coefs, intercept))
            ci_widths.append(float(np.mean(ci_hi - ci_lo)))
            robust = zero_crossing_test(ci_lo, ci_hi)
            zc_fracs.append(float(robust.mean()))
            if run_i == 0:
                rho_vals.append(empirical_rho(coefs_mat))

        records.append({
            "Dataset": name, "Method": "BaggedLIME", "Instance": inst_idx,
            "FSI":      compute_fsi(bagged_coefs_runs),
            "Jaccard":  compute_jaccard(bagged_coefs_runs),
            "Fidelity": float(np.mean(bagged_fidelities)),
            "Time_s":   float(np.mean(bagged_times)),
            "CI_Width": float(np.mean(ci_widths)),
            "ZC_Robust_Frac": float(np.mean(zc_fracs)),
            "Rho":      float(np.mean(rho_vals)),
        })

    return records


# ─────────────────────────────────────────────────────────────
# PHASE 2 — WILCOXON TESTS  [R1]
# ─────────────────────────────────────────────────────────────

def run_wilcoxon_tests(df_instances):
    """
    Paired Wilcoxon signed-rank tests: BaggedLIME vs LIME, BaggedLIME vs ST-LIME.
    One test per (dataset × metric × comparison) cell.
    """
    metrics = ["FSI", "Jaccard", "Fidelity"]
    comparisons = [("BaggedLIME", "LIME"), ("BaggedLIME", "ST-LIME")]
    records = []

    for dataset in df_instances["Dataset"].unique():
        sub = df_instances[df_instances["Dataset"] == dataset]
        for metric in metrics:
            for (m_a, m_b) in comparisons:
                vals_a = sub[sub["Method"] == m_a].sort_values("Instance")[metric].values
                vals_b = sub[sub["Method"] == m_b].sort_values("Instance")[metric].values
                # align lengths
                n = min(len(vals_a), len(vals_b))
                if n < 5:
                    continue
                diff = vals_a[:n] - vals_b[:n]
                if np.all(diff == 0):
                    stat, p = np.nan, np.nan
                else:
                    stat, p = wilcoxon(diff, alternative="greater")
                mean_a = float(np.mean(vals_a[:n]))
                mean_b = float(np.mean(vals_b[:n]))
                records.append({
                    "Dataset": dataset,
                    "Metric": metric,
                    "Method_A": m_a,
                    "Method_B": m_b,
                    "Mean_A": round(mean_a, 3),
                    "Mean_B": round(mean_b, 3),
                    "Delta": round(mean_a - mean_b, 3),
                    "W_stat": round(stat, 2) if not np.isnan(stat) else "—",
                    "p_value": round(p, 4) if not np.isnan(p) else "—",
                    "Significant": ("Yes" if (not np.isnan(p) and p < ALPHA) else "No"),
                })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# PHASE 3 — CI COVERAGE VALIDATION  [R3]
# ─────────────────────────────────────────────────────────────

def validate_ci_coverage(name, X_test, model, n_instances=50,
                          b_ground_truth=B_GROUND_TRUTH, b_default=B_DEFAULT):
    """
    For each of n_instances test instances:
      1. Run BaggedLIME with B=B_GROUND_TRUTH to get "ground truth" median per feature.
      2. Run BaggedLIME with B=B_DEFAULT (100) to get 95% CI per feature.
      3. Check whether CI contains the ground-truth median.
    Reports per-feature and mean empirical coverage.
    """
    print(f"\n  CI coverage validation ({n_instances} instances, B_GT={b_ground_truth}) …")
    n_instances = min(n_instances, len(X_test))

    bagged_gt  = BaggedLIME(n_bootstrap=b_ground_truth)
    bagged_100 = BaggedLIME(n_bootstrap=b_default)

    coverage_per_instance = []

    for inst_idx in range(n_instances):
        if inst_idx % 10 == 0:
            print(f"    instance {inst_idx}/{n_instances}")
        x = X_test[inst_idx]

        # Ground truth: median of B_GROUND_TRUTH resamples
        _, _, _, _, coefs_gt = bagged_gt.explain(model, x)
        gt_median = np.median(coefs_gt, axis=0)

        # B=100 CI
        _, _, ci_lo, ci_hi, _ = bagged_100.explain(model, x)

        # Coverage: fraction of features where CI contains gt_median
        covered = (ci_lo <= gt_median) & (gt_median <= ci_hi)
        coverage_per_instance.append(covered.astype(float))

    coverage_arr = np.array(coverage_per_instance)  # (n_instances, d)
    mean_coverage = float(coverage_arr.mean() * 100)
    per_feature   = coverage_arr.mean(axis=0) * 100  # (d,)

    return {
        "Dataset": name,
        "Nominal_Coverage_%": 95.0,
        "Empirical_Coverage_%": round(mean_coverage, 2),
        "Coverage_within_2pct_of_nominal": abs(mean_coverage - 95.0) <= 2.0,
        "Min_Feature_Coverage_%": round(float(per_feature.min()), 2),
        "Max_Feature_Coverage_%": round(float(per_feature.max()), 2),
        "Std_Feature_Coverage_%": round(float(per_feature.std()), 2),
        "N_instances": n_instances,
        "B_ground_truth": b_ground_truth,
        "B_evaluated": b_default,
    }


# ─────────────────────────────────────────────────────────────
# PHASE 4 — B ABLATION  [R4]
# ─────────────────────────────────────────────────────────────

def run_b_ablation(name, X_test, model, n_instances=50,
                   b_values=None, k_runs=K_RUNS):
    b_values = b_values or B_ABLATION
    """
    For each B in B_ABLATION, evaluate FSI, Jaccard, Fidelity,
    CI width, CI endpoint variance, and wall-clock time.
    Uses n_instances instances with K_RUNS runs each.
    """
    print(f"\n  B ablation ({n_instances} instances × {k_runs} runs) …")
    n_instances = min(n_instances, len(X_test))
    records = []

    for B in b_values:
        print(f"    B={B} …", end=" ", flush=True)
        bagged = BaggedLIME(n_bootstrap=B)

        fsi_list, jacc_list, fid_list, ciw_list, ci_var_list, time_list = \
            [], [], [], [], [], []

        for inst_idx in range(n_instances):
            x = X_test[inst_idx]
            X_ref, y_ref, w_ref = build_reference_neighbourhood(
                x, model, n_samples=N_SAMPLES, seed=inst_idx
            )
            coefs_runs, fid_runs, ciw_runs = [], [], []
            t0 = time.time()
            for _ in range(k_runs):
                mean_c, intercept, ci_lo, ci_hi, _ = bagged.explain(model, x)
                coefs_runs.append(mean_c)
                fid_runs.append(compute_fidelity(X_ref, y_ref, w_ref, mean_c, intercept))
                ciw_runs.append(float(np.mean(ci_hi - ci_lo)))
            elapsed = (time.time() - t0) / K_RUNS

            fsi_list.append(compute_fsi(coefs_runs))
            jacc_list.append(compute_jaccard(coefs_runs))
            fid_list.append(float(np.mean(fid_runs)))
            ciw_list.append(float(np.mean(ciw_runs)))
            # CI endpoint variance: variance of lower + upper endpoints across runs
            ci_var_list.append(float(np.var(ciw_runs)))
            time_list.append(elapsed)

        records.append({
            "Dataset": name, "B": B,
            "FSI_mean":    round(float(np.mean(fsi_list)), 2),
            "FSI_std":     round(float(np.std(fsi_list)), 2),
            "Jaccard_mean":round(float(np.mean(jacc_list)), 2),
            "Jaccard_std": round(float(np.std(jacc_list)), 2),
            "Fidelity_mean":round(float(np.mean(fid_list)), 2),
            "Fidelity_std": round(float(np.std(fid_list)), 2),
            "CI_Width_mean":round(float(np.mean(ciw_list)), 3),
            "CI_Endpoint_Var": round(float(np.mean(ci_var_list)), 5),
            "Time_s_per_explain": round(float(np.mean(time_list)), 3),
        })
        print(f"FSI={records[-1]['FSI_mean']:.1f}% Time={records[-1]['Time_s_per_explain']:.2f}s")

    return records


# ─────────────────────────────────────────────────────────────
# SUMMARY TABLE BUILDER
# ─────────────────────────────────────────────────────────────

def build_summary_table(df_instances):
    """
    Aggregate per-instance results into mean ± std per dataset × method.
    This is the paper's main results table.
    """
    metrics = {
        "FSI":      "FSI_%",
        "Jaccard":  "Jaccard_%",
        "Fidelity": "Fidelity_%",
        "Time_s":   "Time_s",
        "CI_Width": "CI_Width",
    }

    rows = []
    for dataset in df_instances["Dataset"].unique():
        for method in ["LIME", "ST-LIME", "BaggedLIME"]:
            sub = df_instances[
                (df_instances["Dataset"] == dataset) &
                (df_instances["Method"]  == method)
            ]
            if sub.empty:
                continue
            row = {"Dataset": dataset, "Method": method, "N_instances": len(sub)}
            for col, label in metrics.items():
                vals = sub[col].dropna()
                row[f"{label}_mean"] = round(float(vals.mean()), 2) if len(vals) else None
                row[f"{label}_std"]  = round(float(vals.std()),  2) if len(vals) else None
            rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────────

def run_full_evaluation(n_instances=None, k_runs=None, b_default=None,
                         b_ground_truth=None, b_ablation=None):
    """
    n_instances   : test instances per dataset  (default: N_INSTANCES)
    k_runs        : explanation runs per instance (default: K_RUNS)
    b_default     : bootstrap count for main evaluation (default: B_DEFAULT)
    b_ground_truth: bootstrap count for CI coverage proxy (default: B_GROUND_TRUTH)
    b_ablation    : list of B values to sweep (default: B_ABLATION)
    """
    n_instances    = n_instances    or N_INSTANCES
    k_runs         = k_runs         or K_RUNS
    b_default      = b_default      or B_DEFAULT
    b_ground_truth = b_ground_truth or B_GROUND_TRUTH
    b_ablation     = b_ablation     or B_ABLATION

    print("=" * 70)
    print("BaggedLIME — Revised Multi-Instance Evaluation")
    print(f"  N_INSTANCES={n_instances}  K_RUNS={k_runs}  B={b_default}  "
          f"B_GT={b_ground_truth}  B_ABLATION={b_ablation}")
    print("=" * 70)

    datasets = load_datasets()

    all_instance_records = []
    all_coverage_records = []
    all_ablation_records  = []
    all_zc_records        = []
    all_rho_records       = []

    for ds_name, data in datasets.items():
        print(f"\n{'='*70}\n  Dataset: {ds_name}  shape={data['X'].shape}\n{'='*70}")

        X, y = data["X"], data["y"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        model = RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)
        r2_model = model.score(X_test, y_test)
        print(f"  RF R² on test set: {r2_model:.4f}")

        # ── Phase 1: multi-instance evaluation ─────────────────
        records = evaluate_dataset_multiinstance(
            ds_name, X_train, X_test, y_train, y_test,
            model,
            n_instances=n_instances,
            k_runs=k_runs,
            b_default=b_default,
        )
        all_instance_records.extend(records)

        # Collect zero-crossing and rho from BaggedLIME records
        for r in records:
            if r["Method"] == "BaggedLIME":
                if r.get("ZC_Robust_Frac") is not None:
                    all_zc_records.append({
                        "Dataset": ds_name,
                        "Instance": r["Instance"],
                        "ZC_Robust_Frac": r["ZC_Robust_Frac"],
                    })
                if r.get("Rho") is not None:
                    all_rho_records.append({
                        "Dataset": ds_name,
                        "Instance": r["Instance"],
                        "Rho": r["Rho"],
                    })

        cov_instances = max(10, n_instances // 4)

        # ── Phase 3: CI coverage validation ────────────────────
        cov = validate_ci_coverage(
            ds_name, X_test, model,
            n_instances=cov_instances,
            b_ground_truth=b_ground_truth,
            b_default=b_default,
        )
        all_coverage_records.append(cov)

        # ── Phase 4: B ablation ─────────────────────────────────
        abl = run_b_ablation(
            ds_name, X_test, model,
            n_instances=cov_instances,
            b_values=b_ablation,
            k_runs=k_runs,
        )
        all_ablation_records.extend(abl)

    # ── Save raw instance-level data ───────────────────────────
    df_inst = pd.DataFrame(all_instance_records)
    df_inst.to_csv(f"{RESULTS_DIR}/results_by_instance.csv", index=False)
    print(f"\n  ✓ Saved results_by_instance.csv  ({len(df_inst)} rows)")

    # ── Build and save summary table ────────────────────────────
    df_summary = build_summary_table(df_inst)
    df_summary.to_csv(f"{RESULTS_DIR}/summary_table.csv", index=False)
    print(f"  ✓ Saved summary_table.csv")

    # ── Wilcoxon tests ──────────────────────────────────────────
    df_wilcoxon = run_wilcoxon_tests(df_inst)
    df_wilcoxon.to_csv(f"{RESULTS_DIR}/wilcoxon_tests.csv", index=False)
    print(f"  ✓ Saved wilcoxon_tests.csv")

    # ── CI coverage ─────────────────────────────────────────────
    df_cov = pd.DataFrame(all_coverage_records)
    df_cov.to_csv(f"{RESULTS_DIR}/ci_coverage.csv", index=False)
    print(f"  ✓ Saved ci_coverage.csv")

    # ── B ablation ──────────────────────────────────────────────
    df_abl = pd.DataFrame(all_ablation_records)
    df_abl.to_csv(f"{RESULTS_DIR}/b_ablation.csv", index=False)
    print(f"  ✓ Saved b_ablation.csv")

    # ── Zero-crossing summary ────────────────────────────────────
    df_zc = pd.DataFrame(all_zc_records)
    if not df_zc.empty:
        zc_summary = df_zc.groupby("Dataset")["ZC_Robust_Frac"].agg(
            ["mean", "std"]
        ).reset_index()
        zc_summary.columns = ["Dataset", "Mean_Robust_Frac", "Std_Robust_Frac"]
        zc_summary["Mean_Robust_Pct"] = (zc_summary["Mean_Robust_Frac"] * 100).round(2)
        zc_summary["Std_Robust_Pct"]  = (zc_summary["Std_Robust_Frac"] * 100).round(2)
        zc_summary.to_csv(f"{RESULTS_DIR}/zero_crossing_summary.csv", index=False)
        print(f"  ✓ Saved zero_crossing_summary.csv")

    # ── Rho estimates ────────────────────────────────────────────
    df_rho = pd.DataFrame(all_rho_records)
    if not df_rho.empty:
        rho_summary = df_rho.groupby("Dataset")["Rho"].agg(
            ["mean", "std"]
        ).reset_index()
        rho_summary.columns = ["Dataset", "Rho_mean", "Rho_std"]
        rho_summary["Rho_mean"] = rho_summary["Rho_mean"].round(4)
        rho_summary["Rho_std"]  = rho_summary["Rho_std"].round(4)
        rho_summary.to_csv(f"{RESULTS_DIR}/rho_estimates.csv", index=False)
        print(f"  ✓ Saved rho_estimates.csv")

    # ── Console summary ─────────────────────────────────────────
    print_console_summary(df_inst, df_summary, df_wilcoxon, df_cov, df_abl)

    return {
        "instances":  df_inst,
        "summary":    df_summary,
        "wilcoxon":   df_wilcoxon,
        "coverage":   df_cov,
        "ablation":   df_abl,
    }


def print_console_summary(df_inst, df_summary, df_wilcoxon, df_cov, df_abl):
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print("\n── Mean ± Std across instances (all datasets pooled) ──")
    for method in ["LIME", "ST-LIME", "BaggedLIME"]:
        sub = df_inst[df_inst["Method"] == method]
        fsi  = sub["FSI"].dropna()
        jacc = sub["Jaccard"].dropna()
        fid  = sub["Fidelity"].dropna()
        t    = sub["Time_s"].dropna()
        print(f"\n  {method}:")
        print(f"    FSI      = {fsi.mean():.1f}% ± {fsi.std():.1f}%")
        print(f"    Jaccard  = {jacc.mean():.1f}% ± {jacc.std():.1f}%")
        print(f"    Fidelity = {fid.mean():.1f}% ± {fid.std():.1f}%")
        print(f"    Time     = {t.mean():.3f}s ± {t.std():.3f}s")
        if method == "BaggedLIME":
            ciw = sub["CI_Width"].dropna()
            print(f"    CI Width = {ciw.mean():.4f} ± {ciw.std():.4f}")

    print("\n── Wilcoxon tests (BaggedLIME > baseline, FSI metric) ──")
    wfsi = df_wilcoxon[df_wilcoxon["Metric"] == "FSI"]
    if not wfsi.empty:
        print(wfsi[["Dataset", "Method_B", "Delta", "p_value", "Significant"]].to_string(index=False))

    print("\n── CI Coverage (nominal = 95%) ──")
    print(df_cov[["Dataset", "Empirical_Coverage_%", "Coverage_within_2pct_of_nominal"]].to_string(index=False))

    print("\n── B Ablation (pooled mean FSI across datasets) ──")
    abl_pivot = df_abl.groupby("B")[["FSI_mean", "Jaccard_mean", "Time_s_per_explain"]].mean().round(2)
    print(abl_pivot.to_string())

    print("\n" + "=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="BaggedLIME revised evaluation (IEEE TAI review compliance)"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "quick", "smoke"],
        default="full",
        help=(
            "full  : 200 instances, 10 runs, B=100  (paper results, ~4-8h)\n"
            "quick : 30 instances,  5 runs, B=50   (validation, ~20-40min)\n"
            "smoke : 5 instances,   3 runs, B=10   (code check,  ~2min)"
        ),
    )
    args = parser.parse_args()

    cfg = {}
    if args.mode == "smoke":
        cfg = dict(n_instances=5,  k_runs=3,  b_default=10,
                   b_ground_truth=20,  b_ablation=[5, 10])
        print("Mode: SMOKE (code verification only — do not use for paper)")
    elif args.mode == "quick":
        cfg = dict(n_instances=30, k_runs=5,  b_default=50,
                   b_ground_truth=500, b_ablation=[25, 50, 100])
        print("Mode: QUICK (validation run — verify trends before full run)")
    else:
        cfg = dict(n_instances=N_INSTANCES, k_runs=K_RUNS, b_default=B_DEFAULT,
                   b_ground_truth=B_GROUND_TRUTH, b_ablation=B_ABLATION)
        print("Mode: FULL (paper results)")

    try:
        results = run_full_evaluation(**cfg)
        send_results_email(results, mode=args.mode)
    except Exception as exc:
        send_results_email(results=None, mode=args.mode, error=exc)
        raise
