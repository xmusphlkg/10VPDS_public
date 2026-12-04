#!/usr/bin/env bash
# End-to-end reproducibility pipeline for the Flagship 76-Year Critical Transitions Study (1950-2025)
# Workspace: /home/likangguo/10VPDS/critical_transitions/
set -euo pipefail

ROOT="/home/likangguo/10VPDS"
PY="${ROOT}/.venv/bin/python"
CT="${ROOT}/critical_transitions"

cd "${ROOT}"

echo "====================================================================="
echo " Flagship 76-Year Epidemic Critical Transitions Pipeline (1950-2025)"
echo "====================================================================="

# Ensure Section 3-4 spectroscopy prerequisite tables exist
if [[ ! -f "${ROOT}/spectroscopy/outputs/tables/spec4_phase_diagram_2d.csv" ]]; then
  echo "[Prereq] Generating integrated 2020-2025 stress-test & 2D phase-diagram tables..."
  bash "${ROOT}/spectroscopy/run_all.sh"
fi

echo "[1/17] Module 1: 76-Year Multi-Pathogen Dynamical Atlas & Morlet Wavelets..."
"${PY}" "${CT}/scripts/01_76yr_dynamical_atlas.py"

echo "[2/17] Module 2: Trailing-Window Temporal EWS, 500-Rep IAAFT Surrogates, Thinning Nulls & ROC/AUC..."
"${PY}" "${CT}/scripts/02_temporal_ews_and_roc.py"

echo "[3/17] Module 3: 46-Year Provincial Spatial EWS & 2020-2025 Stress-Test Synthesis..."
"${PY}" "${CT}/scripts/03_46yr_spatial_ews_and_shocks.py"

echo "[4/17] Module 4: First-Principles Unified Bifurcation Theory & 76-Year Simulations..."
"${PY}" "${CT}/scripts/04_unified_bifurcation_theory.py"

echo "[5/17] Module 5: 5-Axis Robustness Audit & 8-Gate Automated Verification..."
"${PY}" "${CT}/scripts/05_robustness_and_gatekeeper.py"

echo "[6/17] Module 6: Multi-Model Surveillance Benchmark & Prospective Fusion..."
"${PY}" "${CT}/scripts/06_multimodel_surveillance_fusion.py"

echo "[7/17] Module 7: Four-Model Structural Ensemble (M1-M4) & 2025-2035 Policy Hub..."
"${PY}" "${CT}/scripts/07_multimodel_mechanistic_ensemble.py"

echo "[8/17] Module 8: Temporal EWS Rigor Verification Suite (IAAFT, Zero-Look-Ahead, Block/Cluster/OOT)..."
"${PY}" "${CT}/scripts/08_temporal_rigor_verification.py"

echo "[9/17] Module 9: Spatial Synchrony, OxCGRT Hysteresis & Wavefront Rigor Verification..."
"${PY}" "${CT}/scripts/09_spatial_rigor_verification.py"

echo "[10/17] Module 10: Mechanistic Falsification Boundaries & 2025-2035 Policy Sensitivity..."
"${PY}" "${CT}/scripts/10_mechanistic_falsification_and_sensitivity.py"

echo "[11/17] Rendering Figure 1 (76-Year Dynamical Atlas & Wavelet Bifurcations)..."
Rscript "${CT}/scripts/plot_fig1_76yr_atlas.R"

echo "[12/17] Rendering Figure 2 (Asymmetric Temporal EWS, IAAFT Surrogates & ROC/AUC)..."
Rscript "${CT}/scripts/plot_fig2_temporal_ews_roc.R"

echo "[13/17] Rendering Figure 3 (46-Year Spatial EWS & Continental Stress Test)..."
Rscript "${CT}/scripts/plot_fig3_spatial_ews_stress_test.R"

echo "[14/17] Rendering Figure 4 (Unified Theory, 76-Year Paths & Elimination Window)..."
Rscript "${CT}/scripts/plot_fig4_unified_theory.R"

echo "[15/17] Rendering Figure 5 (Multi-Model Surveillance Fusion, M1-M4 Invariance & Policy Hub)..."
Rscript "${CT}/scripts/plot_fig5_multimodel_decision_hub.R"

echo "[16/17] Rendering Supplementary Figure 8 (Methodological Rigor & Falsification Suite)..."
Rscript "${CT}/supplementary/scripts/plot_si_fig8_rigor_verification.R"

echo "[17/17] Building Official Source_Data.xlsx (Figs 1a-5d) & Panel CSVs..."
"${PY}" "${CT}/nature_comms_submission/scripts/01_build_source_data.py"

echo "====================================================================="
echo " Pipeline Complete! Gatekeeper summary:"
cat "${CT}/outputs/tables/ct5_automated_gatekeeper.csv"
echo "====================================================================="
