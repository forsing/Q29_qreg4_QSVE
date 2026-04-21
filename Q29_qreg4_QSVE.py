#!/usr/bin/env python3
"""
Q29 Kvantna regresija (4/5) — tehnika: QSVE (Quantum Singular Value Estimation)
Tikhonov-regularizovana pseudo-inverzija A⁺·b za NE-HERMITSKU matricu A.
(čisto kvantno: Hermitska dilacija + QPE + ancilla-kontrolisana regularizovana
SVD-filtracija + post-selekcija, BEZ klasične SVD regresije, bez hibrida).

Koncept:
  Regresija preko SVD:
        A = U Σ V†,   A⁺ = V diag(1/σ_i) U†,   w = A⁺·b   (min-norm least squares).
  Tikhonov regularizacija: f(σ) = σ / (σ² + α²) — prigušuje male σ (šum).

  Za NE-HERMITSKU A (generalno pravougaonu ili nesimetričnu) klasični QPE ne radi
  direktno. QSVE rešava to preko HERMITSKE DILACIJE:
        Ĥ = [[ 0 , A ],
             [ A†, 0 ]]   — uvek Hermitska, eigenvalue-i su ±σ_i od A.
  QPE na Ĥ daje signed eigenvalue ±σ_i, iz čega regularizujemo amplitude singular-
  nih modova pa se kroz dilaciju projekcija na "V-blok" dobija A⁺·b.

Izvođenje (pokazivanje zašto radi):
  |0⟩_flag ⊗ |b⟩ = (1/√2) Σ_i ⟨u_i|b⟩ (|+σ_i⟩ + |−σ_i⟩)
  gde |±σ_i⟩ = (|0⟩|u_i⟩ ± |1⟩|v_i⟩) / √2 su eigenvectori Ĥ sa eigenvalue ±σ_i.
  QPE zakodira ±σ_i u phase registar. Ancilla rotacija Ry(2·arcsin(C·f(λ_j)))
  sa f(λ) = λ/(λ² + α²) je NEPARNA u λ: f(−σ) = −f(σ) (ključno — menja znak).
  Post-selekcijom anc=1 dobija se (zbog neparnosti f):
        (1/√2) Σ_i ⟨u_i|b⟩ f(σ_i) (|+σ_i⟩ − |−σ_i⟩) = Σ_i ⟨u_i|b⟩ f(σ_i) |1⟩|v_i⟩
  → post-selekcija flag=1 projektuje na V-blok → b-registar drži w = A⁺_Tik · b.

Matrica A (NE-HERMITSKA, iz CELOG CSV-a):
  A[i,j] = broj uzastopnih redova (r, r+1) takvih da i∈row_r i j∈row_{r+1}
  (asimetrična tranziciona matrica — "koji broj sledi koji broj" po redosledu izvlačenja).
  N_MAX×N_MAX → pooling u dim × dim (dim = 2^nq_b) preko blok-agregacije.
  Skaliranje: σ_max(A) ≤ 0.5 (spektralna norma) pa su eigenvalue-i Ĥ u [−0.5, 0.5].

Razlika u odnosu na Q26 (HHL) i Q27 (QPE):
  Q26 (HHL):       A Hermitska (simetrična ko-okurencija), rotacija ∝ 1/λ     → A⁻¹·b.
  Q27 (QPE reg):   A Hermitska, rotacija ∝ λ^β                                → A^β·b.
  Q29 (QSVE):      A NE-Hermitska (tranziciona), Ĥ dilacija, signed eigenvalue-i ±σ,
                   rotacija ∝ σ/(σ²+α²) (Tikhonov-neparna u λ)                → A⁺·b.
  Fundamentalno drugi matematički objekat — SVD vs eigendecomposition; Tikhonov
  regularizacija vs direktno 1/λ ili λ^β.

Sve deterministički: seed=39; A, b iz CELOG CSV-a (pravilo 10).
Deterministička grid-optimizacija (nq_b, n_phase, alpha_tik) po cos(bias_39, freq_csv).

Okruženje: Python 3.11.13, qiskit 1.4.4, qiskit-machine-learning 0.8.3, macOS M1 (vidi README.md).
"""

from __future__ import annotations

import csv
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation, QFT, UnitaryGate
from qiskit.quantum_info import Statevector

# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass

# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4600_k31.csv")
N_NUMBERS = 7
N_MAX = 39

NQ_B = 4
GRID_PHASE = (4, 5)
GRID_ALPHA_TIK = (0.05, 0.1, 0.2)


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def freq_vector(H: np.ndarray) -> np.ndarray:
    c = np.zeros(N_MAX, dtype=np.float64)
    for v in H.ravel():
        if 1 <= v <= N_MAX:
            c[int(v) - 1] += 1.0
    return c


def amp_from_freq(f: np.ndarray, nq: int) -> np.ndarray:
    dim = 2 ** nq
    edges = np.linspace(0, N_MAX, dim + 1, dtype=int)
    amp = np.array(
        [float(f[edges[i] : edges[i + 1]].mean()) if edges[i + 1] > edges[i] else 0.0 for i in range(dim)],
        dtype=np.float64,
    )
    amp = np.maximum(amp, 0.0)
    n2 = float(np.linalg.norm(amp))
    if n2 < 1e-18:
        amp = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
    else:
        amp = amp / n2
    return amp


# =========================
# NE-HERMITSKA matrica A — tranziciona (row_r → row_{r+1}) iz CELOG CSV-a
# =========================
def transition_matrix_nmax(H: np.ndarray) -> np.ndarray:
    A = np.zeros((N_MAX, N_MAX), dtype=np.float64)
    for r in range(H.shape[0] - 1):
        row_r = H[r]
        row_r1 = H[r + 1]
        for i in row_r:
            if not (1 <= i <= N_MAX):
                continue
            for j in row_r1:
                if not (1 <= j <= N_MAX):
                    continue
                A[int(i) - 1, int(j) - 1] += 1.0
    return A


def pool_matrix(A_nm: np.ndarray, dim: int) -> np.ndarray:
    edges = np.linspace(0, N_MAX, dim + 1, dtype=int)
    A_out = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        i0, i1 = int(edges[i]), int(edges[i + 1])
        if i1 <= i0:
            continue
        for j in range(dim):
            j0, j1 = int(edges[j]), int(edges[j + 1])
            if j1 <= j0:
                continue
            A_out[i, j] = float(A_nm[i0:i1, j0:j1].mean())
    return A_out


def build_matrix_A(H: np.ndarray, nq: int) -> Tuple[np.ndarray, float]:
    dim = 2 ** nq
    A_nm = transition_matrix_nmax(H)
    A = pool_matrix(A_nm, dim)
    sigma_max = float(np.linalg.norm(A, ord=2))
    scale = sigma_max * 2.0 if sigma_max > 1e-18 else 1.0
    A_scaled = A / scale
    return A_scaled, scale


def dilate(A: np.ndarray) -> np.ndarray:
    dim = A.shape[0]
    Hd = np.zeros((2 * dim, 2 * dim), dtype=np.complex128)
    Hd[:dim, dim:] = A
    Hd[dim:, :dim] = A.conj().T
    return Hd


def matrix_exp_hermitian(H: np.ndarray, t: float) -> np.ndarray:
    eigs, V = np.linalg.eigh(H)
    diag_exp = np.exp(1j * eigs * t)
    U = V @ np.diag(diag_exp) @ V.conj().T
    return U


# =========================
# QSVE kolo:
#   Registri: flag (1), b (nq_b), phase (n_phase), anc (1). Ukupno 2 + nq_b + n_phase.
#   U = e^{iĤt} deluje na (flag, b) = (nq_b + 1) qubit-a.
#   Signed eigenvalue dekodiranje iz QPE izlaza j:
#     j ∈ [0, 2^(n_phase-1)):      λ_j = (j / 2^n_phase) · (2π/t)  ≥ 0
#     j ∈ [2^(n_phase-1), 2^n_phase): λ_j = ((j − 2^n_phase) / 2^n_phase) · (2π/t) < 0
#   Tikhonov regularizacija (neparna u λ): f(λ) = λ / (λ² + α²).
# =========================
def build_qsve_circuit(
    A_scaled: np.ndarray,
    b_amp: np.ndarray,
    n_b: int,
    n_phase: int,
    alpha_tik: float,
) -> Tuple[QuantumCircuit, float, float]:
    flag = QuantumRegister(1, name="f")
    b_reg = QuantumRegister(n_b, name="b")
    ph_reg = QuantumRegister(n_phase, name="p")
    anc = QuantumRegister(1, name="a")
    qc = QuantumCircuit(flag, b_reg, ph_reg, anc)

    qc.append(StatePreparation(b_amp.tolist()), b_reg)

    H_dil = dilate(A_scaled)
    eigs_dil = np.linalg.eigvalsh(H_dil)
    max_abs_eig = float(np.max(np.abs(eigs_dil)))
    if max_abs_eig < 1e-18:
        max_abs_eig = 1.0
    t = float(np.pi / max_abs_eig) * 0.95

    qc.h(ph_reg)
    for k in range(n_phase):
        U_pow = matrix_exp_hermitian(H_dil, t * (2 ** k))
        U_gate = UnitaryGate(U_pow, label=f"U^{2**k}")
        cU = U_gate.control(1)
        qc.append(cU, [ph_reg[k]] + list(flag) + list(b_reg))
    qc.append(QFT(n_phase, inverse=True, do_swaps=True), ph_reg)

    dim_ph = 2 ** n_phase
    lambda_signed = np.zeros(dim_ph, dtype=np.float64)
    for j in range(dim_ph):
        if j < dim_ph // 2:
            lambda_signed[j] = (float(j) / float(dim_ph)) * (2.0 * np.pi / t)
        else:
            lambda_signed[j] = (float(j - dim_ph) / float(dim_ph)) * (2.0 * np.pi / t)

    alpha2 = float(alpha_tik) ** 2
    f_vals = np.where(
        np.abs(lambda_signed) > 1e-18,
        lambda_signed / (lambda_signed ** 2 + alpha2),
        0.0,
    )
    max_abs_f = float(np.max(np.abs(f_vals)))
    C = (0.95 / max_abs_f) if max_abs_f > 1e-18 else 1.0

    for j in range(dim_ph):
        f_j = float(f_vals[j])
        if abs(f_j) < 1e-18:
            continue
        ratio = float(C * f_j)
        if ratio > 1.0:
            ratio = 1.0
        if ratio < -1.0:
            ratio = -1.0
        theta_j = 2.0 * float(np.arcsin(ratio))
        if abs(theta_j) < 1e-14:
            continue
        ry_sub = QuantumCircuit(1, name=f"Ry_{j}")
        ry_sub.ry(theta_j, 0)
        ry_gate = ry_sub.to_gate(label=f"Ry_{j}")
        cry = ry_gate.control(num_ctrl_qubits=n_phase, ctrl_state=j)
        qc.append(cry, list(ph_reg) + [anc[0]])

    qc.append(QFT(n_phase, inverse=False, do_swaps=True), ph_reg)
    for k in reversed(range(n_phase)):
        U_pow_inv = matrix_exp_hermitian(H_dil, -t * (2 ** k))
        U_gate_inv = UnitaryGate(U_pow_inv, label=f"U^-{2**k}")
        cU_inv = U_gate_inv.control(1)
        qc.append(cU_inv, [ph_reg[k]] + list(flag) + list(b_reg))
    qc.h(ph_reg)

    return qc, float(C), float(t)


def qsve_state_probs(
    H: np.ndarray, n_b: int, n_phase: int, alpha_tik: float
) -> Tuple[np.ndarray, float, float]:
    A_scaled, _scale = build_matrix_A(H, n_b)
    b_amp = amp_from_freq(freq_vector(H), n_b)
    qc, C, _t = build_qsve_circuit(A_scaled, b_amp, n_b, n_phase, alpha_tik)

    sv = Statevector(qc)
    p = np.abs(sv.data) ** 2

    dim_flag = 2
    dim_b = 2 ** n_b
    dim_ph = 2 ** n_phase
    dim_anc = 2
    # Qiskit little-endian: qubit 0 = flag (LSB), zatim b, zatim ph, zatim anc (MSB).
    # Reshape (MSB → LSB): (anc, ph, b, flag).
    mat = p.reshape(dim_anc, dim_ph, dim_b, dim_flag)
    p_b = mat[1, 0, :, 1]
    p_post = float(p_b.sum())
    if p_post < 1e-18:
        return np.zeros(dim_b, dtype=np.float64), 0.0, C
    return p_b / p_post, p_post, C


# =========================
# Readout
# =========================
def bias_39(probs: np.ndarray, n_max: int = N_MAX) -> np.ndarray:
    b = np.zeros(n_max, dtype=np.float64)
    for idx, p in enumerate(probs):
        b[idx % n_max] += float(p)
    s = float(b.sum())
    return b / s if s > 0 else b


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pick_next_combination(probs: np.ndarray, k: int = N_NUMBERS, n_max: int = N_MAX) -> Tuple[int, ...]:
    b = bias_39(probs, n_max)
    order = np.argsort(-b, kind="stable")
    return tuple(sorted(int(o + 1) for o in order[:k]))


# =========================
# Determ. grid-optimizacija (n_phase, alpha_tik)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    s_tot = float(f_csv.sum())
    f_csv_n = f_csv / s_tot if s_tot > 0 else np.ones(N_MAX) / N_MAX
    best = None
    for n_phase in GRID_PHASE:
        for alpha_tik in GRID_ALPHA_TIK:
            try:
                p_b, p_post, C = qsve_state_probs(
                    H, NQ_B, int(n_phase), float(alpha_tik)
                )
                bi = bias_39(p_b)
                score = cosine(bi, f_csv_n)
            except Exception:
                continue
            key = (score, int(n_phase), -float(alpha_tik))
            if best is None or key > best[0]:
                best = (
                    key,
                    dict(
                        n_phase=int(n_phase),
                        alpha_tik=float(alpha_tik),
                        score=float(score),
                        p_post=float(p_post),
                        C=float(C),
                    ),
                )
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 2:
        print("premalo redova")
        return 1

    print("Q29 Kvantna regresija (4/5) — QSVE Tikhonov pseudo-inverz (A⁺·b): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED, "| nq_b:", NQ_B)

    A_scaled, scale = build_matrix_A(H, NQ_B)
    sv_classical = np.linalg.svd(A_scaled, compute_uv=False)
    print("--- A (ne-Hermitska, skalirana) singularne vrednosti (top 6) ---")
    top = np.sort(sv_classical)[::-1][:6]
    print("  σ_top6 =", np.round(top, 6).tolist(), " σ_max =", round(float(sv_classical.max()), 6))
    print("  scale (σ_max originalne A) =", round(float(scale), 4))

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2
    print(
        "BEST hparam:",
        "n_phase=", best["n_phase"],
        "| α_tik (Tikhonov):", best["alpha_tik"],
        "| C (skaler):", round(float(best["C"]), 6),
        "| P(anc=1 ∧ flag=1 ∧ ph=0):", round(float(best["p_post"]), 6),
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    print("--- demonstracija efekta α_tik (manja α = manja regularizacija = osetljivije na male σ) ---")
    for alpha_demo in GRID_ALPHA_TIK:
        p_d, p_post_d, _C = qsve_state_probs(H, NQ_B, int(best["n_phase"]), float(alpha_demo))
        pred_d = pick_next_combination(p_d)
        f_csv = freq_vector(H)
        s_tot = float(f_csv.sum())
        f_csv_n = f_csv / s_tot if s_tot > 0 else np.ones(N_MAX) / N_MAX
        cos_d = cosine(bias_39(p_d), f_csv_n)
        print(f"  α_tik={alpha_demo:.3f}  P(post)={p_post_d:.6f}  cos={cos_d:.6f}  NEXT={pred_d}")

    p_b, _p_post, _C = qsve_state_probs(
        H, NQ_B, int(best["n_phase"]), float(best["alpha_tik"])
    )
    pred = pick_next_combination(p_b)
    print("--- glavna predikcija (QSVE Tikhonov pseudo-inverz A⁺·b) ---")
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q29 Kvantna regresija (4/5) — QSVE Tikhonov pseudo-inverz (A⁺·b): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39 | nq_b: 4
--- A (ne-Hermitska, skalirana) singularne vrednosti (top 6) ---
  σ_top6 = [0.5, 0.006519, 0.005616, 0.004803, 0.004687, 0.004289]  σ_max = 0.5
  scale (σ_max originalne A) = 4729.2945
BEST hparam: n_phase= 5 | α_tik (Tikhonov): 0.2 | C (skaler): 0.380033 | P(anc=1 ∧ flag=1 ∧ ph=0): 0.077729 | cos(bias, freq_csv): 0.638088
--- demonstracija efekta α_tik (manja α = manja regularizacija = osetljivije na male σ) ---
  α_tik=0.050  P(post)=0.007001  cos=0.637275  NEXT=(2, 5, 7, 8, 10, 13, 15)
  α_tik=0.100  P(post)=0.024421  cos=0.637982  NEXT=(2, 5, 7, 8, 10, 13, 15)
  α_tik=0.200  P(post)=0.077729  cos=0.638088  NEXT=(2, 5, 7, 8, 10, 13, 15)
--- glavna predikcija (QSVE Tikhonov pseudo-inverz A⁺·b) ---
predikcija NEXT: (2, 5, 7, 8, 10, 13, 15)
"""



"""
Q29_qreg4_QSVE.py — tehnika: QSVE Tikhonov-regularizovana pseudo-inverzija (A⁺·b)
za NE-HERMITSKU matricu A.

Koncept:
Kvantna singular-value estimacija preko HERMITSKE DILACIJE Ĥ = [[0,A],[A†,0]].
Eigenvalue-i Ĥ su signed ±σ_i od A. QPE ekstraktuje ±σ, ancilla rotacija sa
NEPARNOM funkcijom f(λ) = λ/(λ²+α²) — kroz suptilnu kombinaciju +σ i −σ članova
ostvaruje Tikhonov-regularizovani pseudo-inverz A⁺·b u V-bloku dilacije.

Kolo (2 + nq_b + n_phase qubit-a):
  StatePreparation(b_amp) na b (flag ostaje |0⟩, init = |0⟩|b⟩ = U-blok).
  QPE za U = e^{iĤt}:
    H^⊗n_phase,
    for k: ctrl(ph_reg[k]) na (flag, b) — UnitaryGate(U^{2^k}),
    inverzna QFT.
  Za svaki j ∈ 0..2^n_phase-1:
    λ_j = signed eigenvalue (videti gore u koncept-blok-u),
    θ_j = 2·arcsin(C · λ_j / (λ_j² + α²)),
    Ry(θ_j) na anc, ctrl_state=j nad ph_reg.
  Inverzna QPE (QFT, inv ctrl-U, H^⊗n_phase).
Readout:
  Post-select anc=1, flag=1, ph=0 → b-registar drži A⁺·b → bias_39 → TOP-7.

Matrica A:
  A[i,j] = broj uzastopnih redova (r, r+1) gde i∈row_r, j∈row_{r+1}, 1≤i,j≤39.
  N_MAXx§N_MAX pulovano u 2^nq_b x 2^nq_b (mean po bloku), skalirano da σ_max=0.5.

Razlika od Q26 (HHL) i Q27 (QPE regresija):
  Q26: A Hermitska, f(λ)=1/λ.   (INVERZIJA eigenvalue-a)
  Q27: A Hermitska, f(λ)=λ^β.   (EMPHASIS eigenvalue-a)
  Q29: A NE-Hermitska, Ĥ dilacija, f(λ)=λ/(λ²+α²) NEPARNA. (SVD-Tikhonov pseudo-inverz)
  Fundamentalno drugi matematički objekat — SVD ≠ eigendecomposition. Tikhonov
  regularizacija omogućava stabilan inverz za sisteme sa malim σ (šum).

Tehnike:
Hermitska dilacija [[0,A],[A†,0]] za SVE na ne-Hermitskoj matrici.
QPE sa signed eigenvalue-ima (j ≥ 2^(n_phase-1) → negativan λ).
Neparna f(λ) = λ/(λ²+α²) — eksploatiše interferenciju +σ i −σ komponenti u dilaciji.
Trostruka post-selekcija (anc=1 ∧ flag=1 ∧ phase=0) za V-blok projekciju.
Klasični SVD/eigendecomposition samo za KOMPILACIJU e^{iĤt} gate-a (standardni QPE pristup).
Deterministička grid-optimizacija (n_phase, α_tik).

Prednosti:
Obrada NE-Hermitskih matrica (A transicija row_r → row_{r+1} je prirodno asimetrična).
Tikhonov regularizacija — stabilan pseudo-inverz, nema eksplozije za σ→0.
Čisto kvantno: dilacija + QPE + ancilla-rotacija + post-selekcija su unitarne/projekcione operacije.
Ceo CSV (pravilo 10): A i b iz CELOG CSV-a.

Nedostaci:
Dilacija udvostručuje dim H-prostora (extra flag qubit).
Trostruka post-selekcija — P(success) niska za oštre filtere (mala α_tik).
2^n_phase multi-ctrl Ry ops (do 32 za n_phase=5).
mod-39 readout meša blokove (dim 2^nq_b ≠ 39) — inherentno za sve QPE-bazirane.
"""



"""
QSVE regresija (Quantum Singular Value Estimation) 
Block-encoding CSV-feature matrice A, pa QSVE procenjuje singularne vrednosti σ_i. 
Regresiono predviđanje preko pseudo-inverse u singularnom spektru (A⁺ = V·Σ⁺·U†), primenjeno na target vektor. 
Distinktno od HHL po tome što hvata i ne-kvadratne matrice.

Quantum Singular Value Estimation sa Tikhonov-regularizovanim pseudo-inverzom A⁺·b za NE-Hermitsku matricu (tranziciona matrica row_r → row_{r+1}). 
Ključ je Hermitska dilacija Ĥ=[[0,A],[A†,0]] (eigenvalue-i = ±σ_i), QPE sa signed eigenvalue-ima, neparna rotaciona funkcija f(λ)=λ/(λ²+α²), i trostruka post-selekcija (anc=1 ∧ flag=1 ∧ phase=0) za V-blok projekciju.
"""
