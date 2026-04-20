#!/usr/bin/env python3
"""
Q4 Neural Network — tehnika: Quantum Convolutional Neural Network (Cong-Choi-Lukin)
(čisto kvantno, bez klasičnog treniranja i bez hibrida).

Arhitektura:
  - Amplitude-enkodiranje ulaza: vektor izveden iz CELOG CSV-a (blok-frekvencije → L2-normalizovan).
  - Conv sloj: na svakom paru susednih qubit-a primenjuje dvokubitni Conv2(θ):
        RY(θa) ⊗ RY(θb), CX, RY(θc) ⊗ RY(θd), CX
    uglovi θ su deterministički izvedeni iz CSV statistike (freq-skalirano u [0, π]).
  - Pool sloj: CRY(φ) između parova (control q_{2i}, target q_{2i+1}); uglovi φ iz CSV-a.
  - Više slojeva L; na kraju: Statevector → Born → bias_39 → NEXT rastuća sedmorka ∈ {1..39}.

Sve deterministički: seed=39; svi uglovi dolaze iz CELOG CSV-a, bez randoma.
Deterministička grid-optimizacija (nq, L) po meri cos(bias_39, freq_csv).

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

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

# =========================
# Seed za reproduktivnost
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

# Grid za determ. optimizaciju (svi parametri se optimizuju):
GRID_NQ = (6, 7, 8)
GRID_LAYERS = (1, 2, 3)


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


# =========================
# Amplitude-encoding ulaza i deterministički uglovi
# =========================
def amplitude_input(H: np.ndarray, nq: int) -> np.ndarray:
    """
    Deterministički amplitude vektor dužine 2^nq iz CELOG CSV-a:
      - blok-srednja frekvencija po 2^nq blokova preko indeksa 1..39
      - nenegativno, L2-normalizovano.
    """
    dim = 2 ** nq
    f = freq_vector(H)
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


def deterministic_angles(H: np.ndarray, nq: int, layers: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Uglovi za Conv i Pool iz CELOG CSV-a — potpuno deterministički.
    Vraća:
      conv_angles[L][pair_idx][4]  — četiri ugla po paru (θa, θb, θc, θd) u [0, π]
      pool_angles[L][pair_idx]     — CRY ugao po paru                     u [0, π]
    """
    f = freq_vector(H)
    # Normalizacija u [0, 1]
    denom = max(float(f.max() - f.min()), 1e-12)
    fn = (f - f.min()) / denom

    # Izvedi dug niz uglova — deterministički, cikličan po (l, pair, slot)
    n_pairs = nq // 2 if (nq % 2 == 0) else (nq - 1) // 2
    if n_pairs < 1:
        n_pairs = 1
    conv_total = layers * n_pairs * 4
    pool_total = layers * n_pairs

    # Kombinujemo frekvencije sa kvadratom (deterministička „nelinearnost“)
    base = np.concatenate([fn, fn ** 2])
    base = base / max(float(base.max()), 1e-12)

    conv = np.array([base[i % base.size] for i in range(conv_total)], dtype=np.float64) * np.pi
    pool = np.array([base[(i + 7) % base.size] for i in range(pool_total)], dtype=np.float64) * np.pi

    conv_angles = conv.reshape(layers, n_pairs, 4)
    pool_angles = pool.reshape(layers, n_pairs)
    return conv_angles, pool_angles


# =========================
# Conv + Pool blokovi
# =========================
def conv2(qc: QuantumCircuit, q0: int, q1: int, theta: np.ndarray) -> None:
    qc.ry(float(theta[0]), q0)
    qc.ry(float(theta[1]), q1)
    qc.cx(q0, q1)
    qc.ry(float(theta[2]), q0)
    qc.ry(float(theta[3]), q1)
    qc.cx(q0, q1)


def pool2(qc: QuantumCircuit, q0: int, q1: int, phi: float) -> None:
    qc.cry(float(phi), q0, q1)


def build_qcnn(nq: int, layers: int, conv_angles: np.ndarray, pool_angles: np.ndarray,
               amp: np.ndarray) -> QuantumCircuit:
    qc = QuantumCircuit(nq)
    qc.initialize(amp.tolist(), range(nq))
    n_pairs = conv_angles.shape[1]
    for L in range(layers):
        # Conv: susedi (0,1), (2,3), ...
        for p in range(n_pairs):
            q0 = 2 * p
            q1 = 2 * p + 1
            if q1 < nq:
                conv2(qc, q0, q1, conv_angles[L, p])
        # Conv međusloj (neparni parovi (1,2), (3,4), ...) — deterministički, bez dodatnih uglova
        for p in range(n_pairs):
            q0 = 2 * p + 1
            q1 = 2 * p + 2
            if q1 < nq:
                conv2(qc, q0, q1, conv_angles[L, p])
        # Pool: CRY (q_{2p}, q_{2p+1})
        for p in range(n_pairs):
            q0 = 2 * p
            q1 = 2 * p + 1
            if q1 < nq:
                pool2(qc, q0, q1, float(pool_angles[L, p]))
    return qc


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


def qcnn_probs(H: np.ndarray, nq: int, layers: int) -> np.ndarray:
    amp = amplitude_input(H, nq)
    conv_a, pool_a = deterministic_angles(H, nq, layers)
    qc = build_qcnn(nq, layers, conv_a, pool_a, amp)
    sv = Statevector(qc)
    p = np.abs(sv.data) ** 2
    s = float(p.sum())
    return p / s if s > 0 else p


# =========================
# Determ. grid-optimizacija (nq, L) po meri cos(bias, freq_csv)
# =========================
def optimize_hparams(H: np.ndarray):
    f_csv = freq_vector(H)
    f_csv_n = f_csv / float(f_csv.sum() or 1.0)
    best = None
    for nq in GRID_NQ:
        for L in GRID_LAYERS:
            try:
                probs = qcnn_probs(H, nq, L)
                b = bias_39(probs)
                score = cosine(b, f_csv_n)
            except Exception:
                continue
            key = (score, -nq, -L)
            if best is None or key > best[0]:
                best = (key, dict(nq=nq, layers=L, score=score))
    return best[1] if best else None


def main() -> int:
    H = load_rows(CSV_PATH)
    if H.shape[0] < 1:
        print("premalo redova")
        return 1

    print("Q4 NN (QCNN / Cong-Choi-Lukin): CSV:", CSV_PATH)
    print("redova:", H.shape[0], "| seed:", SEED)

    best = optimize_hparams(H)
    if best is None:
        print("grid optimizacija nije uspela")
        return 2
    print(
        "BEST hparam:",
        "nq=", best["nq"],
        "| layers:", best["layers"],
        "| cos(bias, freq_csv):", round(float(best["score"]), 6),
    )

    probs = qcnn_probs(H, best["nq"], best["layers"])
    pred = pick_next_combination(probs)
    print("predikcija NEXT:", pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Q4 NN (QCNN / Cong-Choi-Lukin): CSV: /data/loto7hh_4600_k31.csv
redova: 4600 | seed: 39
BEST hparam: nq= 8 | layers: 2 | cos(bias, freq_csv): 0.864516
predikcija NEXT: (7, 11, 13, 15, 17, 27, 32)
"""




"""
Q4_NeuralNetwork_Convolutional.py — tehnika: QCNN (Cong-Choi-Lukin)

Učita CEO CSV. Iz blok-frekvencija napravi amplitude-enkodovan ulazni vektor (L2-normalizovan) dužine 2^nq i njime inicijalizuje kolo.
Primeni višeslojni QCNN:
Conv sloj: na svakom paru susednih qubit-a primenjuje dvokubitni Conv2(θ) = RY-RY-CX-RY-RY-CX, najpre parni parovi (0,1),(2,3)... pa neparni (1,2),(3,4)...; uglovi θ deterministički iz freq i freq².
Pool sloj: CRY(φ) između parova; uglovi iz CSV-a.
Ponovi L slojeva → Statevector → bias_39 → NEXT.
Deterministička grid-optimizacija (nq, L) po meri cos(bias, freq_csv).

Tehnike:
Strukturni kvantni ansatz iz Cong-Choi-Lukin rada: conv + pool hijerarhija.
Amplitude encoding iz CSV statistike (bez klasičnog treninga).
Deterministički izvedeni uglovi iz CSV-a (nema randoma, nema gradijenta).
Egzaktni Statevector.

Prednosti:
Arhitektura „pravog NN-a“ sa lokalnim vezama i hijerarhijskim „poolingom“.
Amplitude encoding = gust signal u ulazu (koristi čitavu blok-strukturu freq-a).
Dubina L kontroliše izražajnost kola.
Deterministički forward pass, reproduktivno.

Nedostaci:
Bez treniranja — uglovi su „simbolički“ izvedeni iz freq-a; nema garancije da je ansatz optimalan za zadatak.
Pool sloj nije pravi pool (bez merenja/reseta): implementacija zadržava sve qubit-e, pa je efektivno samo produženje kola.
Broj slojeva L je mali (grid 1..3), inače eksponencijalna cena.
Mera optimizacije i dalje cos prema frekvenciji — isti sistemski bias kao ranije.
qc.initialize na Statevector-u je u Qiskit-u „ne-unitarni“ početak (reset + priprema) — ispravno za simulaciju, ali praktično nije primenljivo na realnom hardveru bez midcircuit reseta.
mod-39 readout i dalje meša stanja.
"""
