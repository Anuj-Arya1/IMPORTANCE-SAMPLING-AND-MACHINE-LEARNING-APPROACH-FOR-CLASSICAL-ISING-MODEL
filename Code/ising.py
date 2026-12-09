"""
Part 1: Metropolis Monte Carlo for the 2D classical Ising model
================================================================
Follows Chapter 1 of A. Mukhopadhyay's MSc thesis (NISER, 2025):

    H = -J1 * sum_<ij> Si Sj  -  J2 * sum_<<ij>> Si Sj  -  h * sum_i Si

  * square lattice, L x L sites, periodic boundary conditions
  * <ij>   = nearest neighbours (up, down, left, right)
  * <<ij>> = next-nearest neighbours (the 4 diagonals)
  * single-spin-flip Metropolis update (Algorithm 1 of the thesis),
    tracking energy E and magnetisation M incrementally
  * observables: energy, magnetisation (Eq. 1.3), structure factor (Eq. 1.4)

Energy convention
-----------------
The thesis computes the energy by visiting every site and summing Si*Sj over
all of its 4 neighbours, so every bond is counted twice. That is why its
ground-state energy for a 100x100 lattice is -40000 (= -4 per site) and its
transition temperature is ~4.5 instead of the textbook 2.269.
`DOUBLE_COUNT = True` reproduces the thesis numbers; set it to False for the
standard convention (each bond counted once, Tc = 2.269 J/kB).

Requirements:  numpy, matplotlib, numba  (pip install numpy matplotlib numba)
numba is optional - without it the code still runs, just ~100x slower.
"""

import numpy as np
import matplotlib.pyplot as plt

DOUBLE_COUNT = True                      


# ----------------------------------------------------------------------------
# Lattice set-up
# ----------------------------------------------------------------------------
def make_lattice(L, p_up=0.75, seed=None):
    """L x L lattice of +1/-1 spins; each spin is +1 with probability p_up.
    p_up = 0.75 gives the m = +0.5 starting lattice used in the thesis."""
    rng = np.random.default_rng(seed)
    return np.where(rng.random((L, L)) < p_up, 1, -1).astype(np.int8)


# ----------------------------------------------------------------------------
# Energy and local field
# ----------------------------------------------------------------------------
def total_energy(state, J1=1.0, J2=0.0, h=0.0, double_count=DOUBLE_COUNT):
    """Hamiltonian (Eq. 1.2) with periodic boundaries, using np.roll."""
    s = state.astype(np.float64)
    nn = (np.roll(s, 1, 0) + np.roll(s, -1, 0) +
          np.roll(s, 1, 1) + np.roll(s, -1, 1))
    nnn = (np.roll(np.roll(s, 1, 0), 1, 1) + np.roll(np.roll(s, 1, 0), -1, 1) +
           np.roll(np.roll(s, -1, 0), 1, 1) + np.roll(np.roll(s, -1, 0), -1, 1))
    bond_sum = -J1 * np.sum(s * nn) - J2 * np.sum(s * nnn)
    if not double_count:
        bond_sum *= 0.5                   # every bond was counted twice
    return bond_sum - h * np.sum(s)


# @njit(cache=True)
def _delta_E(state, i, j, L, J1, J2, h, bond_factor):
    """Energy change if spin (i, j) is flipped."""
    ip, im = (i + 1) % L, (i - 1) % L
    jp, jm = (j + 1) % L, (j - 1) % L
    nn = state[ip, j] + state[im, j] + state[i, jp] + state[i, jm]
    nnn = state[ip, jp] + state[ip, jm] + state[im, jp] + state[im, jm]
    s = state[i, j]
    return 2.0 * s * (bond_factor * (J1 * nn + J2 * nnn) + h)


# ----------------------------------------------------------------------------
# Metropolis core  (Algorithm 1)
# ----------------------------------------------------------------------------
#@njit(cache=True)
def _metropolis_core(state, beta, n_steps, J1, J2, h, bond_factor,
                     E0, M0, record_every, seed):
    if seed >= 0:
        np.random.seed(seed)
    L = state.shape[0]
    n_rec = n_steps // record_every
    energies = np.empty(n_rec)
    mags = np.empty(n_rec)
    E, M = E0, M0
    k = 0
    for step in range(n_steps):
        i = np.random.randint(L)                  # pick a site uniformly
        j = np.random.randint(L)
        dE = _delta_E(state, i, j, L, J1, J2, h, bond_factor)
        # accept with probability min(1, exp(-beta*dE))   (Eq. 1.12)
        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
            M += -2 * state[i, j]                 # dM = -2 Si
            state[i, j] = -state[i, j]
            E += dE
        if (step + 1) % record_every == 0:
            energies[k] = E
            mags[k] = M
            k += 1
    return state, energies, mags


def metropolis(state, beta, n_steps, J1=1.0, J2=0.0, h=0.0,
               record_every=1, seed=-1, double_count=DOUBLE_COUNT):
    """
    Run n_steps single-spin Metropolis updates (one step = one attempted flip;
    L*L steps = one Monte Carlo sweep).

    Returns (state, energies, magnetisations). Magnetisation is per site (Eq. 1.3);
    energy is the total energy. A copy of `state` is made, the input is untouched.
    """
    state = state.copy()
    N = state.size
    bond_factor = 2.0 if double_count else 1.0
    E0 = total_energy(state, J1, J2, h, double_count)
    M0 = float(state.sum())
    state, E, M = _metropolis_core(state, float(beta), int(n_steps),
                                   float(J1), float(J2), float(h), bond_factor,
                                   E0, M0, int(record_every), int(seed))
    return state, E, M / N


# ----------------------------------------------------------------------------
# Observables
# ----------------------------------------------------------------------------
def magnetization(state):
    """m = (1/N) sum_i Si   (Eq. 1.3)"""
    return state.mean()


def structure_factor(state):
    """S(q) = |sum_r S(r) exp(-i q.r)|^2 / N^2 on the full grid of lattice q's.
    Normalised so a perfect ordered state gives S = 1 at its ordering vector.
    Returned array is fftshift-ed: q = (0,0) at the centre, (pi,pi) at [0,0]."""
    N = state.size
    Sq = np.abs(np.fft.fft2(state.astype(np.float64))) ** 2 / N**2
    return np.fft.fftshift(Sq)


def S_q(state, qx, qy):
    """Structure factor at one wavevector, e.g. S_q(s, np.pi, np.pi) for the
    antiferromagnetic (Neel) order, S_q(s, 0, 0) = m^2 for ferromagnetic order."""
    L = state.shape[0]
    x, y = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    amp = np.sum(state * np.exp(-1j * (qx * x + qy * y)))
    return np.abs(amp) ** 2 / state.size**2


# ----------------------------------------------------------------------------
# Helper for the next part (ML training data): one equilibrated lattice
# ----------------------------------------------------------------------------
def generate_sample(L, T, J1=1.0, J2=0.0, h=0.0, p_up=None, n_sweeps=200,
                    seed=None):
    """Final lattice after n_sweeps Monte Carlo sweeps at temperature T.
    If p_up is None it is drawn from U(0, 1), as in Section 5.2 of the thesis."""
    rng = np.random.default_rng(seed)
    if p_up is None:
        p_up = rng.random()
    s0 = make_lattice(L, p_up, seed=rng.integers(1 << 31))
    s, _, _ = metropolis(s0, 1.0 / T, n_sweeps * L * L, J1, J2, h,
                         record_every=L * L, seed=int(rng.integers(1 << 31)))
    return s


# ----------------------------------------------------------------------------
# Figures from Chapter 1
# ----------------------------------------------------------------------------
def plot_fig_1_5(L=100, n_steps=100_000, out="fig_1_5_metropolis_runs.png"):
    """Initial lattice / final lattice / E(t) / m(t) for 4 (beta, J) cases."""
    cases = [(5.0, -1.0), (5.0, 1.0), (0.1, -1.0), (0.1, 1.0)]
    s0 = make_lattice(L, 0.75, seed=0)
    fig, ax = plt.subplots(4, 4, figsize=(16, 15))
    for r, (beta, J) in enumerate(cases):
        s, E, m = metropolis(s0, beta, n_steps, J1=J, record_every=100, seed=r)
        steps = np.arange(1, len(E) + 1) * 100
        ax[r, 0].imshow(s0, cmap="coolwarm", vmin=-1, vmax=1)
        ax[r, 0].set_title("Initial lattice")
        ax[r, 1].imshow(s, cmap="coolwarm", vmin=-1, vmax=1)
        ax[r, 1].set_title("Final lattice")
        ax[r, 2].plot(steps, E)
        ax[r, 2].set(title="Change in energy", xlabel="Monte Carlo step",
                     ylabel="Energy")
        ax[r, 3].plot(steps, m)
        ax[r, 3].set(title="Change in magnetisation", xlabel="Monte Carlo step",
                     ylabel="Magnetisation")
        fig.text(0.5, 0.985 - r * 0.245,
                 f"L={L}, beta={beta}, J={J:+.0f}, steps={n_steps:.0e}",
                 ha="center", fontsize=12, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=3)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


def magnetization_vs_T(L, temps, J1=1.0, J2=0.0, h=0.0, n_equil=500,
                       n_measure=1000, seed=0):
    """<|m|> vs T. Uses the previous temperature's final state as the start
    (annealing from low T), then n_equil sweeps to equilibrate and averages
    |m| over n_measure sweeps."""
    N = L * L
    state = make_lattice(L, 1.0, seed=seed)       # start ordered at low T
    out = []
    for k, T in enumerate(temps):
        beta = 1.0 / T
        state, _, _ = metropolis(state, beta, n_equil * N, J1, J2, h,
                                 record_every=N, seed=seed + 2 * k)
        state, _, m = metropolis(state, beta, n_measure * N, J1, J2, h,
                                 record_every=N, seed=seed + 2 * k + 1)
        out.append(np.mean(np.abs(m)))
    return np.array(out)


def plot_fig_1_4(sizes=(16, 32, 64), out="fig_1_4_magnetisation_vs_T.png"):
    temps = np.linspace(0.5, 10, 40)
    plt.figure(figsize=(7, 5))
    for L in sizes:
        m = magnetization_vs_T(L, temps)
        plt.plot(temps, m, "o-", ms=4, label=f"L={L}")
        print(f"  L={L} done")
    Tc = 2 / np.log(1 + np.sqrt(2)) * (2 if DOUBLE_COUNT else 1)
    plt.axvline(Tc, ls="--", c="gray", label=f"Onsager Tc = {Tc:.2f}")
    plt.xlabel(r"$k_BT/|J|$")
    plt.ylabel(r"$\langle |m| \rangle$")
    plt.title("2D Ising ferromagnet (J = +1, h = 0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    print("saved", out)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # 1) sanity check: incrementally tracked energy == recomputed energy
    s0 = make_lattice(20, 0.75, seed=1)
    for J1, J2, h in [(1, 0, 0), (-1, -0.3, 0), (1, 0, 0.5)]:
        s, E, m = metropolis(s0, 0.7, 50_000, J1, J2, h, record_every=50_000,
                             seed=3)
        assert np.isclose(E[-1], total_energy(s, J1, J2, h)), "energy mismatch"
        assert np.isclose(m[-1], magnetization(s)), "magnetisation mismatch"
    print("energy / magnetisation bookkeeping OK")

    # 2) ground-state check (thesis: -40000 for 100x100, all spins up, J=1)
    print("E(all up, 100x100, J=1) =", total_energy(np.ones((100, 100)), 1.0))

    # 3) figures from Chapter 1
    plot_fig_1_5()
    plot_fig_1_4()

    # 4) structure factor of a low-T antiferromagnet: peak at (pi, pi)
    s = generate_sample(32, T=1.0, J1=-1.0, p_up=0.75, n_sweeps=500, seed=7)
    print("AFM  L=32, T=1: m =", round(magnetization(s), 3),
          " S(pi,pi) =", round(S_q(s, np.pi, np.pi), 3))
