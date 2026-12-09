"""
Part 2: Conditional Bernoulli diffusion model for the 2D Ising model
====================================================================
Follows Chapters 4-5 of A. Mukhopadhyay's MSc thesis (NISER, 2025).

Pipeline
  1. make_dataset()  - equilibrated lattices from Metropolis (Part 1, ising.py)
  2. forward noise   - flip each spin with probability (1 - abar_t)/2
  3. IsingDenoiser   - tiny physics-shaped network (99 parameters) that
                       predicts which spins were flipped by the noise
  4. train()         - binary cross-entropy on the flip map, Adam optimiser
  5. sample()        - start from random spins, denoise t = 10 -> 1
  6. evaluate()      - ML vs Monte Carlo: <|m|> and S(pi,pi) vs temperature

One model is trained per Hamiltonian (fixed J1, J2, h); the model is
conditioned on the temperature T, as in Section 5.2 of the thesis.

Two changes from the thesis, both explained where they occur:
  * the network gets a global 'order' input (IsingDenoiser docstring);
    without it the thesis architecture only makes disordered lattices
  * the reverse step averages over y0 = 0/1 exactly (BernoulliSchedule.posterior)
    instead of the BerDiff plug-in formula, which leaves noise un-removed

Running `python ising_diffusion.py` takes ~5 minutes on a laptop CPU and makes:
  fig_5_1a_ferro.png, fig_5_1b_antiferro.png, fig_ablation.png,
  samples_ferro.png, samples_antiferro.png, loss_ferro.png

Requirements: numpy, matplotlib, numba, torch   (CPU only is fine)
Put this file in the same folder as ising.py (Part 1).
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

from ising import generate_sample, magnetization, S_q

# ----------------------------------------------------------------------------
# Settings (change here)
# ----------------------------------------------------------------------------
L = 16                    # lattice size used for training and sampling
T_MIN, T_MAX = 2.0, 7.0   # training temperature range (thesis: 2 < T < 7)
N_STEPS = 10              # diffusion time steps (thesis: 10)
BETA_START, BETA_END = 0.01, 0.4   # linear noise schedule (thesis)


# ----------------------------------------------------------------------------
# 1. Dataset from Metropolis
# ----------------------------------------------------------------------------
def make_dataset(n_samples, J1=1.0, J2=0.0, h=0.0, L=L, n_sweeps=300,
                 seed=0, path=None):
    """Generate n_samples equilibrated lattices at T ~ U(T_MIN, T_MAX).
    Each run starts from a random fraction p ~ U(0,1) of up spins (Sec. 5.2).
    Saved to / loaded from `path` (.npz) so you only generate once."""
    if path is not None:
        try:
            d = np.load(path)
            if len(d["T"]) >= n_samples:
                print(f"loaded {path}")
                return d["spins"][:n_samples], d["T"][:n_samples]
        except FileNotFoundError:
            pass
    rng = np.random.default_rng(seed)
    T = rng.uniform(T_MIN, T_MAX, n_samples)
    spins = np.empty((n_samples, L, L), dtype=np.int8)
    t0 = time.time()
    for k in range(n_samples):
        spins[k] = generate_sample(L, T[k], J1, J2, h, n_sweeps=n_sweeps,
                                   seed=int(rng.integers(1 << 31)))
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{n_samples} lattices  ({time.time() - t0:.0f} s)")
    if path is not None:
        np.savez_compressed(path, spins=spins, T=T)
        print(f"saved {path}")
    return spins, T


# ----------------------------------------------------------------------------
# 2. Bernoulli noise schedule and forward process
# ----------------------------------------------------------------------------
class BernoulliSchedule:
    """Spins are stored as y in {0,1} (y = (S+1)/2) for the diffusion maths.
    q(y_t | y_{t-1}) = B( (1-beta_t) y_{t-1} + beta_t/2 )
    q(y_t | y_0)     = B( abar_t y_0 + (1-abar_t)/2 )
    i.e. each spin is flipped with probability (1 - abar_t)/2   (Eq. 4.3)."""

    def __init__(self, n_steps=N_STEPS, beta_start=BETA_START,
                 beta_end=BETA_END):
        self.n_steps = n_steps
        beta = torch.linspace(beta_start, beta_end, n_steps)
        # index 0 is "no noise"; index t = 1..n_steps are the diffusion steps
        self.beta = torch.cat([torch.zeros(1), beta])
        self.alpha = 1.0 - self.beta
        self.abar = torch.cumprod(self.alpha, dim=0)

    def flip_prob(self, t):
        return (1.0 - self.abar[t]) / 2.0

    def add_noise(self, y0, t):
        """y0: (B,L,L) in {0,1}; t: (B,) ints in 1..n_steps.
        Returns noisy y_t and the flip mask eps (y_t = y0 XOR eps)."""
        p = self.flip_prob(t).view(-1, 1, 1).expand_as(y0)
        eps = torch.bernoulli(p)
        yt = (y0 + eps) % 2          # XOR for 0/1 values
        return yt, eps

    def posterior(self, yt, y0_prob, t):
        """P(y_{t-1} = 1 | y_t) for the reverse step (the 'FC' of Algorithm 5).

        p(y_{t-1} | y_t) = sum_{y0} q(y_{t-1} | y_t, y0) * p(y0 | y_t)
        i.e. we average the exact Bernoulli posterior over the two possible
        clean values y0 = 1 and y0 = 0, weighted by the model's P(y0 = 1).

        NOTE: BerDiff writes this as one product with y0 replaced by its
        probability. That 'plug-in' form counts the evidence from y_t twice
        (the model's P(y0) already used y_t) and leaves many noise spins
        un-removed, so we use the exact mixture instead.
        """
        a, ab = self.alpha[t], self.abar[t - 1]
        like1 = a * yt + (1 - a) / 2          # q(y_t | y_{t-1} = 1)
        like0 = a * (1 - yt) + (1 - a) / 2    # q(y_t | y_{t-1} = 0)
        keep, flip = (1 + ab) / 2, (1 - ab) / 2   # q(y_{t-1} | y0): same / flipped
        p_if_y0_is_1 = like1 * keep / (like1 * keep + like0 * flip)
        p_if_y0_is_0 = like1 * flip / (like1 * flip + like0 * keep)
        return y0_prob * p_if_y0_is_1 + (1 - y0_prob) * p_if_y0_is_0


# ----------------------------------------------------------------------------
# 3. The model (Fig. 4.2 of the thesis)
# ----------------------------------------------------------------------------
class IsingDenoiser(nn.Module):
    """
    Thesis part (Fig. 4.2):
      noisy spins (B,1,L,L), values +-1
      -> 3x3 conv, circular padding (= periodic boundaries), 1 -> 2 channels
      -> per-site 2nd-order polynomial  b + w1 x1 + w2 x2 + w3 x1^2 + w4 x1 x2 + w5 x2^2
         (a learned local 'energy', like -S_i * sum_j J_ij S_j)
      -> divide by temperature T (Boltzmann-like factor beta*E)
      -> small MLP -> logit of 'this spin was flipped by the noise'

    Added inputs to the MLP (global_term=True):
      abar_t     noise level of this diffusion step
      1/T        the temperature itself
      G_u        uniform order:    S_i * g_u,       g_u = N m   ln((1+abar)/(1-abar))
      G_s        staggered order:  S_i * P_i * g_s, g_s = N m_s ln((1+abar)/(1-abar))
                 m = mean spin, m_s = mean of S_i*P_i with P_i = (-1)^(x+y)
                 (checkerboard). g is the log-odds that the clean lattice is
                 ordered 'up' rather than 'down'; for a perfectly ordered
                 lattice the exact answer is logit P(flipped) = -S_i g.
      Each G is multiplied by a learned temperature gate w(T) >= 0, so the
      network follows the global order below Tc and ignores it above Tc.

    Why: a 3x3 network only sees its neighbours, so in 10 denoising steps it
    cannot build order across the whole lattice and produces disordered
    lattices at every T. global_term=False gives the pure thesis architecture,
    useful to show this in your report (see run_ablation()).
    """

    def __init__(self, hidden=8, global_term=True):
        super().__init__()
        self.global_term = global_term
        self.conv = nn.Conv2d(1, 2, 3, padding=1, padding_mode="circular",
                              bias=False)
        self.poly = nn.Parameter(0.1 * torch.randn(6))
        n_in = 5 if global_term else 2
        self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        if global_term:
            # temperature gates w(T) >= 0 for uniform and staggered order
            self.gate = nn.Sequential(nn.Linear(1, 4), nn.Tanh(),
                                      nn.Linear(4, 2), nn.Softplus())

    @staticmethod
    def _evidence(s, order, ab):
        """S_i * (log-odds of global order), clipped and rescaled to O(1)."""
        N = s.shape[1] * s.shape[2]
        m = (s * order).mean(dim=(1, 2), keepdim=True)
        g = N * m * torch.log((1 + ab) / (1 - ab))
        return s * order * g.clamp(-30, 30) / 10

    def forward(self, s, T, abar_t):
        """s: (B,L,L) spins +-1 (float); T, abar_t: (B,). Returns logits (B,L,L)."""
        x = self.conv(s.unsqueeze(1))
        x1, x2 = x[:, 0], x[:, 1]
        b, w1, w2, w3, w4, w5 = self.poly
        E = b + w1 * x1 + w2 * x2 + w3 * x1**2 + w4 * x1 * x2 + w5 * x2**2
        E = E / T.view(-1, 1, 1)
        feats = [E, abar_t.view(-1, 1, 1).expand_as(E)]
        if self.global_term:
            Lx, Ly = s.shape[1], s.shape[2]
            invT = 1.0 / T
            ab = abar_t.view(-1, 1, 1).clamp(max=0.999)
            P = (-1.0) ** (torch.arange(Lx).view(-1, 1) + torch.arange(Ly))
            w = self.gate(3.0 * invT.view(-1, 1)).view(-1, 2, 1, 1)
            G_u = self._evidence(s, 1.0, ab) * w[:, 0]
            G_s = self._evidence(s, P, ab) * w[:, 1]
            feats += [G_u, G_s, (3.0 * invT).view(-1, 1, 1).expand_as(E)]
            # the factor 3 only rescales 1/T (0.14..0.5) to O(1)
        return self.mlp(torch.stack(feats, dim=-1)).squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# 4. Training  (Algorithm 4)
# ----------------------------------------------------------------------------
def augment(s, allow_spin_flip):
    """Random lattice symmetries: translations, 90-degree rotations, mirror,
    and global spin flip (only valid when h = 0)."""
    B, Lx, _ = s.shape
    s = torch.roll(s, shifts=(np.random.randint(Lx), np.random.randint(Lx)),
                   dims=(1, 2))
    s = torch.rot90(s, k=np.random.randint(4), dims=(1, 2))
    if np.random.rand() < 0.5:
        s = torch.flip(s, dims=(2,))
    if allow_spin_flip:
        sign = torch.where(torch.rand(B) < 0.5, -1.0, 1.0).view(-1, 1, 1)
        s = s * sign
    return s


def train(spins, T, h=0.0, n_batches=6000, lattices_per_batch=16,
          t_per_lattice=4, lr=1e-2, hidden=8, global_term=True, seed=0,
          verbose=True):
    """Each batch = 16 lattices x 4 random time steps = 64 examples (Sec. 5.2).
    Loss = binary cross-entropy between predicted and true flip mask."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sched = BernoulliSchedule()
    model = IsingDenoiser(hidden, global_term)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lr_decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_batches)
    S = torch.tensor(spins, dtype=torch.float32)
    Tt = torch.tensor(T, dtype=torch.float32)
    losses = []
    for it in range(n_batches):
        idx = torch.randint(len(S), (lattices_per_batch,))
        s0 = augment(S[idx], allow_spin_flip=(h == 0.0))
        s0 = s0.repeat_interleave(t_per_lattice, 0)
        Tb = Tt[idx].repeat_interleave(t_per_lattice, 0)
        t = torch.randint(1, sched.n_steps + 1, (len(s0),))

        y0 = (s0 + 1) / 2
        yt, eps = sched.add_noise(y0, t)
        logits = model(2 * yt - 1, Tb, sched.abar[t])
        loss = F.binary_cross_entropy_with_logits(logits, eps)

        opt.zero_grad()
        loss.backward()
        opt.step()
        lr_decay.step()
        losses.append(loss.item())
        if verbose and (it + 1) % 500 == 0:
            print(f"  batch {it + 1}/{n_batches}  loss {np.mean(losses[-500:]):.4f}")
    return model, np.array(losses)


# ----------------------------------------------------------------------------
# 5. Sampling  (Algorithm 5)
# ----------------------------------------------------------------------------
@torch.no_grad()
def sample(model, T, n, L=L, seed=None):
    """Generate n lattices (values +-1, int8 numpy array) at temperature T."""
    if seed is not None:
        torch.manual_seed(seed)
    sched = BernoulliSchedule()
    y = torch.bernoulli(torch.full((n, L, L), 0.5))       # y_T ~ B(0.5)
    Tb = torch.full((n,), float(T))
    for t in range(sched.n_steps, 0, -1):
        tb = torch.full((n,), t, dtype=torch.long)
        eps_prob = torch.sigmoid(model(2 * y - 1, Tb, sched.abar[tb]))
        y0_prob = y * (1 - eps_prob) + (1 - y) * eps_prob  # P(y0 = 1)
        y = torch.bernoulli(sched.posterior(y, y0_prob, t))
    return (2 * y - 1).numpy().astype(np.int8)


# ----------------------------------------------------------------------------
# 6. Evaluation: ML vs Monte Carlo
# ----------------------------------------------------------------------------
def observable(state, J1):
    """|m| for a ferromagnet, S(pi,pi) (Neel order) for an antiferromagnet."""
    return abs(magnetization(state)) if J1 > 0 else S_q(state, np.pi, np.pi)


def evaluate(model, J1, J2, h, temps, n=64, L=L, n_sweeps=300, seed=0):
    """Mean observable vs T for ML samples and fresh Monte Carlo samples.
    Also returns the time per lattice for each method."""
    rng = np.random.default_rng(seed)
    ml, mc, t_ml, t_mc = [], [], 0.0, 0.0
    for T in temps:
        t0 = time.time()
        s_ml = sample(model, T, n, L)
        t_ml += time.time() - t0
        t0 = time.time()
        s_mc = [generate_sample(L, T, J1, J2, h, n_sweeps=n_sweeps,
                                seed=int(rng.integers(1 << 31)))
                for _ in range(n)]
        t_mc += time.time() - t0
        ml.append(np.mean([observable(s, J1) for s in s_ml]))
        mc.append(np.mean([observable(s, J1) for s in s_mc]))
    n_tot = n * len(temps)
    return np.array(ml), np.array(mc), t_ml / n_tot, t_mc / n_tot


def run_family(J1, J2_list, h_list, n_data=3000, n_batches=6000,
               temps=np.linspace(2.0, 7.0, 21)):
    """Train one model per (J2, h), compare with MC, return curves for plotting."""
    curves = []
    for J2 in J2_list:
        for h in h_list:
            tag = f"J1={J1:+g}_J2={J2:+g}_h={h:g}"
            print(f"\n=== {tag} ===")
            spins, T = make_dataset(n_data, J1, J2, h,
                                    path=f"data_L{L}_{tag}.npz")
            model, losses = train(spins, T, h=h, n_batches=n_batches)
            print(f"  model has {n_params(model)} parameters")
            torch.save(model.state_dict(), f"model_L{L}_{tag}.pt")
            ml, mc, t_ml, t_mc = evaluate(model, J1, J2, h, temps)
            print(f"  time per lattice: ML {t_ml * 1e3:.2f} ms,"
                  f" MC {t_mc * 1e3:.2f} ms")
            curves.append(dict(J2=J2, h=h, ml=ml, mc=mc, losses=losses))
    return temps, curves


def plot_family(temps, curves, label_key, ylabel, title, out):
    plt.figure(figsize=(7, 5))
    for k, c in enumerate(curves):
        col = f"C{k}"
        lab = f"{label_key}={c[label_key]:g}"
        plt.plot(temps, c["mc"], "o-", c=col, ms=4, label=f"MC ({lab})")
        plt.plot(temps, c["ml"], "x--", c=col, ms=6, label=f"ML ({lab})")
    plt.xlabel("temperature  $k_BT/|J_1|$")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    print("saved", out)


def plot_losses(curves, out):
    plt.figure(figsize=(6, 4))
    for c in curves:
        sm = np.convolve(c["losses"], np.ones(50) / 50, mode="valid")
        plt.plot(sm, label=f"J2={c['J2']:g}, h={c['h']:g}")
    plt.xlabel("batch")
    plt.ylabel("BCE loss (50-batch average)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    print("saved", out)


def run_ablation(n_data=3000, n_batches=6000,
                 temps=np.linspace(2.0, 7.0, 21), out="fig_ablation.png"):
    """Ferromagnet (J1=+1, J2=0, h=0): thesis architecture vs ours vs MC."""
    tag = "J1=+1_J2=+0_h=0"
    spins, T = make_dataset(n_data, 1.0, 0.0, 0.0, path=f"data_L{L}_{tag}.npz")
    plt.figure(figsize=(7, 5))
    mc = None
    for gt, name in [(False, "thesis model (local only)"),
                     (True, "with global term")]:
        model, _ = train(spins, T, n_batches=n_batches, global_term=gt,
                         verbose=False)
        ml, mc_, _, _ = evaluate(model, 1.0, 0.0, 0.0, temps)
        mc = mc_ if mc is None else mc
        plt.plot(temps, ml, "x--", ms=6,
                 label=f"ML: {name} ({n_params(model)} params)")
    plt.plot(temps, mc, "ko-", ms=4, label="Monte Carlo")
    plt.xlabel("temperature  $k_BT/|J_1|$")
    plt.ylabel(r"$\langle |m| \rangle$")
    plt.title("Why the global term is needed (J1=+1, J2=0, h=0)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    print("saved", out)


def plot_samples(model, J1, J2, h, temps=(2.5, 4.0, 4.5, 6.0), out=None,
                 n_sweeps=300):
    """Side by side: Monte Carlo lattices (top) vs diffusion-model lattices."""
    fig, ax = plt.subplots(2, len(temps), figsize=(3 * len(temps), 6.3))
    for k, T in enumerate(temps):
        mc = generate_sample(L, T, J1, J2, h, n_sweeps=n_sweeps, seed=k)
        ml = sample(model, T, 1, seed=k)[0]
        ax[0, k].imshow(mc, cmap="coolwarm", vmin=-1, vmax=1)
        ax[0, k].set_title(f"Monte Carlo, T={T}")
        ax[1, k].imshow(ml, cmap="coolwarm", vmin=-1, vmax=1)
        ax[1, k].set_title(f"Diffusion model, T={T}")
        for a in ax[:, k]:
            a.axis("off")
    fig.suptitle(f"J1={J1:+g}, J2={J2:+g}, h={h:g}")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("saved", out)


def load_model(tag):
    model = IsingDenoiser()
    model.load_state_dict(torch.load(f"model_L{L}_{tag}.pt"))
    return model


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    t_start = time.time()

    # Fig. 5.1(a): ferromagnet J1=+1, J2=0, different fields h -> <|m|> vs T
    temps, fm = run_family(J1=1.0, J2_list=[0.0], h_list=[0.0, 0.2, 0.5, 2.0])
    plot_family(temps, fm, "h", r"$\langle |m| \rangle$",
                "Ferromagnet (J1=+1, J2=0): ML vs MC", "fig_5_1a_ferro.png")
    plot_losses(fm, "loss_ferro.png")

    # Fig. 5.1(b): antiferromagnet J1=-1, h=0, different J2 -> S(pi,pi) vs T
    temps, afm = run_family(J1=-1.0, J2_list=[-0.1, -0.2, -0.3, -0.4],
                            h_list=[0.0])
    plot_family(temps, afm, "J2", r"$S(\pi,\pi)$",
                "Antiferromagnet (J1=-1, h=0): ML vs MC",
                "fig_5_1b_antiferro.png")

    # example lattices
    plot_samples(load_model("J1=+1_J2=+0_h=0"), 1.0, 0.0, 0.0,
                 out="samples_ferro.png")
    plot_samples(load_model("J1=-1_J2=-0.2_h=0"), -1.0, -0.2, 0.0,
                 temps=(2.0, 2.5, 3.0, 5.0), out="samples_antiferro.png")

    # thesis architecture vs ours
    run_ablation()

    print(f"\ntotal time {time.time() - t_start:.0f} s")
