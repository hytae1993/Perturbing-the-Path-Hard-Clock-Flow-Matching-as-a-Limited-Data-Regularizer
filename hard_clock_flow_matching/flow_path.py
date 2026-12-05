"""
flow_path.py

Path constructions used during training. Each path object takes endpoints
(x0, x1) and a scalar time t in [0, 1] and returns (x_t, v_star) where:
    x_t       is the training input fed to the velocity network
    v_star    is the regression target for the FM squared-error loss

Path families:
    * straight_path  (baseline FM)
        x_t = (1-t) x_0 + t x_1
        v*  = x_1 - x_0

    * StochasticInterpolantPath  ("si_z" baseline)
        z ~ N(0,I), hidden from the network as a separate variable
        gamma(t) = sigma * sqrt(t(1-t))
        x_t = (1-t) x_0 + t x_1 + gamma(t) z
        v*  = (x_1 - x_0) + gamma'(t) z

      Squared-error regression against this pathwise derivative has population
      minimizer E[v* | x_t, t], i.e. the conditional-mean SI velocity.  The
      auxiliary z is sampled internally and is never passed separately to the
      velocity network.

    * HardClockPath(variant="1ch")   -- main paper version ("async")
        M ~ U[0,1]^{B,1,H,W}   (shared across channels)
        tau = T * M^(1/kappa)
        B_t = 1[t >= tau],   rho_t = B_t / (1 - tau)
        alpha_t = B_t * (t - tau) / (1 - tau)
        x_t   = (1 - alpha_t) x_0 + alpha_t x_1
        v*    = rho_t * (x_1 - x_0)

    * HardClockPath(variant="cch")   -- channel-wise variant ("nch_random")
        Same construction but M is sampled per-(channel, position):
        M ~ U[0,1]^{B,C,H,W}

For HardClockPath:
    - The path endpoints are preserved: x_t=0 = x_0, x_t=1 = x_1.
    - sum over t of rho_t equals 1 at every position (unit accumulated transport).
    - tau in [0, T] with T < 1 keeps 1/(1-tau) finite, max amplification = 1/(1-T).
"""

import torch


def straight_path(x0, x1, t, saliency=None):
    """Standard FM straight path.

    Args:
        x0, x1: tensors of shape [B, C, H, W]
        t:      tensor of shape [B], values in [0, 1]
    Returns:
        x_t, v_star  -- both [B, C, H, W], same dtype as x1
    """
    B = x1.shape[0]
    t_exp = t.view(B, 1, 1, 1).to(x1.dtype)
    x_t = (1.0 - t_exp) * x0 + t_exp * x1
    v_star = x1 - x0
    return x_t, v_star


class StochasticInterpolantPath:
    """Stochastic-interpolant baseline with a hidden Gaussian latent.

    The interpolation follows

        x_t = (1-t) x_0 + t x_1 + gamma(t) z,
        gamma(t) = sigma * sqrt(t(1-t)),   z ~ N(0,I),

    and the pathwise velocity target is its exact derivative

        u_t = (x_1-x_0) + gamma'(t) z,
        gamma'(t) = sigma * (1-2t) / (2 sqrt(t(1-t))).

    The square-root bridge has an unbounded derivative at exactly t=0 and
    t=1. Training therefore samples t in [time_eps, 1-time_eps] for algo=si_z;
    this removes only a measure-zero endpoint singularity.  The state path
    itself still has gamma(0)=gamma(1)=0 and preserves both endpoint
    distributions exactly.

    Args:
        sigma: scale of the hidden Gaussian bridge perturbation.
        time_eps: numerical endpoint guard used by the training loop and by
            gamma_prime. Must lie in (0, 0.5).
    """

    def __init__(self, sigma: float = 0.5, time_eps: float = 1e-5):
        assert sigma >= 0.0, f"sigma must be >= 0, got {sigma}"
        assert 0.0 < time_eps < 0.5, (
            f"time_eps must be in (0,0.5), got {time_eps}"
        )
        self.sigma = float(sigma)
        self.time_eps = float(time_eps)

    def gamma(self, t: torch.Tensor) -> torch.Tensor:
        """Bridge amplitude; defined on the closed interval [0,1]."""
        t = t.float().clamp(0.0, 1.0)
        return self.sigma * torch.sqrt((t * (1.0 - t)).clamp_min(0.0))

    def gamma_prime(self, t: torch.Tensor) -> torch.Tensor:
        """Exact interior derivative with a numerical endpoint guard."""
        t = t.float().clamp(self.time_eps, 1.0 - self.time_eps)
        root = torch.sqrt(t * (1.0 - t))
        return self.sigma * (1.0 - 2.0 * t) / (2.0 * root)

    def interpolate(self, x0, x1, t, z):
        """Evaluate state and target for a supplied z (used by tests too)."""
        B = x1.shape[0]
        dtype = x1.dtype
        t_exp = t.view(B, 1, 1, 1).float()
        gamma = self.gamma(t).view(B, 1, 1, 1)
        gamma_prime = self.gamma_prime(t).view(B, 1, 1, 1)

        x0f, x1f, zf = x0.float(), x1.float(), z.float()
        x_t = (1.0 - t_exp) * x0f + t_exp * x1f + gamma * zf
        v_star = (x1f - x0f) + gamma_prime * zf
        return x_t.to(dtype), v_star.to(dtype)

    def __call__(self, x0, x1, t, saliency=None):
        z = torch.randn_like(x1)
        return self.interpolate(x0, x1, t, z)


class HardClockPath:
    """Endpoint-preserving spatial hard-clock perturbation.

    Variants:
        '1ch' (default): M sampled with shape [B, 1, H, W] and broadcast across
            the C channel axis. This is the main version in the paper.
        'cch': M sampled with shape [B, C, H, W]; channels can have different
            unlock times at the same spatial position.

    Args:
        T:      maximum unlock time. Must be in (0, 1). Larger T allows later
                unlocks and stronger amplification 1/(1-T).
        kappa:  shape parameter of tau = T * M^(1/kappa). kappa < 1 biases
                unlock times toward early values (most positions unlock early).
        variant: '1ch' or 'cch'.
        clamp_min: numerical floor on (1 - tau). Kept for safety; with T=0.8
                this is never active (min(1-tau)=0.2 >> 0.05).
    """

    def __init__(self, T: float = 0.8, kappa: float = 0.5,
                 variant: str = "1ch", clamp_min: float = 0.05):
        assert variant in ("1ch", "cch"), f"unknown variant: {variant!r}"
        assert 0.0 < T < 1.0, f"T must be in (0,1), got {T}"
        assert kappa > 0.0, f"kappa must be > 0, got {kappa}"
        self.T = T
        self.kappa = kappa
        self.variant = variant
        self.clamp_min = clamp_min

    def __call__(self, x0, x1, t, saliency=None):
        B, C, H, W = x1.shape
        device, dtype = x1.device, x1.dtype

        # Sample multiplicative perturbation field M in [0, 1].
        if self.variant == "1ch":
            M = torch.rand(B, 1, H, W, device=device, dtype=torch.float32)
        else:  # cch
            M = torch.rand(B, C, H, W, device=device, dtype=torch.float32)

        # Unlock-time field tau in [0, T].
        tau = self.T * M.pow(1.0 / self.kappa)

        # Broadcast scalar time to [B, 1, 1, 1].
        t_exp = t.view(B, 1, 1, 1).float()

        # Hard gate, transport factor, progress coefficient.
        B_t = (t_exp >= tau).float()
        denom = (1.0 - tau).clamp(min=self.clamp_min)
        rho_t = B_t / denom
        alpha_t = B_t * (t_exp - tau).clamp(min=0.0) / denom

        # Perturbed path and path-induced velocity target.
        x0f, x1f = x0.float(), x1.float()
        x_t = (1.0 - alpha_t) * x0f + alpha_t * x1f
        v_star = rho_t * (x1f - x0f)

        return x_t.to(dtype), v_star.to(dtype)


class SaliencyHardClockPath:
    """Saliency-prioritized Hard-Clock perturbation (foreground-first ablation).

    Same probability path as HardClockPath, but the per-position unlock
    field M is derived from a per-image saliency map instead of being
    sampled uniform at random. High-saliency (foreground) pixels get
    LARGE M -> LARGE tau -> they "lock to data" (B_t=0 -> x_t=x_0) FIRST
    during sampling (t=1->0 in the LFM convention used in this codebase).

    Convention note. The original rectified_flow library does
        s = 1 - m;  q = rank_norm(s)
    before computing tau, because its sampling direction is t=0->1 (so
    small U = early data). LFM convention is the opposite (t=1->0), so
    here we do NOT invert:
        q = rank_norm(saliency)
    so that foreground -> high q -> large tau -> settles first as t
    decreases. Getting this direction right is critical; with the
    inversion the algorithm would predict background first.

    M is always shape [B, 1, H, W] (channel-shared); a per-channel variant
    is not provided because saliency is image-level information.

    Args:
        T, kappa: same meaning as HardClockPath.
        eps_mix:  fraction of uniform-random q mixed into the saliency-
                  based q for regularization. M = (1-eps_mix)*q_sal
                  + eps_mix*q_rand. Default 0.1 (matches the original).
        clamp_min: numerical floor on (1 - tau).
    """

    def __init__(self, T: float = 0.8, kappa: float = 0.5,
                 eps_mix: float = 0.1, clamp_min: float = 0.05):
        assert 0.0 < T < 1.0, f"T must be in (0,1), got {T}"
        assert kappa > 0.0, f"kappa must be > 0, got {kappa}"
        assert 0.0 <= eps_mix <= 1.0, f"eps_mix must be in [0,1], got {eps_mix}"
        self.T = T
        self.kappa = kappa
        self.eps_mix = eps_mix
        self.clamp_min = clamp_min

    @staticmethod
    def _rank_normalize_2d(m: torch.Tensor) -> torch.Tensor:
        """Per-sample rank normalization. [B,1,H,W] -> q in [0,1]."""
        B, _, H, W = m.shape
        d = H * W
        flat = m.reshape(B, -1)
        ranks = flat.argsort(dim=1).argsort(dim=1).float()
        return (ranks / max(d - 1, 1)).reshape(B, 1, H, W)

    def __call__(self, x0, x1, t, saliency=None):
        if saliency is None:
            raise ValueError(
                "SaliencyHardClockPath requires a `saliency` argument "
                "(per-image saliency at latent resolution). Make sure "
                "the latents .pt was extracted with saliency and that "
                "train_flow_latent.py forwards it to path_fn."
            )
        B, C, H, W = x1.shape
        device, dtype = x1.device, x1.dtype

        sal = saliency.to(device, dtype=torch.float32)
        assert sal.shape == (B, 1, H, W), (
            f"saliency shape {tuple(sal.shape)} != expected "
            f"{(B, 1, H, W)}; re-extract with the latent resolution."
        )

        # NO inversion: LFM convention requires foreground -> high q.
        q_sal = self._rank_normalize_2d(sal)
        if self.eps_mix > 0.0:
            q_rand = torch.rand_like(q_sal)
            M = (1.0 - self.eps_mix) * q_sal + self.eps_mix * q_rand
        else:
            M = q_sal

        # Identical Hard-Clock math to HardClockPath.
        tau = self.T * M.pow(1.0 / self.kappa)
        t_exp = t.view(B, 1, 1, 1).float()
        B_t = (t_exp >= tau).float()
        denom = (1.0 - tau).clamp(min=self.clamp_min)
        rho_t = B_t / denom
        alpha_t = B_t * (t_exp - tau).clamp(min=0.0) / denom

        x0f, x1f = x0.float(), x1.float()
        x_t = (1.0 - alpha_t) * x0f + alpha_t * x1f
        v_star = rho_t * (x1f - x0f)
        return x_t.to(dtype), v_star.to(dtype)


class DetSchedulePath:
    """Deterministic mean-schedule CONTROL for HardClockPath (experiment A:
    schedule-vs-randomness disentanglement).

    HardClockPath changes two things relative to base FM at once:
      (1) the AVERAGE time allocation  abar(t)   = E_M[alpha_t]
          and average target magnitude rhobar(t) = E_M[rho_t]
          (a deterministic, randomness-free change), and
      (2) the per-position stochastic deviation around that average.

    This path keeps (1) and removes (2): a scalar, deterministic schedule
        x_t = (1 - abar(t)) x_0 + abar(t) x_1
        v*  = rhobar(t) * (x_1 - x_0)
    applied identically to every sample/channel/position. Comparing
        fm  vs  det_schedule  vs  async
    then attributes the gain to the schedule component (det - fm) and the
    randomness component (async - det) separately.

    abar / rhobar are precomputed once in __init__ by exact prefix-sum
    quadrature over M ~ U[0,1] (deterministic; no MC noise):
        tau(m) = T * m^(1/kappa)  is increasing in m, so
        E[ 1[tau<=t] * f(tau) ] = (1/n) * cumsum_{m sorted}( f(tau_m) )
    evaluated at idx = #{m : tau(m) <= t}. The same clamp_min as
    HardClockPath is applied to (1 - tau) for exact correspondence.
    For (T=0.8, kappa=0.5) this matches the closed form
        a(t) = min(sqrt(t/T), 1),  rhobar = atanh(sqrt(T) a)/sqrt(T),
        abar = a - (1 - t) * rhobar
    to ~1e-6, and abar(0)=0, abar(1)=1 hold exactly (endpoint-preserving,
    valid FM path; the standard Euler t=1->0 sampler is unchanged).

    Args:
        T, kappa, clamp_min: MUST equal the HardClockPath values being
            controlled for (do not tune separately).
        n_grid: resolution of the lookup table over t in [0,1].
        n_quad: quadrature points over m.
    """

    def __init__(self, T: float = 0.8, kappa: float = 0.5,
                 clamp_min: float = 0.05,
                 n_grid: int = 4096, n_quad: int = 1_000_000):
        assert 0.0 < T < 1.0, f"T must be in (0,1), got {T}"
        assert kappa > 0.0, f"kappa must be > 0, got {kappa}"
        self.T = T
        self.kappa = kappa
        self.n_grid = n_grid

        m = (torch.arange(n_quad, dtype=torch.float64) + 0.5) / n_quad
        tau = T * m.pow(1.0 / kappa)                    # increasing in m
        denom = (1.0 - tau).clamp(min=clamp_min)
        inv = 1.0 / denom
        c_inv = torch.cumsum(inv, dim=0) / n_quad
        c_tinv = torch.cumsum(tau * inv, dim=0) / n_quad

        ts = torch.linspace(0.0, 1.0, n_grid, dtype=torch.float64)
        idx = torch.searchsorted(tau, ts, right=True)   # #{tau <= t}
        gate = (idx > 0).to(torch.float64)
        j = (idx - 1).clamp(min=0)
        rbar = c_inv[j] * gate
        abar = (ts * rbar - c_tinv[j] * gate)

        # Endpoint sanity. abar(1) = E[(1-tau)/(1-tau)] = 1 exactly whenever
        # the clamp is inactive (max tau = T <= 1 - clamp_min).
        assert abs(float(abar[0])) < 1e-8, "abar(0) != 0"
        assert abs(float(abar[-1]) - 1.0) < 1e-4, (
            f"abar(1) = {float(abar[-1]):.6f} != 1; clamp_min is active "
            f"(T too close to 1). Reduce T or clamp_min."
        )
        abar[0], abar[-1] = 0.0, 1.0

        self._abar = abar.float()
        self._rbar = rbar.float()

    def _lookup(self, t):
        """Linear interpolation of (abar, rbar) at t in [0,1]. t: [B]."""
        if self._abar.device != t.device:
            self._abar = self._abar.to(t.device)
            self._rbar = self._rbar.to(t.device)
        x = t.detach().float().clamp(0.0, 1.0) * (self.n_grid - 1)
        i0 = x.floor().long().clamp_(0, self.n_grid - 2)
        w = x - i0.float()
        ab = (1.0 - w) * self._abar[i0] + w * self._abar[i0 + 1]
        rb = (1.0 - w) * self._rbar[i0] + w * self._rbar[i0 + 1]
        return ab, rb

    def __call__(self, x0, x1, t, saliency=None):
        B = x1.shape[0]
        dtype = x1.dtype
        ab, rb = self._lookup(t)
        ab = ab.view(B, 1, 1, 1)
        rb = rb.view(B, 1, 1, 1)
        x0f, x1f = x0.float(), x1.float()
        x_t = (1.0 - ab) * x0f + ab * x1f
        v_star = rb * (x1f - x0f)
        return x_t.to(dtype), v_star.to(dtype)


def get_path(algo: str, T: float = 0.8, kappa: float = 0.5,
             si_sigma: float = 0.5, si_time_eps: float = 1e-5):
    """Factory: returns a callable (x0, x1, t, saliency=None) -> (x_t, v_star)."""
    if algo == "fm":
        return straight_path
    if algo == "si_z":
        return StochasticInterpolantPath(
            sigma=si_sigma, time_eps=si_time_eps
        )
    if algo == "async":
        return HardClockPath(T=T, kappa=kappa, variant="1ch")
    if algo == "nch_random":
        return HardClockPath(T=T, kappa=kappa, variant="cch")
    if algo == "det_schedule":
        return DetSchedulePath(T=T, kappa=kappa)
    if algo == "fg_hard_clock":
        return SaliencyHardClockPath(T=T, kappa=kappa, eps_mix=0.1)
    raise ValueError(
        f"Unknown algo {algo!r}. Choose from: fm, si_z, async, nch_random, "
        f"det_schedule, fg_hard_clock."
    )


if __name__ == "__main__":
    # Self-test for DetSchedulePath: quadrature vs closed form (kappa=0.5)
    # and vs Monte Carlo over HardClockPath's actual sampling (any kappa).
    import math

    T, kappa = 0.8, 0.5
    path = DetSchedulePath(T=T, kappa=kappa)
    ts = torch.linspace(0.0, 1.0, 4096, dtype=torch.float64)

    # closed form (clamp inactive at T=0.8):
    a = torch.clamp(ts / T, min=0.0).sqrt().clamp(max=1.0)
    sT = math.sqrt(T)
    I = torch.atanh(sT * a) / sT
    abar_cf = a - (1.0 - ts) * I
    err_a = (path._abar.double() - abar_cf).abs().max().item()
    err_r = (path._rbar.double() - I).abs().max().item()
    print(f"[self-test] closed-form  max|abar err|={err_a:.2e}  "
          f"max|rbar err|={err_r:.2e}")
    assert err_a < 1e-5 and err_r < 1e-5

    # MC check against HardClockPath's own math (matches training code):
    g = torch.Generator().manual_seed(0)
    M = torch.rand(3_000_000, generator=g, dtype=torch.float64)
    tau = T * M.pow(1.0 / kappa)
    inv = 1.0 / (1.0 - tau).clamp(min=0.05)
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        gate = (tau <= t).double()
        a_mc = ((t - tau) * inv * gate).mean().item()
        r_mc = (inv * gate).mean().item()
        tb = torch.tensor([t])
        ab, rb = path._lookup(tb)
        assert abs(ab.item() - a_mc) < 2e-3 and abs(rb.item() - r_mc) < 2e-3, \
            (t, ab.item(), a_mc, rb.item(), r_mc)
    print("[self-test] MC agreement OK")

    # shape/endpoint smoke test through __call__:
    x0 = torch.randn(4, 4, 32, 32)
    x1 = torch.randn(4, 4, 32, 32)
    xt0, v0 = path(x0, x1, torch.zeros(4))
    xt1, v1 = path(x0, x1, torch.ones(4))
    assert (xt0 - x0).abs().max() < 1e-5, "x_{t=0} != x0"
    assert (xt1 - x1).abs().max() < 1e-5, "x_{t=1} != x1"
    print("[self-test] endpoints preserved; all OK")
