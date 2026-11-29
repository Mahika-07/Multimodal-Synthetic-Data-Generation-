"""Factor Gaussian copula with the same interface as :class:`~fairprivsynth.models.vae.FairVAE`.

Selected with ``SynthConfig(model={"backend": "copula"})``. Preprocessing, the fairness losses, the latent bank with
adaptive noise, the samplers and the evaluation are shared with the VAE; only the generator differs.

Model
-----
1. **Marginals.** Every encoded feature (continuous value, missing indicator, ordinal level; each categorical block
   as one dimension) and the target are mapped to normal scores ``u = Phi^-1(F(v))`` with the training empirical CDF.
   Ties are broken by the randomised distributional transform, so discrete columns get a proper Gaussian score.
   Categories are placed on their axis in order of their mean training target (binary or regression target), else
   by frequency. A Gaussian copula can only represent monotone relations, and this order makes a category-target
   relation monotone.
2. **Dependence.** One joint Gaussian copula over ``U = [u_features, u_target]`` with a Ledoit-Wolf shrunk
   correlation ``R``. With ``k`` factors, ``R ~ Lambda Lambda^T + Psi`` (top-``k`` eigenvectors); the latent code is
   ``z = U W_enc`` and the decoder is ``U_hat = z W_dec + b (+ onehot(s) C)``. ``k = None`` gives the full-rank
   copula (whitening / Cholesky colouring). Without fine-tuning the model is exactly a Gaussian copula.
3. **Fairness.** The linear encoder/decoder start at the copula solution and are fine-tuned with the library's
   fairness losses on ``z`` (gradient-reversal adversary, conditional MMD, HSIC), a reconstruction loss in
   normal-score space and a target loss (see ``training.train_fair_copula``).
4. **Decoding.** Decoded scores are re-standardised on the training latents, the factor model's unique part
   ``eps ~ N(0, Psi)`` is added, and the scores are mapped back through the empirical quantile functions (step
   function for discrete columns, interpolation for continuous ones).

Interface used by the rest of the library: ``encode(x) -> (z, logvar)``, ``decode(z, s) -> encoded features``,
``y_head(z)`` (logits for classification, standardised value for regression), ``s_head`` (adversary),
``eval()`` / ``reseed(seed)``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

DISCRETE_MAX_UNIQUE = 20  # numeric dimensions with at most this many distinct values are decoded as steps
_TAU_FLOOR = 1e-3  # minimum conditional spread of the target score (full-rank copula)


def _layout(prep) -> list:
    """(kind, index-or-slice) for every copula dimension, in the preprocessor's encoded layout."""
    dims = [("continuous", i) for i in prep.continuous_indices]
    dims += [("indicator", i) for i in prep.missing_indicator_indices]
    dims += [("ordinal", i) for i in prep.ordinal_indices]
    dims += [("categorical", sl) for sl in prep.categorical_slices]
    return dims


def _to_normal(values: np.ndarray, sorted_values: np.ndarray, rng, randomize: bool) -> np.ndarray:
    """Empirical-CDF normal scores; ties broken by the randomised distributional transform."""
    n = len(sorted_values)
    lo = np.searchsorted(sorted_values, values, "left") / n
    hi = np.searchsorted(sorted_values, values, "right") / n
    w = rng.random(len(values)) if randomize else 0.5
    return norm.ppf(np.clip(lo + w * (hi - lo), 0.5 / n, 1 - 0.5 / n))


class CopulaMarginals:
    """Empirical CDF / quantile function of every copula dimension of the encoded feature vector."""

    def __init__(self, prep, seed: int, smooth: bool = False):
        self.dims = _layout(prep)
        self.input_dim = prep.input_dim
        self.smooth = bool(smooth)
        self.rng = np.random.default_rng([seed, 31337])
        self.dec_rng = np.random.default_rng([seed, 1618])

    @property
    def dim(self) -> int:
        """Number of copula dimensions of the feature vector."""
        return len(self.dims)

    def _raw(self, x: np.ndarray) -> np.ndarray:
        """Encoded features -> one value per copula dimension (a categorical block becomes its rank code)."""
        cols = []
        for j, (kind, ix) in enumerate(self.dims):
            if kind == "categorical":
                block = x[:, ix]
                code = np.where(block.sum(axis=1) > 0, block.argmax(axis=1), self.cat_mode[j])  # unseen -> mode
                cols.append(self.cat_rank[j][code].astype(float))
            else:
                cols.append(x[:, ix].astype(float))
        return np.column_stack(cols) if cols else np.empty((len(x), 0))

    def fit(self, x: np.ndarray, y_order: np.ndarray | None = None) -> CopulaMarginals:
        """``y_order``: numeric target used to order categories (None -> order by frequency)."""
        self.cat_rank, self.cat_inv, self.cat_mode = {}, {}, {}
        for j, (kind, ix) in enumerate(self.dims):
            if kind != "categorical":
                continue
            block = x[:, ix]
            counts = block.sum(axis=0)
            if y_order is not None:
                means = np.array(
                    [y_order[block[:, k] > 0].mean() if counts[k] > 0 else np.inf for k in range(block.shape[1])]
                )
                order = np.lexsort((-counts, means))  # primary: mean target, secondary: frequency
            else:
                order = np.argsort(-counts, kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            self.cat_rank[j], self.cat_inv[j], self.cat_mode[j] = rank, order, int(np.argmax(counts))
        v = self._raw(x)
        self.n = len(v)
        self.sorted = [np.sort(v[:, j]) for j in range(v.shape[1])]
        self.discrete = [
            kind != "continuous" or len(np.unique(s)) <= DISCRETE_MAX_UNIQUE
            for (kind, _), s in zip(self.dims, self.sorted)
        ]
        self.uniq, self.cdf = [], []
        for s in self.sorted:
            u, c = np.unique(s, return_counts=True)
            self.uniq.append(u)
            self.cdf.append(np.cumsum(c) / c.sum())
        return self

    def to_normal(self, x: np.ndarray, randomize: bool = True) -> np.ndarray:
        """Encoded features -> normal scores (randomised tie-breaking unless ``randomize=False``)."""
        v = self._raw(x)
        return (
            np.column_stack([_to_normal(v[:, j], s, self.rng, randomize) for j, s in enumerate(self.sorted)])
            if self.sorted
            else np.empty((len(x), 0))
        )

    def from_normal(self, u: np.ndarray) -> np.ndarray:
        """Normal scores -> encoded feature vector in the preprocessor's layout."""
        p = norm.cdf(u)
        x = np.zeros((len(u), self.input_dim), dtype=np.float32)
        grid = (np.arange(self.n) + 0.5) / self.n
        for j, (kind, ix) in enumerate(self.dims):
            if self.discrete[j]:
                k = np.minimum(np.searchsorted(self.cdf[j], p[:, j], "left"), len(self.uniq[j]) - 1)
                val = self.uniq[j][k]
            else:
                srt = self.sorted[j]
                val = np.interp(p[:, j], grid, srt)
                if self.smooth:  # kernel-smoothed draw (Silverman bandwidth), clipped to the training range
                    iqr = np.subtract(*np.percentile(srt, [75, 25]))
                    h = 0.9 * min(srt.std(), iqr / 1.34 if iqr > 0 else srt.std()) * self.n**-0.2
                    val = np.clip(val + self.dec_rng.normal(0, h, len(val)), srt[0], srt[-1])
            if kind == "categorical":
                # score = minus the distance on the copula axis: the decoded category has the maximum (0), so argmax
                # recovers it, and if that category is masked (the '__missing__' level when complete output is
                # requested) the decoder falls back to the nearest category on the axis.
                block = -np.abs(self.cat_rank[j][None, :] - val.astype(int)[:, None]).astype(np.float32)
                x[:, ix] = block
            elif kind == "indicator":
                x[:, ix] = (val > 0.5).astype(np.float32)
            else:
                x[:, ix] = val
        return x


class TargetMarginal:
    """Empirical CDF of the target on the preprocessor's scale (class code or standardised value)."""

    def __init__(self, y: np.ndarray, target_type: str, n_classes: int, seed: int):
        self.target_type = target_type
        self.n_classes = int(n_classes)
        self.sorted = np.sort(np.asarray(y, dtype=float))
        self.n = len(self.sorted)
        self.rng = np.random.default_rng([seed, 4241])
        if target_type == "classification":
            counts = np.bincount(np.asarray(y).astype(int), minlength=self.n_classes)
            self.class_cdf = np.cumsum(counts) / counts.sum()  # P(class <= c), classes ordered by code

    def to_normal(self, y, randomize: bool = True) -> np.ndarray:
        """Target values -> normal scores."""
        return _to_normal(np.asarray(y, dtype=float), self.sorted, self.rng, randomize)


class _CopulaYHead:
    """``y_head`` for the copula: reads the target's copula coordinate (never the sensitive offset, so labels do not
    depend on s directly). Classification -> log class probabilities under the factor model's conditional spread;
    regression -> standardised value through the training quantile function."""

    def __init__(self, model: GaussianCopulaFairModel):
        self._m = model

    def u(self, z: torch.Tensor) -> torch.Tensor:
        """Target coordinate of the decoder output in normal-score space (before re-standardisation)."""
        m = self._m
        return z @ m.dec_W[:, -1] + m.dec_b[-1]

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        m = self._m
        if not m.has_target:  # target-free data: one constant dummy class
            return torch.zeros(len(z), 1, device=z.device)
        mu = (self.u(z) - m.out_mean[-1]) / m.out_std[-1]
        normal = torch.distributions.Normal(0.0, 1.0)
        if m.target_type == "classification":
            tau = torch.clamp(m.psi[-1].sqrt() / m.out_std[-1], min=_TAU_FLOOR)
            thr = torch.tensor(
                norm.ppf(np.clip(m.tmarg.class_cdf[:-1], 1e-9, 1 - 1e-9)), dtype=z.dtype, device=z.device
            )
            cdf = normal.cdf((thr.view(1, -1) - mu.view(-1, 1)) / tau)  # P(class <= c), c < C-1
            ones = torch.ones(len(z), 1, device=z.device, dtype=z.dtype)
            zeros = torch.zeros_like(ones)
            probs = torch.cat([cdf, ones], dim=1) - torch.cat([zeros, cdf], dim=1)
            return torch.log(probs.clamp_min(1e-9))
        p = normal.cdf(mu).clamp(1e-6, 1 - 1e-6).view(-1)
        ys, n = m.y_sorted, len(m.y_sorted)
        pos = (p * n - 0.5).clamp(0, n - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp(max=n - 1)
        w = pos - lo.float()
        return ((1 - w) * ys[lo] + w * ys[hi]).view(-1, 1)


class GaussianCopulaFairModel(nn.Module):
    """Joint (factor) Gaussian copula over ``[features, target]`` with the FairVAE interface.

    ``encode`` takes the encoded features with the target (preprocessor scale) appended as the last column when the
    data have a target, i.e. exactly what ``TabularSynthesizer`` passes to ``build_latent_bank``.
    """

    def __init__(
        self,
        marginals: CopulaMarginals,
        tmarg: TargetMarginal | None,
        n_s: int,
        decoder_conditions_on_s: bool,
        n_factors: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.marg, self.tmarg = marginals, tmarg
        self.has_target = tmarg is not None
        self.target_type = tmarg.target_type if tmarg is not None else "classification"
        d = marginals.dim + int(self.has_target)
        k = d if n_factors is None else int(min(n_factors, d))
        self.n_s, self.d, self.k = int(n_s), d, k
        self.decoder_conditions_on_s = bool(decoder_conditions_on_s)
        self.enc_W = nn.Parameter(torch.eye(d)[:, :k].clone())
        self.dec_W = nn.Parameter(torch.eye(d)[:k].clone())
        self.dec_C = nn.Parameter(torch.zeros(self.n_s, d))  # sensitive offset (conditioned decoder)
        self.dec_b = nn.Parameter(torch.zeros(d))
        # adversary: same architecture as FairVAE.s_head; input [z, target score]
        self.s_head = nn.Sequential(
            nn.Linear(k + int(self.has_target), 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, self.n_s),
        )
        self.register_buffer("psi", torch.zeros(d))  # unique variances (0 for full rank)
        self.register_buffer("out_mean", torch.zeros(d))
        self.register_buffer("out_std", torch.ones(d))
        self.register_buffer(
            "y_sorted", torch.tensor(tmarg.sorted if tmarg is not None else [0.0], dtype=torch.float32)
        )
        self.y_head = _CopulaYHead(self)
        self._eps_rng = np.random.default_rng([seed, 2718])
        self.factor_variance_explained = 1.0
        self.copula_correlation_shrinkage = None
        self.init_kwargs = {"backend": "copula", "copula_dim": d, "latent_dim": k}

    # ------------------------------------------------------------------ copula space
    def to_U(self, x: np.ndarray, y: np.ndarray | None = None, randomize: bool = True) -> np.ndarray:
        """Normal scores of ``[features, target]`` (target only if the data have one)."""
        u = self.marg.to_normal(x, randomize)
        return np.column_stack([u, self.tmarg.to_normal(y, randomize)]) if self.has_target else u

    def init_from_copula(self, U: np.ndarray) -> None:
        """Set the encoder/decoder to the exact (factor) Gaussian copula fitted to the normal scores ``U``."""
        lw = LedoitWolf().fit(U)
        R = lw.covariance_
        sd = np.sqrt(np.clip(np.diag(R), 1e-12, None))
        R = R / np.outer(sd, sd)
        with torch.no_grad():
            if self.k == self.d:  # full rank: whitening / Cholesky colouring
                L = np.linalg.cholesky(R + 1e-9 * np.eye(self.d))
                self.enc_W.copy_(torch.tensor(np.linalg.inv(L).T, dtype=torch.float32))
                self.dec_W.copy_(torch.tensor(L.T, dtype=torch.float32))
            else:  # top-k principal factors of R
                lam, V = np.linalg.eigh(R)
                idx = np.argsort(lam)[::-1][: self.k]
                lam, V = np.clip(lam[idx], 1e-6, None), V[:, idx]
                self.enc_W.copy_(torch.tensor(V / np.sqrt(lam), dtype=torch.float32))
                self.dec_W.copy_(torch.tensor((V * np.sqrt(lam)).T, dtype=torch.float32))
                self.factor_variance_explained = float(lam.sum() / np.trace(R))
        self.copula_correlation_shrinkage = float(lw.shrinkage_)

    def encode_u(self, U: torch.Tensor) -> torch.Tensor:
        """Latent code ``z = U W_enc``."""
        return U @ self.enc_W

    def s_onehot(self, s: torch.Tensor) -> torch.Tensor:
        """One-hot encoding of the sensitive index (``torch.func``-safe)."""
        return (s.long().unsqueeze(-1) == torch.arange(self.n_s, device=s.device)).float()

    def decode_u(self, z: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """Decoded normal scores ``z W_dec + b`` (plus the sensitive offset for a conditioned decoder)."""
        u = z @ self.dec_W + self.dec_b
        if self.decoder_conditions_on_s:
            if s is None:
                raise ValueError("this model's decoder is conditioned on the sensitive attribute: pass s")
            u = u + self.s_onehot(s) @ self.dec_C
        return u

    def adversary_input(self, z: torch.Tensor, u_target: torch.Tensor | None) -> torch.Tensor:
        """Input of the sensitive-attribute adversary: ``[z, target score]``."""
        return torch.cat([z, u_target.view(-1, 1)], dim=1) if self.has_target else z

    def finalize(self, U: np.ndarray, s: np.ndarray) -> None:
        """After training: unique variances (factor model) and re-standardisation constants of the decoded scores,
        estimated on the training latents so every marginal keeps its spread."""
        self.eval()
        with torch.no_grad():
            Ut = torch.tensor(U, dtype=torch.float32)
            uh = self.decode_u(self.encode_u(Ut), torch.tensor(s, dtype=torch.long))
            if self.k < self.d:
                self.psi.copy_((Ut - uh).var(0).clamp_min(0))
            self.out_mean.copy_(uh.mean(0))
            self.out_std.copy_((uh.var(0) + self.psi).sqrt().clamp_min(1e-3))

    # ------------------------------------------------------------------ library interface
    def reseed(self, seed: int) -> None:
        """Reset the decoding randomness (factor noise, smoothed marginals) so ``sample(seed=...)`` is reproducible."""
        self._eps_rng = np.random.default_rng([int(seed), 2718])
        self.marg.dec_rng = np.random.default_rng([int(seed), 1618])

    def encode(self, x_aug: torch.Tensor):
        """Library interface: encoded features (+ target) -> ``(z, zeros)`` (deterministic encoder)."""
        a = x_aug.detach().cpu().numpy()
        x, y = (a[:, :-1], a[:, -1]) if self.has_target else (a, None)
        U = torch.tensor(self.to_U(x, y), dtype=torch.float32, device=x_aug.device)
        z = self.encode_u(U)
        return z, torch.zeros_like(z)

    def decode(self, z: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """Library interface: latent codes -> encoded features in the preprocessor's layout."""
        u = self.decode_u(z, s)
        if float(self.psi.max()) > 0:  # factor model: add the unique part u = Lambda z + eps
            eps = torch.tensor(self._eps_rng.standard_normal(tuple(u.shape)), dtype=u.dtype, device=u.device)
            u = u + eps * self.psi.sqrt()
        u = (u - self.out_mean) / self.out_std
        n_feat = self.marg.dim
        x = self.marg.from_normal(u[:, :n_feat].detach().cpu().numpy())
        return torch.tensor(x, dtype=torch.float32, device=z.device)
