"""FairVAE backbone (ported from the original implementation). With the fairness losses disabled it is a plain
reconstruction + target-prediction VAE; the sensitive head ``s_head`` is the (gradient-reversed)
adversary when fairness is on."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..fairness.losses import grad_reverse


class LinearSCM(nn.Module):
    """Linear structural-causal layer over the latent space: z = z0 (I - W^T)^-1 (ablation only)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.adjacency_matrix = nn.Parameter(torch.zeros(dim, dim))

    def dag_penalty(self):
        """NOTEARS acyclicity penalty ``tr(exp(W o W)) - d``."""
        M = self.adjacency_matrix * self.adjacency_matrix
        return torch.trace(torch.matrix_exp(M)) - self.dim

    def forward(self, z0):
        """Apply ``z = z0 (I - W^T)^-1`` (identity if the matrix is singular)."""
        W = self.adjacency_matrix.clone()
        W.diagonal().copy_(torch.zeros(self.dim, device=W.device))
        eye = torch.eye(self.dim, device=W.device)
        try:
            return torch.matmul(z0, torch.linalg.inv(eye - W.t()))
        except RuntimeError:
            return z0


class FairVAE(nn.Module):
    """Variational autoencoder with a target head and a sensitive-attribute adversary head.

    The encoder maps encoded features to ``(mu, logvar)``; the decoder reconstructs the features from ``z`` (and
    the one-hot sensitive value when ``decoder_conditions_on_s``); ``y_head`` predicts the target from ``z``;
    ``s_head`` predicts the sensitive value from ``[z, y]`` through a gradient-reversal layer (adversarial debiasing).

    Args:
        in_dim: Width of the encoded feature vector.
        latent_dim: Latent dimension.
        n_y: Number of classes (1 for regression).
        n_s: Number of sensitive groups.
        hidden_dim: Hidden width.
        dropout: Dropout rate.
        target_type: ``"classification"`` or ``"regression"``.
        use_causal_scm: Insert a :class:`LinearSCM` layer (ablation).
        decoder_conditions_on_s: Condition the decoder on the sensitive attribute.
    """

    def __init__(
        self,
        in_dim,
        latent_dim,
        n_y,
        n_s,
        hidden_dim=128,
        dropout=0.10,
        target_type="classification",
        use_causal_scm=False,
        decoder_conditions_on_s=False,
    ):
        super().__init__()
        self.init_kwargs = dict(
            in_dim=in_dim,
            latent_dim=latent_dim,
            n_y=n_y,
            n_s=n_s,
            hidden_dim=hidden_dim,
            dropout=dropout,
            target_type=target_type,
            use_causal_scm=use_causal_scm,
            decoder_conditions_on_s=decoder_conditions_on_s,
        )
        # True: decoder input is [z, one-hot(s)] (VFAE-style). The fairness losses then only need to remove s from z,
        # while s-dependent features (proxies) are reconstructed from s itself and stay consistent with it.
        self.decoder_conditions_on_s = bool(decoder_conditions_on_s)
        self.target_type = target_type
        self.n_y = n_y
        self.n_s = n_s
        self.y_condition_dim = n_y if target_type == "classification" else 1
        self.use_causal_scm = use_causal_scm

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.scm = LinearSCM(latent_dim) if use_causal_scm else None
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + (n_s if decoder_conditions_on_s else 0), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.y_head = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.SiLU(), nn.Dropout(0.20), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, n_y)
        )
        self.s_head = nn.Sequential(
            nn.Linear(latent_dim + self.y_condition_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, n_s),
        )

    def encode(self, x):
        """Return ``(mu, logvar)``; ``logvar`` is clamped to [-8, 8]."""
        h = self.encoder(x)
        return self.mu(h), torch.clamp(self.logvar(h), min=-8, max=8)

    def reparameterize(self, mu, logvar):
        """Sample ``z = mu + eps * exp(logvar / 2)``."""
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def causal_transform(self, z0):
        """Apply the SCM layer when enabled (identity otherwise)."""
        return self.scm(z0) if self.use_causal_scm else z0

    def s_onehot(self, s):
        """One-hot encoding of the sensitive index (``torch.func``-safe)."""
        return (s.long().unsqueeze(-1) == torch.arange(self.n_s, device=s.device)).float()

    def decode(self, z, s=None):
        """Reconstruct encoded features from ``z`` (``s`` is required for a conditioned decoder)."""
        if self.decoder_conditions_on_s:
            if s is None:
                raise ValueError("this model's decoder is conditioned on the sensitive attribute: pass s")
            z = torch.cat([z, self.s_onehot(s).view(z.shape[0], -1)], dim=1)
        return self.decoder(z)

    def y_condition(self, y_logits, y_true=None):
        """Label input of the adversary: one-hot true label in training, softmax prediction otherwise."""
        if self.target_type == "classification":
            if y_true is not None:  # equality form of one_hot: safe under torch.func.vmap
                return (y_true.long().unsqueeze(-1) == torch.arange(self.n_y, device=y_true.device)).float()
            return torch.softmax(y_logits, dim=1)
        return (y_true if y_true is not None else y_logits).float().view(-1, 1)

    def forward(self, x, alpha=1.0, y=None, s=None):
        """Encode, sample ``z``, decode, and run the target head and the gradient-reversed sensitive head."""
        mu, logvar = self.encode(x)
        z0 = self.reparameterize(mu, logvar)
        z = self.causal_transform(z0)
        recon = self.decode(z, s)
        y_logits = self.y_head(z)
        y_cond = self.y_condition(y_logits, y)
        s_logits = self.s_head(grad_reverse(torch.cat([z, y_cond], dim=1), alpha))
        return recon, y_logits, s_logits, mu, logvar, z
