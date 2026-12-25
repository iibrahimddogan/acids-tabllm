"""VAE-based feature selector per Algorithm 2 in Frimpong et al. 2025 (Part 2 — Kişi 2)."""

import numpy as np
import torch
import torch.nn as nn

_ENCODE_BATCH = 65_536


class _VAE(nn.Module):
    """One-hidden-layer encoder and decoder ("lightweight" in the paper, sizes unstated)."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.log_sigma = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.log_sigma(h).clamp(-10.0, 10.0)


class VAEFeatureSelector:
    """Variational Autoencoder (VAE) latent feature selector.

    Referans makale Algorithm 2 parametreleri:
    - `latent_dim = 32`, `epochs = 50`, `batch_size = 128`, `lr = 0.001` (Adam)
    - Eğitim yalnızca `X_train` üzerinde yapılır.
    - Önem skoru: `Imp[i] = Var(mu_i) + mean(exp(log_sigma_i))` ile en iyi `top_k`
      gizli boyut seçilir.

    The paper does not state the hidden width (64 here) or any input scaling; inputs
    are z-scored with train statistics so the unit-variance Gaussian likelihood fits.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        top_k: int = 16,
        epochs: int = 50,
        batch_size: int = 128,
        lr: float = 1e-3,
        seed: int = 42,
        hidden_dim: int = 64,
        device: str | None = None,
    ) -> None:
        if not 1 <= top_k <= latent_dim:
            raise ValueError(f"top_k must be in [1, {latent_dim}], got {top_k}")
        self.latent_dim = latent_dim
        self.top_k = top_k
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: _VAE | None = None

    def fit(self, X_train: np.ndarray) -> "VAEFeatureSelector":
        """Train VAE on `X_train` and compute top-k latent dimension indices."""
        self._mean = X_train.mean(axis=0, dtype=np.float64)
        std = X_train.std(axis=0, dtype=np.float64)
        self._std = np.where(std < 1e-6, 1.0, std)
        X = torch.from_numpy(self._scale(X_train)).to(self.device)

        with torch.random.fork_rng():
            torch.manual_seed(self.seed)
            model = _VAE(X.shape[1], self.hidden_dim, self.latent_dim).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
            self.loss_history_: list[float] = []
            for _ in range(self.epochs):
                order = torch.randperm(len(X), device=self.device)
                epoch_loss = torch.zeros((), device=self.device)
                for idx in order.split(self.batch_size):
                    batch = X[idx]
                    mu, log_sigma = model.encode(batch)
                    z = mu + log_sigma.exp() * torch.randn_like(mu)
                    recon = 0.5 * (model.decoder(z) - batch).pow(2).sum()
                    kl = 0.5 * (mu.pow(2) + (2 * log_sigma).exp() - 2 * log_sigma - 1).sum()
                    loss = (recon + kl) / len(batch)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.detach() * len(batch)
                self.loss_history_.append(float(epoch_loss) / len(X))
        if not np.isfinite(self.loss_history_[-1]):
            raise RuntimeError("VAE training diverged (non-finite loss).")

        self._model = model.eval()
        mu, sigma = self._encode(X_train)
        self.importance_ = mu.var(axis=0, dtype=np.float64) + sigma.mean(axis=0, dtype=np.float64)
        self.selected_ = np.argsort(-self.importance_, kind="stable")[: self.top_k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Encode `X` with the trained encoder and return top-k latent features (means)."""
        if self._model is None:
            raise RuntimeError("Call fit() before transform().")
        return self._encode(X)[0][:, self.selected_]

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return ((X - self._mean) / self._std).astype(np.float32)

    @torch.no_grad()
    def _encode(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = np.empty((len(X), self.latent_dim), dtype=np.float32)
        sigma = np.empty_like(mu)
        for start in range(0, len(X), _ENCODE_BATCH):
            stop = start + _ENCODE_BATCH
            batch = torch.from_numpy(self._scale(X[start:stop])).to(self.device)
            m, log_s = self._model.encode(batch)
            mu[start:stop] = m.cpu().numpy()
            sigma[start:stop] = log_s.exp().cpu().numpy()
        return mu, sigma
