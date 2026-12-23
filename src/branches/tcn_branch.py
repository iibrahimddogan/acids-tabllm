"""Temporal Convolutional Network (TCN) branch for sequential numeric data (Part 1)."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler


class TemporalBlock(nn.Module):
    """Residual dilated 1D convolution block preserving sequence length."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.out_relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.relu1(self.conv1(x)))
        out = self.drop2(self.relu2(self.conv2(out)))
        return self.out_relu(out + self.residual(x))


class TCNEncoder(nn.Module):
    """Multi-layer TCN encoder returning fixed-size temporal embeddings."""

    def __init__(
        self,
        input_size: int,
        hidden_channels: int = 64,
        output_dim: int = 32,
        kernel_size: int = 3,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i in range(num_layers):
            in_ch = input_size if i == 0 else hidden_channels
            out_ch = output_dim if i == num_layers - 1 else hidden_channels
            dilation = 2**i
            layers.append(
                TemporalBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, F, T) -> network output: (B, output_dim, T)
        seq_out = self.network(x)
        return seq_out[:, :, -1]


def build_entity_windows(
    X_num: np.ndarray,
    entity_ids: np.ndarray,
    window_size: int = 10,
) -> np.ndarray:
    """Build (N, F, T) sliding windows strictly within each entity boundary.

    Assumes rows are already sorted by `(entity_id, timestamp)`. For the first
    steps of an entity where history < `window_size`, the earliest step of that
    entity is repeated on the left so vehicles/sessions never leak into each other.
    """
    n_samples, n_features = X_num.shape
    windows = np.empty((n_samples, n_features, window_size), dtype=np.float32)

    # Identify contiguous entity runs (safe because dataset is sorted by entity_id)
    run_starts = [0]
    for i in range(1, n_samples):
        if entity_ids[i] != entity_ids[i - 1]:
            run_starts.append(i)
    run_starts.append(n_samples)

    for start, end in zip(run_starts[:-1], run_starts[1:]):
        entity_seq = X_num[start:end]  # (L, F)
        seq_len = end - start
        pad = np.repeat(entity_seq[:1], window_size - 1, axis=0)
        padded = np.vstack([pad, entity_seq])  # (L + W - 1, F)
        for offset in range(seq_len):
            win = padded[offset : offset + window_size]  # (W, F)
            windows[start + offset] = win.T

    return windows


class TCNAutoencoder(nn.Module):
    """Self-supervised TCN autoencoder for leak-free temporal representation learning."""

    def __init__(
        self,
        input_size: int,
        window_size: int,
        hidden_channels: int = 64,
        output_dim: int = 32,
        kernel_size: int = 3,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.window_size = window_size
        self.encoder = TCNEncoder(
            input_size=input_size,
            hidden_channels=hidden_channels,
            output_dim=output_dim,
            kernel_size=kernel_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.decoder = nn.Sequential(
            nn.Linear(output_dim, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, input_size * window_size),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z).view(-1, self.input_size, self.window_size)
        return z, recon


class TCNFeatureExtractor:
    """Leak-free, self-supervised TCN feature extractor (fits strictly on `train_idx`)."""

    def __init__(
        self,
        window_size: int = 10,
        hidden_channels: int = 64,
        output_dim: int = 32,
        kernel_size: int = 3,
        num_layers: int = 3,
        dropout: float = 0.1,
        batch_size: int = 1024,
        epochs: int = 10,
        lr: float = 1e-3,
        max_train_windows: int = 250_000,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.window_size = window_size
        self.hidden_channels = hidden_channels
        self.output_dim = output_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.max_train_windows = max_train_windows
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def extract(
        self,
        X_num: np.ndarray,
        entity_ids: np.ndarray,
        train_idx: np.ndarray,
    ) -> np.ndarray:
        """Fit StandardScaler and self-supervised TCN on `train_idx` only, then encode all."""
        if X_num.ndim != 2 or X_num.shape[1] == 0:
            raise ValueError(f"Expected 2D non-empty numeric matrix, got {X_num.shape}")

        scaler = StandardScaler()
        scaler.fit(X_num[train_idx])
        X_scaled = scaler.transform(X_num).astype(np.float32)

        windows = build_entity_windows(X_scaled, entity_ids, window_size=self.window_size)

        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        ae = TCNAutoencoder(
            input_size=X_num.shape[1],
            window_size=self.window_size,
            hidden_channels=self.hidden_channels,
            output_dim=self.output_dim,
            kernel_size=self.kernel_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        if self.epochs > 0:
            rng = np.random.default_rng(self.seed)
            if len(train_idx) > self.max_train_windows:
                fit_indices = rng.choice(train_idx, size=self.max_train_windows, replace=False)
            else:
                fit_indices = train_idx.copy()

            optimizer = torch.optim.Adam(ae.parameters(), lr=self.lr)
            criterion = nn.MSELoss()
            ae.train()
            first_loss = 0.0
            last_loss = 0.0
            for epoch in range(self.epochs):
                rng.shuffle(fit_indices)
                epoch_loss = 0.0
                n_batches = 0
                for start in range(0, len(fit_indices), self.batch_size):
                    idx_batch = fit_indices[start : start + self.batch_size]
                    batch = torch.from_numpy(windows[idx_batch]).to(self.device)
                    optimizer.zero_grad()
                    _, recon = ae(batch)
                    loss = criterion(recon, batch)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += float(loss.item())
                    n_batches += 1
                avg_loss = epoch_loss / max(1, n_batches)
                if epoch == 0:
                    first_loss = avg_loss
                last_loss = avg_loss
            print(
                f"[TCN train] seed={self.seed} | train_windows={len(fit_indices)} | "
                f"epochs={self.epochs} | recon_mse: {first_loss:.4f} -> {last_loss:.4f}"
            )

        ae.eval()
        out = np.empty((len(X_num), self.output_dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(windows), self.batch_size):
                end = min(start + self.batch_size, len(windows))
                batch = torch.from_numpy(windows[start:end]).to(self.device)
                out[start:end] = ae.encoder(batch).float().cpu().numpy()

        if not np.isfinite(out).all():
            raise RuntimeError("TCN embeddings contain NaN or Inf values.")
        return out
