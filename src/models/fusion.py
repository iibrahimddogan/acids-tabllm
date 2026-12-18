"""Multi-branch embedding normalization and fusion (Part 2 — Kişi 2)."""

import numpy as np


def fuse_embeddings(
    train_branches: list[np.ndarray],
    test_branches: list[np.ndarray],
    mode: str = "concat",
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize (fit on train only!) and fuse embeddings from 2 or 3 branches.

    Args:
        train_branches: List of `(N_train, D_i)` float32 arrays.
        test_branches: List of `(N_test, D_i)` float32 arrays.
        mode: `"concat"` (zorunlu temel yöntem) veya `"attention"` (isteğe bağlı).

    Returns:
        `(X_train_fused, X_test_fused)` as float32 arrays.
    """
    raise NotImplementedError(
        "Kişi 2 görevi: Her kolu yalnızca train üzerinden normalize edip birleştiren "
        "fuse_embeddings() fonksiyonunu yazın (isteğe bağlı attention modu eklenebilir)."
    )
