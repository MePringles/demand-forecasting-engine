"""
LSTM-based demand forecaster using PyTorch.

Architecture:
  Input  -> LSTM (2 layers, hidden=64) -> Dropout(0.2) -> Linear(1)

The model is trained on sliding windows of `sequence_length` days to
predict the next day's demand. At inference time, forecasting is done
autoregressively: each predicted value is fed back as the next input.

Normalisation is handled internally with MinMaxScaler so callers work
in the original demand units.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from typing import Optional


# ─── PyTorch Module ──────────────────────────────────────────────────────────

class _LSTMNet(nn.Module):
    """Stacked LSTM with a single linear output head."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        # Take the output of the last time step
        return self.fc(out[:, -1, :])


# ─── Forecaster ──────────────────────────────────────────────────────────────

class LSTMForecaster:
    """
    LSTM demand forecaster with internal normalisation.

    Usage
    -----
    forecaster = LSTMForecaster()
    forecaster.fit(train_series, epochs=50)
    preds = forecaster.predict(steps=90)
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        sequence_length: int = 30,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length

        self._model: Optional[_LSTMNet] = None
        self._scaler = MinMaxScaler(feature_range=(0, 1))
        self._last_sequence: Optional[np.ndarray] = None  # scaled, shape (seq_len, 1)

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── helpers ──────────────────────────────────────────────────────────────

    def _build_sequences(
        self, scaled: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slide a window over scaled data to create (X, y) pairs."""
        X, y = [], []
        for i in range(len(scaled) - self.sequence_length):
            X.append(scaled[i : i + self.sequence_length])
            y.append(scaled[i + self.sequence_length])
        X_t = torch.tensor(np.array(X), dtype=torch.float32)   # (N, seq, 1)
        y_t = torch.tensor(np.array(y), dtype=torch.float32)   # (N, 1)
        return X_t, y_t

    # ── public API ───────────────────────────────────────────────────────────

    def fit(
        self,
        train_series: np.ndarray,
        epochs: int = 50,
        lr: float = 0.001,
        batch_size: int = 32,
    ) -> "LSTMForecaster":
        """
        Train the LSTM on a univariate demand series.

        Parameters
        ----------
        train_series : array-like — daily demand values (1-D)
        epochs       : int — training epochs (default 50)
        lr           : float — Adam learning rate (default 0.001)
        batch_size   : int — mini-batch size (default 32)
        """
        values = np.array(train_series, dtype=float).reshape(-1, 1)
        scaled = self._scaler.fit_transform(values)  # (N, 1)

        X, y = self._build_sequences(scaled)
        X, y = X.to(self._device), y.to(self._device)

        self._model = _LSTMNet(
            self.input_size, self.hidden_size, self.num_layers
        ).to(self._device)

        optimiser = torch.optim.Adam(self._model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        dataset = torch.utils.data.TensorDataset(X, y)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        self._model.train()
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimiser.zero_grad()
                pred = self._model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * len(xb)

            epoch_loss /= len(X)
            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:>3}/{epochs}  loss={epoch_loss:.6f}")

        # Store the last window for autoregressive prediction
        self._last_sequence = scaled[-self.sequence_length :].copy()  # (seq_len, 1)
        return self

    def predict(self, steps: int) -> np.ndarray:
        """
        Autoregressively forecast `steps` days ahead.

        Each predicted value is appended to the rolling window and fed
        back as the next input — this mimics real deployment conditions.

        Parameters
        ----------
        steps : int — number of days to forecast

        Returns
        -------
        np.ndarray of shape (steps,) in the original demand scale
        """
        if self._model is None or self._last_sequence is None:
            raise RuntimeError("Call fit() before predict().")

        self._model.eval()
        sequence = self._last_sequence.copy()   # (seq_len, 1)
        predictions_scaled = []

        with torch.no_grad():
            for _ in range(steps):
                x = torch.tensor(
                    sequence.reshape(1, self.sequence_length, 1),
                    dtype=torch.float32,
                ).to(self._device)
                pred = self._model(x).cpu().numpy().flatten()[0]
                predictions_scaled.append(pred)
                # Slide window
                sequence = np.append(sequence[1:], [[pred]], axis=0)

        predictions_scaled_arr = np.array(predictions_scaled).reshape(-1, 1)
        predictions = self._scaler.inverse_transform(predictions_scaled_arr).flatten()
        return predictions
