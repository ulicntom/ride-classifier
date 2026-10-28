import logging
import math
from pathlib import Path
from typing import Sequence

import torch

from bike_classifier.ml.model import BikeH3Classifier, encode_h3_sequence

logger = logging.getLogger(__name__)


class BikePredictor:
    """
    Loads the bundled PyTorch checkpoint from `data/models/model_latest.pt`,
    automatically hot-reloads when a newer checkpoint is promoted on disk,
    and executes single-ride inference for `IngestionService`.
    """

    def __init__(self, model_path: Path, device: str = "cpu"):
        self.model_path = Path(model_path)
        self.device = torch.device(device)

        self._last_mtime: float | None = None
        self._model: BikeH3Classifier | None = None
        self._model_version: str = "uninitialized"
        self._vocab: dict[str, int] = {}
        self._target_classes: dict[str, int] = {}
        self._idx_to_bike: dict[int, str] = {}
        self._kin_mean: torch.Tensor | None = None
        self._kin_std: torch.Tensor | None = None

        self._check_and_reload()

    @property
    def model_version(self) -> str:
        return self._model_version

    def is_ready(self) -> bool:
        """Returns True if a valid model checkpoint is loaded in memory."""
        self._check_and_reload()
        return self._model is not None

    def _check_and_reload(self) -> None:
        """
        Checks `model_path` modification time and reloads the checkpoint bundle
        if the file was created or updated since the last load.
        """
        if not self.model_path.exists():
            return

        try:
            current_mtime = self.model_path.stat().st_mtime
        except OSError as exc:
            logger.warning("Could not stat checkpoint at %s: %s", self.model_path, exc)
            return

        if self._model is not None and self._last_mtime == current_mtime:
            return

        try:
            bundle = torch.load(
                self.model_path,
                map_location=self.device,
                weights_only=True,
            )

            hyperparams: dict[str, int | float] = bundle["model_hyperparams"]
            model = BikeH3Classifier(
                vocab_size=int(hyperparams["vocab_size"]),
                kinematic_dim=int(hyperparams["kinematic_dim"]),
                kin_hidden_dim=int(hyperparams["kin_hidden_dim"]),
                h3_embed_dim=int(hyperparams["h3_embed_dim"]),
                fusion_hidden_dim=int(hyperparams["fusion_hidden_dim"]),
                num_classes=int(hyperparams["num_classes"]),
                dropout_p=float(hyperparams["dropout_p"]),
                modality_dropout_p=float(hyperparams["modality_dropout_p"]),
            )
            model.load_state_dict(bundle["model_state_dict"])
            model.to(self.device)
            model.eval()

            kin_mean_list: list[float] = bundle["kinematic_mean"]
            kin_std_list: list[float] = bundle["kinematic_std"]
            if len(kin_mean_list) != 8 or len(kin_std_list) != 8:
                raise ValueError(
                    f"Expected 8 kinematic scaling stats, got {len(kin_mean_list)} and {len(kin_std_list)}."
                )

            target_classes: dict[str, int] = bundle["target_classes"]
            idx_to_bike: dict[int, str] = {int(idx): name for name, idx in target_classes.items()}

            self._kin_mean = torch.tensor(
                kin_mean_list, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            # Clamp near-zero standard deviations to 1.0 to avoid division by zero
            safe_std = [s if abs(s) > 1e-6 else 1.0 for s in kin_std_list]
            self._kin_std = torch.tensor(
                safe_std, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            self._vocab = dict(bundle["h3_vocab"])
            self._target_classes = dict(target_classes)
            self._idx_to_bike = idx_to_bike
            self._model_version = str(bundle["model_version"])
            self._model = model
            self._last_mtime = current_mtime

            logger.info(
                "Loaded checkpoint %s from %s (vocab_size=%d, classes=%d)",
                self._model_version,
                self.model_path.name,
                len(self._vocab),
                len(self._idx_to_bike),
            )
        except Exception as exc:
            logger.error("Failed to load checkpoint from %s: %s", self.model_path, exc)

    def _compute_probabilities(
        self,
        kinematic_8d: Sequence[float],
        h3_cells: Sequence[str],
    ) -> torch.Tensor:
        """
        Validates inputs, applies standardization and H3 encoding, and returns
        a 2D softmax probability tensor of shape `(1, num_classes)`.
        """
        self._check_and_reload()
        if self._model is None or self._kin_mean is None or self._kin_std is None:
            raise RuntimeError("Model checkpoint not found or predictor not ready")

        if len(kinematic_8d) != 8:
            raise ValueError(
                f"Expected kinematic_8d to have 8 floats, received {len(kinematic_8d)}."
            )

        clean_kin = [float(val) for val in kinematic_8d]
        if not all(math.isfinite(val) for val in clean_kin):
            raise ValueError(f"kinematic_8d contains non-finite values: {clean_kin}")

        kin_tensor = torch.tensor(
            clean_kin, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        kin_norm = (kin_tensor - self._kin_mean) / self._kin_std

        encoded_h3 = encode_h3_sequence(h3_cells, self._vocab)
        flat_h3_ids = torch.tensor(encoded_h3, dtype=torch.long, device=self.device)
        offsets = torch.tensor([0], dtype=torch.long, device=self.device)

        self._model.eval()
        with torch.no_grad():
            logits = self._model(kin_norm, flat_h3_ids, offsets)
            probs = torch.softmax(logits, dim=1)

        return probs

    def predict(
        self,
        kinematic_8d: list[float],
        h3_cells: list[str],
    ) -> tuple[str, float, str]:
        """
        Satisfies `PredictorProtocol`.
        Returns `(predicted_bike_name, round(confidence, 4), model_version)`.
        """
        probs = self._compute_probabilities(kinematic_8d, h3_cells)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_idx].item())
        predicted_bike = self._idx_to_bike[pred_idx]

        return predicted_bike, round(confidence, 4), self._model_version

    def predict_probabilities(
        self,
        kinematic_8d: list[float],
        h3_cells: list[str],
    ) -> dict[str, float]:
        """
        Returns a dictionary mapping each canonical bike name to its softmax probability,
        sorted from highest probability to lowest.
        """
        probs_1d = self._compute_probabilities(kinematic_8d, h3_cells).squeeze(0)
        raw_map = {
            self._idx_to_bike[idx]: round(float(probs_1d[idx].item()), 4)
            for idx in range(len(self._idx_to_bike))
        }
        return dict(sorted(raw_map.items(), key=lambda item: item[1], reverse=True))
