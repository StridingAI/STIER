from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator
import cv2
import numpy as np
from stier.reconstruction.stereo_geometry import JOINT_NAMES
PREPROCESS_VERSION = "vitdet_rescale_2_fp32_v1"


@contextmanager
def official_source_imports(source_root: Path) -> Iterator[None]:
    sys.path.insert(0, str(source_root))
    try:
        yield
    finally:
        sys.path.pop(0)

def _tensor_values(value: Any) -> list[float]:
    return [float(item) for item in value.detach().cpu().flatten().tolist()]


def _point_map(points: Any, dimensions: int) -> dict[str, list[float]]:
    return {
        name: [float(points[index][axis]) for axis in range(dimensions)]
        for index, name in enumerate(JOINT_NAMES)
    }


def _side(value: Any) -> str:
    return "right" if float(value) >= 0.5 else "left"


def _project_full_image(points: Any, camera_translation: Any, focal_length: Any, image_size: Any) -> Any:
    import torch

    intrinsic = torch.eye(3, device=points.device, dtype=points.dtype)
    intrinsic[0, 0] = focal_length
    intrinsic[1, 1] = focal_length
    intrinsic[0, 2] = image_size[0] / 2.0
    intrinsic[1, 2] = image_size[1] / 2.0
    translated = points + camera_translation
    translated = translated / translated[..., -1:]
    return (intrinsic @ translated.T).T[..., :-1]


class WilorRuntime:
    def __init__(self, source_root: Path, checkpoint: Path, model_config: Path) -> None:
        self.source_root = source_root.resolve(strict=True)
        self.checkpoint = checkpoint.resolve(strict=True)
        self.model_config = model_config.resolve(strict=True)
        self.device_name = "cuda"
        self.batch_size = 16
        self.rescale_factor = 2.0
        self.model_version = f"wilor:{checkpoint.name}"
        self.preprocess_version = PREPROCESS_VERSION
        self.model = None
        self.model_cfg = None
        self.device = None
        self.detected_crop_calls = 0
        self.completed_crop_calls = 0
        self.model_load_seconds = 0.0
        self.detected_rgb_decode_seconds = 0.0
        self.completed_rgb_decode_seconds = 0.0
        self.detected_crop_inference_seconds = 0.0
        self.completed_crop_inference_seconds = 0.0
        self.gpu_seconds = 0.0

    def load(self) -> None:
        if self.model is not None:
            return
        started = time.perf_counter()
        import torch

        if self.device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        with official_source_imports(self.source_root):
            from wilor.models import load_wilor

            original = Path.cwd()
            os.chdir(self.source_root)
            try:
                model, model_cfg = load_wilor(
                    checkpoint_path=str(self.checkpoint),
                    cfg_path=str(self.model_config),
                )
            finally:
                os.chdir(original)
        self.device = torch.device(self.device_name)
        self.model = model.to(self.device).eval()
        self.model_cfg = model_cfg
        if self.device_name == "cuda":
            torch.cuda.synchronize()
        self.model_load_seconds += time.perf_counter() - started

    @staticmethod
    def _decode_image(image_path: Path) -> tuple[np.ndarray, float]:
        started = time.perf_counter()
        image = cv2.imread(str(image_path))
        elapsed = time.perf_counter() - started
        if image is None:
            raise RuntimeError(f"failed to read RGB frame: {image_path}")
        return image, elapsed

    def _prepare_batches(
        self,
        dataset_class: Any,
        image: np.ndarray,
        boxes: list[list[float]],
        right_flags: list[float],
    ) -> list[dict[str, Any]]:
        import torch

        started = time.perf_counter()
        dataset = dataset_class(
            self.model_cfg,
            image,
            np.asarray(boxes, dtype=np.float64),
            np.asarray(right_flags, dtype=np.float64),
            rescale_factor=self.rescale_factor,
            fp16=False,
        )
        batches = list(
            torch.utils.data.DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
            )
        )
        self.detected_crop_prepare_seconds += time.perf_counter() - started
        return batches

    def _infer_boxes(
        self,
        image: np.ndarray,
        boxes: list[list[float]],
        right_flags: list[float],
        scores: list[float],
        *,
        completed: bool,
        prepared_batches: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        import torch

        self.load()
        if self.device_name == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with official_source_imports(self.source_root):
            from wilor.datasets.vitdet_dataset import ViTDetDataset
            from wilor.utils import recursive_to
            from wilor.utils.renderer import cam_crop_to_full

            if prepared_batches is None:
                dataset = ViTDetDataset(
                    self.model_cfg,
                    image,
                    np.asarray(boxes, dtype=np.float64),
                    np.asarray(right_flags, dtype=np.float64),
                    rescale_factor=self.rescale_factor,
                    fp16=False,
                )
                batches = torch.utils.data.DataLoader(
                    dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=0,
                )
            else:
                batches = prepared_batches
            hands = []
            for host_batch in batches:
                batch = recursive_to(host_batch, self.device)
                with torch.no_grad():
                    output = self.model(batch)
                multiplier = 2 * batch["right"] - 1
                predicted_camera = output["pred_cam"]
                predicted_camera[:, 1] = multiplier * predicted_camera[:, 1]
                box_center = batch["box_center"].float()
                box_size = batch["box_size"].float()
                image_size = batch["img_size"].float()
                focal = self.model_cfg.EXTRA.FOCAL_LENGTH / self.model_cfg.MODEL.IMAGE_SIZE * image_size.max()
                camera_translation = cam_crop_to_full(
                    predicted_camera, box_center, box_size, image_size, focal
                )
                for item in range(batch["img"].shape[0]):
                    person_id = int(batch["personid"][item].detach().cpu().item())
                    right = float(batch["right"][item].detach().cpu().item())
                    joints = output["pred_keypoints_3d"][item].clone()
                    joints[:, 0] = (2 * right - 1) * joints[:, 0]
                    translation = camera_translation[item]
                    joints_camera = joints + translation
                    joints_2d = _project_full_image(joints, translation, focal, image_size[item])
                    hands.append(
                        {
                            "side": _side(right),
                            "score": scores[person_id],
                            "status": "candidate",
                            "person_id": person_id,
                            "detection_index": person_id,
                            "detector_bbox_xyxy": deepcopy(boxes[person_id]),
                            "detector_bbox_source": (
                                "track_gap_bbox_completion" if completed else "tracked_roi"
                            ),
                            "detector_score": scores[person_id],
                            "joints_3d": _point_map(joints_camera.detach().cpu().numpy(), 3),
                            "joints_2d": _point_map(joints_2d.detach().cpu().numpy(), 2),
                            "quality": {
                                "source": "official_wilor",
                                "camera_translation": _tensor_values(translation),
                                "focal_length_px": float(focal.detach().cpu().item()),
                                "image_size": _tensor_values(image_size[item]),
                                "box_center": _tensor_values(box_center[item]),
                                "box_size": _tensor_values(box_size[item]),
                                "rescale_factor": self.rescale_factor,
                            },
                            "failure_reasons": [],
                        }
                    )
            if self.device_name == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            self.gpu_seconds += elapsed
        if completed:
            self.completed_crop_calls += len(boxes)
            self.completed_crop_inference_seconds += elapsed
        else:
            self.detected_crop_calls += len(boxes)
            self.detected_crop_inference_seconds += elapsed
        return hands

    def infer_completed_crop(self, request: dict[str, Any]) -> dict[str, Any] | None:
        started = time.perf_counter()
        image = cv2.imread(str(request["rgb_frame"]))
        self.completed_rgb_decode_seconds += time.perf_counter() - started
        if image is None:
            return None
        side = request["side"]
        right = 1.0 if side == "right" else 0.0
        hands = self._infer_boxes(
            image,
            [request["bbox_xyxy"]],
            [right],
            [1.0],
            completed=True,
        )
        if len(hands) != 1:
            return None
        return hands[0]

    def release(self) -> None:
        """Release loaded inference models after all crop requests are cached."""
        self.model = None
        self.model_cfg = None
        self.device = None
        if self.device_name == "cuda":
            import gc
            import torch

            gc.collect()
            torch.cuda.empty_cache()

    def metrics(self) -> dict[str, Any]:
        return {
            "tracked_crops": self.detected_crop_calls,
            "completed_crops": self.completed_crop_calls,
            "model_load_seconds": self.model_load_seconds,
            "gpu_seconds": self.gpu_seconds,
        }
