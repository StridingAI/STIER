"""Bounded CPU frame storage for the shared EfficientTAM predictor."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path


class BoundedJpegFrames:
    LOOKAHEAD = 4
    CACHE_SIZE = 8

    def __init__(self, folder, image_size, mean, std, executor):
        import torch
        from efficient_track_anything.utils.misc import _load_img_as_tensor

        self.paths = sorted(folder.glob("*.jpg"), key=lambda path: int(path.stem))
        self.image_size = image_size
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.decode = _load_img_as_tensor
        self.executor = executor
        self.cache = OrderedDict()
        self.pending = {}
        self.peak = 0
        self.cache[0], self.height, self.width = self._load(0)
        self._prefetch(0)

    def _load(self, index):
        image, height, width = self.decode(self.paths[index], self.image_size)
        image = image.to(self.mean.dtype)
        image -= self.mean
        image /= self.std
        return image, height, width

    def _prefetch(self, index):
        ahead = range(index + 1, min(len(self), index + 1 + self.LOOKAHEAD))
        for key, task in list(self.pending.items()):
            if key not in ahead and (task.done() or task.cancel()):
                del self.pending[key]
        for key in ahead:
            if len(self.pending) == self.LOOKAHEAD:
                break
            if key not in self.cache and key not in self.pending:
                self.pending[key] = self.executor.submit(self._load, key)
        self.peak = max(self.peak, len(self.cache) + len(self.pending))

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index not in self.cache:
            task = self.pending.pop(index, None)
            image, height, width = task.result() if task is not None else self._load(index)
            if (height, width) != (self.height, self.width):
                raise ValueError(f"Camera frame dimensions changed at {self.paths[index]}")
            if len(self.cache) == self.CACHE_SIZE:
                self.cache.popitem(last=False)
            self.cache[index] = image
        self.cache.move_to_end(index)
        self._prefetch(index)
        return self.cache[index]

    def __len__(self):
        return len(self.paths)


@contextmanager
def shared_predictor_with_bounded_frames(predictor, folder, shared_type):
    native = import_module(type(predictor).__module__)
    original = native.load_video_frames
    with ThreadPoolExecutor(max_workers=1) as executor:
        frames = None

        def load_frames(video_path, image_size, offload_video_to_cpu,
                        img_mean=(0.485, 0.456, 0.406), img_std=(0.229, 0.224, 0.225),
                        async_loading_frames=False, compute_device=None):
            nonlocal frames
            if Path(video_path) != folder or not offload_video_to_cpu or async_loading_frames:
                raise ValueError("EfficientTAM requires the selected camera's CPU-resident frames")
            frames = BoundedJpegFrames(folder, image_size, img_mean, img_std, executor)
            return frames, frames.height, frames.width

        # Replace the native loader only while building the shared camera state.
        native.load_video_frames = load_frames
        try:
            shared = shared_type(predictor, folder)
        finally:
            native.load_video_frames = original
        yield shared, frames
