"""Per-camera decoded frames with independent native object-memory slots."""

from contextlib import contextmanager
from types import MethodType


class SharedFramePredictor:
    def __init__(self, model, frames):
        self.model = model
        self.template = model.init_state(
            str(frames),
            offload_video_to_cpu=True,
            offload_state_to_cpu=False,
            async_loading_frames=False,
        )

    def __getattr__(self, name):
        return getattr(self.model, name)

    def init_state(self, *_args, **_kwargs):
        state = {
            key: type(value)() if isinstance(value, (dict, list)) else value
            for key, value in self.template.items()
        }
        state["images"] = self.template["images"]
        return state

    @contextmanager
    def image_feature_scope(self):
        original = self.model._get_image_feature
        shared = dict(self.template["cached_features"])

        def feature(_model, state, frame_idx, batch_size):
            if frame_idx in shared:
                state["cached_features"] = {frame_idx: shared[frame_idx]}
            result = original(state, frame_idx, batch_size)
            shared.clear()
            shared[frame_idx] = state["cached_features"][frame_idx]
            return result

        self.model._get_image_feature = MethodType(feature, self.model)
        try:
            yield
        finally:
            del self.model._get_image_feature
