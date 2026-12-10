# Native Fisheye624 input

Start with the [sequence template](sequence.json) and fill in each view's
image dimensions, `K`, and `T_b_c` from your calibration. For a native
Fisheye624 view, set `distortion_model` to `"fisheye624"` and supply the 15
native `projection_params`. Set `R_camera_from_native` to the 3-by-3 rotation
from native rays to the calibrated optical frame. Use the identity rotation
when those frames coincide.

Install the camera libraries in the backend environment.

```sh
python -m pip install projectaria-tools==2.3.0 \
  'git+https://github.com/facebookresearch/hand_tracking_toolkit.git@1aed9608616f62b6468c9c1a1042d60e9c210c70'
```
