from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from stier.qwen_input import upright_image, upright_turns


class QwenInputTest(unittest.TestCase):
    def test_camera_calibration_selects_quarter_turns(self):
        self.assertEqual(upright_turns({}), 0)
        for turns, (cosine, sine) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
            calibration = {"R_camera_from_native": [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]}
            with self.subTest(turns=turns):
                self.assertEqual(upright_turns(calibration), turns)
        pitched = {"R_camera_from_native": [[1, 0, 0], [0, 0, -1], [0, 1, 0]]}
        self.assertEqual(upright_turns(pitched), 0)

    def test_candidate_stays_on_the_same_pixels_after_rotation(self):
        candidate = {"id": "H1", "box_xyxy": [1, 0, 3, 1]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "source.png"
            source = Image.new("L", (5, 3))
            source.paste(255, tuple(candidate["box_xyxy"]))
            source.save(path)
            for turns in range(4):
                with self.subTest(turns=turns), upright_image(str(path), [candidate], turns) as (evidence, boxes):
                    with Image.open(evidence) as image:
                        self.assertEqual(image.getbbox(), tuple(boxes[0]["box_xyxy"]))
                    self.assertEqual(boxes[0]["id"], "H1")
                    self.assertEqual(candidate["box_xyxy"], [1, 0, 3, 1])
