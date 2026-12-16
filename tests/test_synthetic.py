"""Check brightness drift using a generated five-second clip, without any fixtures."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2


def frame_means(path: Path) -> list[float]:
    capture = cv2.VideoCapture(str(path))
    values = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            values.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
    finally:
        capture.release()
    return values


class ColorMatchTest(unittest.TestCase):
    def test_linear_drift(self):
        script = Path(__file__).resolve().parents[1] / "sequence_color_match.py"
        with tempfile.TemporaryDirectory() as workdir:
            source = Path(workdir) / "drift.mp4"
            output = Path(workdir) / "stable.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
                "-i", "smptebars=size=320x240:rate=24:duration=5",
                "-vf", "eq=brightness='-0.10+0.20*t/5':eval=frame",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
            ], check=True)
            subprocess.run([sys.executable, str(script), "-o", str(output), str(source)],
                           cwd=workdir, check=True)
            before, after = frame_means(source), frame_means(output)
            self.assertEqual(len(before), 120)
            self.assertEqual(len(after), len(before))
            original = max(before) - min(before)
            corrected = max(after) - min(after)
            print(f"Frame mean range (0–255): {original:.2f} -> {corrected:.2f}")
            self.assertGreater(original, 30)
            self.assertLess(corrected, original / 2)
            # A flat black or white output must not count as a success.
            self.assertLess(abs(sum(before) - sum(after)) / len(before), 25)


if __name__ == "__main__":
    unittest.main()
