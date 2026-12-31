import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.video import make_video


class VideoExportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.frames = Path(directory.name) / "trial frames"
        self.frames.mkdir()
        self.frame = self.frames / "0001.png"
        self.frame.touch()

    @patch("utils.video.subprocess.run", side_effect=subprocess.CalledProcessError(1, "ffmpeg"))
    def test_failure_keeps_frames(self, encode):
        with self.assertRaises(subprocess.CalledProcessError):
            make_video(self.frame)
        self.assertTrue(self.frame.exists())
        self.assertIn("-xerror", encode.call_args[0][0])

    @patch("utils.video.subprocess.run")
    def test_cleanup_preserves_other_files(self, encode):
        metadata = self.frames / "poses.json"
        metadata.touch()
        make_video(self.frame)
        self.assertFalse(self.frame.exists())
        self.assertTrue(metadata.exists())
        self.assertTrue(encode.call_args[1]["check"])
        self.assertIn(str(self.frames) + ".mp4", encode.call_args[0][0])

    @patch("utils.video.subprocess.run")
    def test_keep_frames_option(self, encode):
        make_video(self.frame, delete_imgs=False)
        self.assertTrue(self.frame.exists())
