import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from multiphys.process_data import process_videos


@unittest.skipUnless(shutil.which('ffmpeg'), 'requires ffmpeg')
class ProcessVideosTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)
        subject = Path('data/videos/chi3d/train/s02')
        self.video = subject / 'videos' / 'Hug 5.mp4'
        self.frames = subject / 'images' / 'Hug_5'
        self.video.parent.mkdir(parents=True)

    def test_preserve_fractional_rate_frame_indices(self):
        subprocess.run([
            'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=64x48:r=30000/1001',
            '-frames:v', '150', '-c:v', 'mpeg4', str(self.video),
        ], check=True)
        process_videos.main()
        self.assertEqual(sorted(p.name for p in self.frames.glob('*.jpg')),
                         [f'{i:06d}.jpg' for i in range(1, 151)])

    def test_failed_extraction_does_not_block_retry(self):
        self.video.write_bytes(b'invalid video')
        with self.assertRaises(subprocess.CalledProcessError):
            process_videos.main()
        self.assertFalse(self.frames.exists())
