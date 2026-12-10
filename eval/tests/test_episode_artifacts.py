"""Exercise independent per-trial output switches without Habitat."""

from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'vln'))
from episode_artifacts import EpisodeArtifacts


class RGB(bytes):
    shape = (16, 16, 3)

    def __getitem__(self, index):
        return self

    def copy(self, order):
        return self


class ArtifactTests(unittest.TestCase):
    def test_replay_clears_only_its_own_uncommitted_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old_video = root / "video/eval/success/replay.mp4"
            old_metadata = root / "metadata/success/replay.json"
            completed = root / "metadata/success/completed.json"
            for path in (old_video, old_metadata, completed):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("artifact")
            artifacts = EpisodeArtifacts(root, save_video=False, save_metadata=False)
            artifacts.start("replay", "Go forward")
            artifacts.finish(0, "step_limit", {})
            self.assertFalse(old_video.exists())
            self.assertFalse(old_metadata.exists())
            self.assertTrue(completed.exists())

    def test_video_and_metadata_are_independent_and_use_relative_paths(self):
        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b'video')
            return Mock(wait=Mock(return_value=0))

        for save_video, save_metadata in product((False, True), repeat=2):
            with self.subTest(video=save_video, metadata=save_metadata), TemporaryDirectory() as directory:
                root = Path(directory)
                artifacts = EpisodeArtifacts(root, save_video=save_video, save_metadata=save_metadata)
                artifacts.start('one', 'Go forward', 1, 2)
                try:
                    with patch('episode_artifacts.subprocess.Popen', side_effect=encode) as ffmpeg, \
                            patch.dict(sys.modules, {'imageio_ffmpeg': SimpleNamespace(get_ffmpeg_exe=lambda: 'ffmpeg')}):
                        if artifacts.save_video:
                            artifacts.write_frame(RGB(16 * 16 * 3))
                        if artifacts.save_metadata:
                            artifacts.record_output([0, 0], 'forward', 'stop', distance=float('inf'))
                            artifacts.record_action(1, 1, 'fallback', 2.0)
                        artifacts.finish(0, 'step_limit', {'success': 0, 'ne': float('nan')})
                    self.assertEqual(ffmpeg.call_count, int(save_video))
                    self.assertEqual(list(root.rglob('*.mp4')), [root / 'video/eval/failure/one_1.mp4'] if save_video else [])
                    metadata = root / 'metadata/failure/one_1.json'
                    self.assertEqual(list(root.rglob('*.json')), [metadata] if save_metadata else [])
                    if save_metadata:
                        trace = json.loads(metadata.read_text())
                        self.assertIsNone(trace['metrics']['ne'])
                        self.assertEqual(trace['outputs'][0]['distance_to_goal_m'], 'Infinity')
                        self.assertEqual(trace.get('video_path'), 'video/eval/failure/one_1.mp4' if save_video else None)
                finally:
                    artifacts.close()


if __name__ == '__main__':
    unittest.main()
