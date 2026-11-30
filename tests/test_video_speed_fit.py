import unittest
from unittest import mock

from refit import video_speed_fit


class VideoWorkerCountTests(unittest.TestCase):
    def test_caps_workers_on_many_core_machines(self):
        with mock.patch.object(video_speed_fit.os, "cpu_count", return_value=12):
            self.assertEqual(video_speed_fit.video_worker_count(), video_speed_fit.MAX_VIDEO_WORKERS)

    def test_uses_all_cores_below_cap(self):
        with mock.patch.object(video_speed_fit.os, "cpu_count", return_value=2):
            self.assertEqual(video_speed_fit.video_worker_count(), 2)

    def test_unknown_cpu_count_raises(self):
        with mock.patch.object(video_speed_fit.os, "cpu_count", return_value=None):
            with self.assertRaises(RuntimeError):
                video_speed_fit.video_worker_count()


if __name__ == "__main__":
    unittest.main()
