"""Offline replay-report fixtures. Run with python -I."""
import argparse
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("lane_cycle_census", Path(__file__).with_name("lane_cycle_census.py"))
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)
TALLY = "draws ran clean 2, ran tainted 0, refused 1; dispatches ran clean 0, ran tainted 0, refused 0"


TABLE_ROWS = (
    ("image_table_extent_descriptor", 0, 11),
    ("image_table_extent_resource", 2, 9),
    ("image_table_extent_shader", 4, 7),
    ("image_table_extent_refused", 6, 5),
)


class CensusTests(unittest.TestCase):
    def parse(self, text, frame):
        with patch("builtins.open", side_effect=lambda *args, **kwargs: io.StringIO(text)):
            return census.parse("stdout.txt", frame)

    def test_typed_holes_and_counters_are_scoped_to_the_requested_frame(self):
        data = self.parse(
            f"frame 3: {TALLY}\n"
            'frame 3: census_holes {"float_denorm32_device_choice":2,"other":1}\n'
            "frame 3: census_only float_denorm32_device_choice 3\n"
            "frame 3: census_only invented_counter 18\n"
            'frame 4: census_holes {"wrong_frame":99}\n'
            "frame 4: census_only float_denorm32_device_choice 5\n",
            3,
        )
        self.assertEqual(data['dd'], ("2", "0", "1", "0", "0", "0"))
        self.assertEqual(data['names'], {"float_denorm32_device_choice": 2, "other": 1})
        self.assertEqual(data['counters'], {"float_denorm32_device_choice": 3, "invented_counter": 18})

    def test_legacy_uses_a_numbered_summary_or_a_single_unambiguous_summary(self):
        multi = (
            f"frame 3: {TALLY}\n"
            "frame 3: native issue: 1 holes (store_miss 1, target_simple_float:1 7), 3 draws and 0 dispatches\n"
            "frame 4: native issue: 8 holes (store_miss 8), 9 draws and 1 dispatches\n"
        )
        self.assertEqual(self.parse(multi, 3)['names'], {"store_miss": 1})
        self.assertEqual(self.parse(multi, 3)['counters'], {"target_simple_float:1": 7})
        self.assertEqual(self.parse(multi, 4)['names'], {"store_miss": 8})
        single = f"frame 3: {TALLY}\nnative issue: 1 holes (store_miss 1), 3 draws and 0 dispatches\n"
        self.assertEqual(self.parse(single, 3)['names'], {"store_miss": 1})
        self.assertEqual(self.parse(single, 4)['names'], {})

    def test_census_keeps_counters_and_allwhy_outside_the_merge_table(self):
        strict, run_all = (
            "".join(f"frame 3: census_only {row[0]} {row[column]}\n" for row in TABLE_ROWS)
            for column in (1, 2)
        )
        data = {
            "out/tag/title-session/stdout.txt": (
                f"frame 3: {TALLY}\n"
                'frame 3: census_holes {"image_table_extent_unknown":1}\n'
                + strict
                + "frame 4: census_only image_table_extent_resource 93\n"
            ),
            "out/tag-ra/title-session/stdout.txt": (
                'frame 3: census_holes {"image_table_extent_resource":1}\n' + run_all
            ),
            "out/tag-ra/title-session/allwhy-3.txt": 'ALL REASONS (run-all)\nstrict "x" hits=5 sole=2 first=3 cascade=1\n',
        }
        written = ""

        def open_fixture(path, mode="r", **_kwargs):
            if mode == "w":
                class Output(io.StringIO):
                    def write(self, value):
                        nonlocal written
                        written += value
                        return super().write(value)
                return Output()
            path = str(path).replace("\\", "/")
            if path not in data:
                raise FileNotFoundError(path)
            return io.StringIO(data[path])

        args = argparse.Namespace(saves="title", out_root="out", tag="tag", frame=3, saves_dir="saves", src=None, out="census.txt")
        with patch("builtins.open", side_effect=open_fixture), patch.object(census.os.path, "isfile", return_value=True):
            census.census(args)
        merge_table = written.split("part | name |", 1)[1].split("\n\n", 1)[0]
        self.assertIn("image_table_extent_unknown | 1/0", merge_table)
        self.assertIn("image_table_extent_resource | 0/1", merge_table)
        for name, count, count_all in TABLE_ROWS:
            self.assertIn(f"{name}: {count}/{count_all}", written)
            if name != "image_table_extent_resource":
                self.assertNotIn(name, merge_table)
        self.assertNotIn("93", written)
        self.assertIn("census_holes title strict", written)
        self.assertIn("strict \"x\" hits=5 sole=2 first=3 cascade=1", written)


if __name__ == "__main__":
    unittest.main()
