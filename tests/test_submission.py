import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict as run  # noqa: E402
from verify import verify  # noqa: E402


class SubmissionTest(unittest.TestCase):
    def test_models(self):
        self.assertEqual(len(run.SPECS), 18)
        self.assertEqual(len(run.MEMBERS), 6)
        for name, flags in run.MAIN.items():
            self.assertIn(f"runs/{name}/ema.pt:flip:{flags}", run.SPECS.values())

    def test_inputs(self):
        for start in ("full", "cached", "post", "write"):
            files = run.inputs(start)
            self.assertEqual(len(files), len(set(files)))
            self.assertNotIn(run.OUTPUT, files)
            self.assertEqual(any(f.startswith("subs/") for f in files), start != "full")
            self.assertEqual(run.CUTS in files, start == "write")

    def test_output(self):
        with tempfile.TemporaryDirectory() as d:
            sample = Path(d) / "sample.csv"
            output = Path(d) / "submission.csv.zip"
            sample.write_text("id,curves\n001,[]\n002,[]\n")
            with ZipFile(output, "w") as z:
                z.write(sample, "submission.csv")
            verify(output, sample)
            with self.assertRaises(ValueError):
                verify(output, sample, exact=True)
            sample.write_text("id,curves\n002,[]\n001,[]\n")
            with self.assertRaises(ValueError):
                verify(output, sample)

    def test_existing_workspace_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                run.prepare(Path(d), Path(d), "full", None)


if __name__ == "__main__":
    unittest.main()
