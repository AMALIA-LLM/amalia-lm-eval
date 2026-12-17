import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RUNNERS = Path(__file__).resolve().parents[1] / "infra" / "eval_scripts"
SCRIPTS = tuple(sorted(RUNNERS.glob("run_*.sh")))
BASH = shutil.which("bash")


@unittest.skipUnless(os.name == "posix" and BASH, "requires Bash on POSIX")
class EvalRunnerOutputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # Run the real scripts without sourcing a developer's .env.
        self.runners = self.root / "eval_scripts"
        shutil.copytree(RUNNERS, self.runners)
        (self.root / ".env").write_text(":\n", encoding="utf-8")
        self.model = self.root / "model" / "checkpoint-42"
        self.model.mkdir(parents=True)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        activate = self.root / "activate"
        activate.write_text(":\n", encoding="utf-8")
        self.calls = self.root / "amalia-calls"
        self.env = {
            "PATH": f"{self.bin}{os.pathsep}{os.defpath}",
            "ACTIVATE_ENV": str(activate),
            "AMALIA_CALLS": str(self.calls),
        }
        self.add_stub("squeue", "printf 'JOBID\\n'\n")
        self.add_stub(
            "amalia",
            """while (( $# )); do
    if [[ "$1" == "--model_output_dir" ]]; then
        printf '%s\\n' "$2" >> "$AMALIA_CALLS"
        exit 0
    fi
    shift
done
exit 1
""",
        )

    def add_stub(self, name, body):
        path = self.bin / name
        path.write_text(f"#!{BASH}\n{body}", encoding="utf-8")
        path.chmod(0o755)

    def invoke(self, script, *args, default=None):
        self.calls.unlink(missing_ok=True)
        env = self.env.copy()
        if default is not None:
            env["DEFAULT_EVAL_OUTPUT_DIR"] = str(default)
        return subprocess.run(
            [BASH, self.runners / script.name, str(self.model), *args],
            cwd=self.root,
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=5,
            check=False,
        )

    def assert_submits_to(self, result, path):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(path.is_dir())
        calls = self.calls.read_text(encoding="utf-8").splitlines()
        self.assertGreater(len(calls), 0)
        self.assertEqual(set(calls), {str(path)})

    def test_explicit_output_without_environment_default(self):
        for script in SCRIPTS:
            for option in ("-o", "--output"):
                with self.subTest(script=script.name, option=option):
                    output = self.root / "custom output"
                    self.assert_submits_to(
                        self.invoke(script, option, str(output)), output
                    )

    def test_explicit_output_overrides_environment_default(self):
        for script in SCRIPTS:
            with self.subTest(script=script.name):
                default = self.root / "default output"
                output = self.root / "custom output"
                result = self.invoke(script, "-o", str(output), default=default)
                self.assert_submits_to(result, output)
                self.assertFalse(default.exists())

    def test_default_preserves_checkpoint_subdirectory(self):
        for script in SCRIPTS:
            with self.subTest(script=script.name):
                default = self.root / "default output"
                target = default / self.model.parent.name / self.model.name
                self.assert_submits_to(self.invoke(script, default=default), target)

    def test_no_default_or_explicit_output_still_fails(self):
        for script in SCRIPTS:
            with self.subTest(script=script.name):
                result = self.invoke(script)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("DEFAULT_EVAL_OUTPUT_DIR", result.stderr)
                self.assertFalse(self.calls.exists())

    def test_missing_output_value_fails_without_submitting(self):
        for script in SCRIPTS:
            for value in ((), ("",), ("--force",)):
                with self.subTest(script=script.name, value=value):
                    result = self.invoke(
                        script, "-o", *value, default=self.root / "default output"
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("-o requires a directory argument", result.stderr)
                    self.assertFalse(self.calls.exists())


if __name__ == "__main__":
    unittest.main()
