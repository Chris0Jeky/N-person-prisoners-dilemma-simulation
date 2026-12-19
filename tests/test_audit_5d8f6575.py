import os
import sys
import unittest

MODULE_PATH = os.path.join(
    os.getcwd(), "code_for_website", "main_runs", "final_agents.py"
)
sys.path.insert(0, os.path.dirname(MODULE_PATH))


class TestFinalAgentsCompiles(unittest.TestCase):
    def test_module_source_compiles(self):
        with open(MODULE_PATH, "r", encoding="utf-8") as fh:
            src = fh.read()
        try:
            compile(src, MODULE_PATH, "exec")
        except SyntaxError as exc:  # IndentationError is a subclass
            self.fail(
                "final_agents.py does not compile: %r (line %s)" % (exc, exc.lineno)
            )


if __name__ == "__main__":
    unittest.main()
