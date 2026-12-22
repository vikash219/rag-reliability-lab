"""Run all offline automated tests."""
import unittest
if __name__=="__main__":
    suite=unittest.TestSuite([unittest.defaultTestLoader.discover("tests"),
        unittest.defaultTestLoader.loadTestsFromNames(["test_scifact","test_release"])])
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
