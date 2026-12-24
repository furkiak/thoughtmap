import unittest
from unittest import mock

from thoughtmap import cli


class CliTests(unittest.TestCase):
    def test_ui_is_the_default_command_with_or_without_options(self):
        for argv, port in (([], 7878), (["--port", "8000"], 8000), (["ui", "--port", "8000"], 8000)):
            with self.subTest(argv=argv), mock.patch.object(cli, "_serve", return_value=0) as serve:
                self.assertEqual(cli.main(argv), 0)
                self.assertEqual(serve.call_args[0][0].port, port)


if __name__ == "__main__":
    unittest.main()
