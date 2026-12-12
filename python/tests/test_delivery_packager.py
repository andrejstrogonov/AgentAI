import unittest
from datetime import datetime
from pathlib import Path

from delivery_packager import (build_vpk_command, dynamic_version,
                               nexus_asset_path, prometheus_payload)


class DynamicVersionTests(unittest.TestCase):
    def test_calendar_version_format(self):
        now = datetime(2026, 12, 12, 10, 30)
        version = dynamic_version(Path.cwd(), now=now)
        parts = version.split(".")
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], "2026")
        self.assertEqual(parts[1], "12")
        self.assertTrue(parts[2].isdigit())

    def test_explicit_now_is_deterministic(self):
        now = datetime(2026, 1, 5, 23, 59)
        first = dynamic_version(Path.cwd(), now=now)
        second = dynamic_version(Path.cwd(), now=now)
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("2026.1."))


class VelopackCommandTests(unittest.TestCase):
    def test_vpk_pack_arguments(self):
        command = build_vpk_command("AgentAI", "AgentAI.exe", "dist/AgentAI",
                                    "releases", "win", "2026.12.42")
        self.assertEqual(command[0], "vpk")
        self.assertEqual(command[1], "pack")
        self.assertIn("--packId", command)
        self.assertEqual(command[command.index("--packId") + 1], "AgentAI")
        self.assertEqual(command[command.index("--mainExe") + 1], "AgentAI.exe")
        self.assertEqual(command[command.index("--packDir") + 1], "dist/AgentAI")
        self.assertEqual(command[command.index("--releaseDir") + 1], "releases")
        self.assertEqual(command[command.index("--channel") + 1], "win")
        self.assertEqual(command[command.index("--packVersion") + 1], "2026.12.42")

    def test_custom_vpk_executable(self):
        command = build_vpk_command("A", "A.exe", "d", "r", "win", "1.0.0",
                                    vpk="dotnet")
        self.assertEqual(command[0], "dotnet")


class NexusPathTests(unittest.TestCase):
    def test_asset_path_layout(self):
        path = nexus_asset_path("AgentAI", "2026.12.42", "win")
        self.assertEqual(path, "AgentAI/win/AgentAI-win-2026.12.42.nupkg")


class PrometheusPayloadTests(unittest.TestCase):
    def test_payload_is_valid_prometheus_text(self):
        payload = prometheus_payload("AgentAI", "2026.12.42", 15360, 42)
        text = payload.decode()
        self.assertIn('agentai_release_info{app="AgentAI",'
                      'version="2026.12.42",channel="release"} 1', text)
        self.assertIn("agentai_release_package_bytes", text)
        self.assertIn("agentai_release_build_number", text)
        for line in text.strip().splitlines():
            name, value = line.rsplit(" ", 1)
            self.assertTrue(name.startswith("agentai_release_"))
            self.assertTrue(value.replace(".", "").isdigit())


if __name__ == "__main__":
    unittest.main()
