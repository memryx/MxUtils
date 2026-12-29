"""Source-lifetime regression guard; not a native ONNX Runtime integration test."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1] / "API_plugins" / "Onnxinfer"


class OnnxInputLifetimeTests(unittest.TestCase):
    def test_inputs_are_bound_to_each_invocation_not_plugin_instance(self):
        header = (ROOT / "OnnxInfer.h").read_text()
        source = (ROOT / "OnnxInfer.cpp").read_text()
        self.assertNotRegex(header, r"std::vector<Ort::Value>\s+inputTensors\s*;")
        active = source.split("// void OnnxInfer::runinference", 1)[0]
        entry = active.index("void OnnxInfer::runinference(")
        body = active[entry:]
        declaration = re.search(r"std::vector<Ort::Value>\s+inputTensors\s*;", body)
        self.assertIsNotNone(declaration)
        self.assertLess(declaration.start(), body.index("inputTensors.emplace_back"))
        self.assertIn("inputTensors.data(), num_input_nodes", body)


if __name__ == "__main__":
    unittest.main()
