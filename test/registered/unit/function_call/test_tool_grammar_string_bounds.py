"""Every tool-call grammar takes its tools through grammar_tools: string patterns,
minLength and a maxLength above XGRAMMAR_UNROLLED_REPEAT_MAX stay out, smaller
maxLength stays in."""

import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.ernie55_detector import Ernie5_5Detector
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.hunyuan_detector import HunyuanDetector
from sglang.srt.function_call.iquest_q1_detector import IQuestQ1JsonToolParser
from sglang.srt.function_call.kimik2_detector import KimiK2Detector
from sglang.srt.function_call.utils import (
    XGRAMMAR_UNROLLED_REPEAT_MAX,
    get_json_schema_constraint,
    grammar_tools,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

KEPT = XGRAMMAR_UNROLLED_REPEAT_MAX
DROPPED = XGRAMMAR_UNROLLED_REPEAT_MAX + 1
PATTERN = "^zz[0-9]{3}$"


def _tool():
    return Tool(
        type="function",
        function=Function(
            name="write",
            strict=True,
            parameters={
                "type": "object",
                "properties": {
                    "short": {"type": "string", "maxLength": KEPT},
                    "long": {"type": "string", "maxLength": DROPPED, "minLength": 2},
                    "code": {"type": "string", "pattern": PATTERN},
                    "pattern": {"type": "string"},
                },
                "required": ["short", "long", "code", "pattern"],
                "additionalProperties": False,
            },
        ),
    )


def _string_schemas(tag) -> list:
    """Every string schema in a structural tag (or schema), as a dict."""
    found = []

    def visit(node):
        if isinstance(node, dict):
            if node.get("type") == "string":
                found.append(node)
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(json.loads(tag) if isinstance(tag, str) else tag)
    return found


class TestGrammarTools(CustomTestCase):
    def test_bounds_on_each_side_of_the_threshold(self):
        tool = _tool()
        sent = tool.model_dump()
        (converted,) = grammar_tools([tool])
        properties = converted.function.parameters["properties"]
        self.assertEqual(properties["short"], {"type": "string", "maxLength": KEPT})
        self.assertEqual(properties["long"], {"type": "string"})
        self.assertEqual(properties["code"], {"type": "string"})
        # A property named after a keyword is a property, not a keyword.
        self.assertEqual(properties["pattern"], {"type": "string"})
        self.assertEqual(tool.model_dump(), sent)

    def _assert_bounds(self, schemas):
        self.assertTrue(schemas)
        lengths = {s.get("maxLength") for s in schemas}
        self.assertIn(KEPT, lengths)
        self.assertNotIn(DROPPED, lengths)
        self.assertFalse(any("minLength" in s or "pattern" in s for s in schemas))

    def test_detectors_with_their_own_tags(self):
        for detector in (Ernie5_5Detector(), HunyuanDetector(), KimiK2Detector()):
            with self.subTest(detector=type(detector).__name__):
                tag = detector.get_structural_tag(
                    tools=[_tool()], tool_choice="required"
                )
                self.assertIsNotNone(tag)
                self._assert_bounds(_string_schemas(tag.model_dump_json()))

    def test_json_array_constraint(self):
        self._assert_bounds(_string_schemas(get_json_schema_constraint([_tool()], "required")))

    def test_legacy_structural_tag(self):
        for level in (ToolStrictLevel.FUNCTION, ToolStrictLevel.PARAMETER):
            for detector in ("qwen", "deepseekv3"):
                with self.subTest(level=level, detector=detector):
                    with envs.SGLANG_TOOL_STRICT_LEVEL.override(level.value):
                        tag = FunctionCallParser(
                            [_tool()], detector
                        ).get_legacy_structural_tag(at_least_one=True)
                    self._assert_bounds(_string_schemas(tag.model_dump()))

    def test_iquest_named_tool(self):
        parser = IQuestQ1JsonToolParser(tool_name="write")
        self._assert_bounds(
            _string_schemas(parser.get_json_schema_constraint([_tool()], "required"))
        )


if __name__ == "__main__":
    unittest.main()
