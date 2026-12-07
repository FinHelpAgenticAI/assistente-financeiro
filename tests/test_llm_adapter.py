import unittest

from src.adapters.llm_adapter import LLMAdapter


class LLMAdapterContentTests(unittest.TestCase):
    def test_extracts_plain_string_content(self) -> None:
        self.assertEqual(LLMAdapter.extract_text("Resposta"), "Resposta")

    def test_extracts_single_text_block(self) -> None:
        self.assertEqual(
            LLMAdapter.extract_text({"type": "text", "text": "Resposta"}),
            "Resposta",
        )

    def test_extracts_text_blocks_and_ignores_image_blocks(self) -> None:
        content = [
            {"type": "text", "text": "Primeira parte"},
            {"type": "image", "data": "image payload"},
            {"type": "text", "text": "Segunda parte"},
        ]
        self.assertEqual(
            LLMAdapter.extract_text(content),
            "Primeira parte\nSegunda parte",
        )

    def test_rejects_content_without_text(self) -> None:
        with self.assertRaisesRegex(TypeError, "no text content"):
            LLMAdapter.extract_text([{"type": "image", "data": "image payload"}])

    def test_rejects_unknown_content_blocks(self) -> None:
        with self.assertRaisesRegex(TypeError, "unsupported content block type"):
            LLMAdapter.extract_text([{"type": "tool_use", "name": "lookup"}])


if __name__ == "__main__":
    unittest.main()
