import unittest

import torch

from llava.pruners.data_loader import (
    DataCollatorForSupervisedDataset,
    _normalize_text_calibration_record,
)


class _Tokenizer:
    model_max_length = 16
    pad_token_id = 0
    padding_side = "right"


class TextCalibrationRecordTests(unittest.TestCase):
    def test_raw_string_and_text_object_are_normalized(self):
        for row in ("hello", {"text": " hello "}):
            normalized = _normalize_text_calibration_record(row, 3)
            self.assertEqual(normalized["text"], "hello")
            self.assertEqual(
                normalized["conversations"],
                [{"from": "human", "value": "hello"}],
            )

    def test_visual_fields_and_placeholders_are_rejected(self):
        for row in (
            {"text": "hello", "image": "x.jpg"},
            {"text": "hello", "video": "x.mp4"},
            {"text": "<image>\nhello"},
        ):
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    _normalize_text_calibration_record(row, 0)


class PaddingAttentionMaskTests(unittest.TestCase):
    def setUp(self):
        self.instances = [
            {
                # Token ID 0 is deliberately valid here.  A mask built with
                # input_ids.ne(pad_token_id) would incorrectly remove it.
                "input_ids": torch.tensor([0, 5]),
                "labels": torch.tensor([0, 5]),
            },
            {
                "input_ids": torch.tensor([7]),
                "labels": torch.tensor([7]),
            },
        ]

    def test_right_padding_mask_uses_lengths_not_token_values(self):
        tokenizer = _Tokenizer()
        collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
        batch = collator(self.instances)
        expected = torch.tensor([[True, True], [True, False]])
        self.assertTrue(torch.equal(batch["attention_mask"], expected))

    def test_left_padding_mask_uses_lengths_not_token_values(self):
        tokenizer = _Tokenizer()
        tokenizer.padding_side = "left"
        collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
        batch = collator(self.instances)
        expected = torch.tensor([[True, True], [False, True]])
        self.assertTrue(torch.equal(batch["attention_mask"], expected))


if __name__ == "__main__":
    unittest.main()
