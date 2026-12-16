"""CPU-only regression checks for H3 portrait prompt construction."""
from pathlib import Path
import runpy
import unittest

from h3_brief import english_hints


portrait_prompt = runpy.run_path(str(Path(__file__).with_name("generate-h3-portrait.py")))["portrait_prompt"]


class Hints(unittest.TestCase):
    def test_design(self):
        text = ("청록색 단발머리와 반짝이는 금색 눈, 왼쪽 앞머리의 작은 금빛 별 머리핀, "
                "아이보리색 골지 터틀넥 니트를 입은 26세 성인 여성.")
        self.assertEqual(english_hints(text), [
            "teal bob haircut", "sparkling golden eyes", "left bangs",
            "small golden star-shaped hair clip", "ivory ribbed turtleneck sweater", "adult woman"])
        self.assertIn(text, portrait_prompt(text))

    def test_other_styles(self):
        self.assertEqual(english_hints("짙은 남색 포니테일, 연두색 눈동자, 작은 하트 모양 귀걸이"),
                         ["deep navy ponytail", "lime green eyes", "small heart-shaped earrings"])
        self.assertEqual(english_hints("은발과 보라색 눈, 흰색 셔츠에 검정 재킷, 동그란 은빛 안경"),
                         ["silver hair", "purple eyes", "white shirt", "black jacket", "round silver glasses"])

    def test_original_languages(self):
        text = "An adult with a braid, violet eyes and a silver necklace."
        self.assertEqual(english_hints(text), [])
        self.assertIn(text, portrait_prompt(text))
        mixed = "민트색 단발, a bronze hair clip"
        self.assertIn(mixed, portrait_prompt(mixed))
        self.assertEqual(english_hints(mixed), ["mint bob haircut"])

    def test_ambiguity(self):
        for text in ("검은 머리가 아닌 갈색 머리", "흰 안경 없이", "청록색 또는 남색 머리",
                     "분홍색 파란색 단발", "no 빨간 리본", "흑발 대신 은발"):
            self.assertEqual(english_hints(text), [])
            self.assertIn(text, portrait_prompt(text))
        self.assertEqual(english_hints("파란 배경, 머리와 눈"), [])


if __name__ == "__main__":
    unittest.main()
