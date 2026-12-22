import unittest
from io import BytesIO

import numpy as np
import pymupdf
from PIL import Image

from demo.standard_symbols import render_gray, standard_symbol_rect, trim_symbol


class StandardSymbolTests(unittest.TestCase):
    def test_selects_only_bitmap_below_its_heading(self):
        gray = np.full((30, 30), 255, dtype=np.uint8)
        gray[5:25, 12:18] = 0
        gray[5:8, 3:5] = 0
        png = BytesIO()
        Image.fromarray(gray).save(png, format="PNG")

        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((65, 95), "S00001")
            page.insert_image((147, 105, 177, 135), stream=png.getvalue())
            page.insert_text((65, 175), "S00002")
            page.insert_image((147, 185, 177, 215), stream=png.getvalue())
            rect = standard_symbol_rect(page, "S00002")
            self.assertEqual(tuple(rect), (147, 185, 177, 215))
            symbol = np.asarray(trim_symbol(render_gray(page, rect, 1), pdf_grid=True))

        self.assertEqual(symbol.shape, (24, 10))
        self.assertEqual(np.count_nonzero(symbol == 0), 120)

    def test_grid_removal_retains_separate_polarity_mark(self):
        gray = np.full((40, 40), 255, dtype=np.uint8)
        gray[8:31, 20:23] = 0
        gray[12:18, 4:10] = 0
        gray[4:8, 28:32] = 0
        symbol = np.asarray(trim_symbol(gray, pdf_grid=True))
        self.assertEqual(np.count_nonzero(symbol == 0), 69 + 36)


if __name__ == "__main__":
    unittest.main()
