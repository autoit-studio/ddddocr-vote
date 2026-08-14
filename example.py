#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ddddocr-vote 使用範例。

用法：
    python example.py captcha.png
    python example.py captcha.png --min-votes 4

沒有現成的驗證碼圖可以測？加 --demo 會自己合成一張帶雜訊與干擾線的圖，
純粹用來確認套件跑得起來（合成圖比真實驗證碼好認，數字不具參考價值）。
"""

import argparse
import sys

import cv2
import numpy as np

from ddddocr_vote import VotingOcr


def make_demo_image(path: str, text: str = "a7bK9x") -> str:
    """合成一張帶雜訊與干擾線的測試圖。"""
    img = np.full((60, 200, 3), 255, dtype=np.uint8)
    cv2.putText(img, text, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 30, 30), 3)

    rng = np.random.default_rng(1227)
    # 干擾線
    for _ in range(6):
        p1 = (int(rng.integers(0, 200)), int(rng.integers(0, 60)))
        p2 = (int(rng.integers(0, 200)), int(rng.integers(0, 60)))
        color = tuple(int(c) for c in rng.integers(80, 200, size=3))
        cv2.line(img, p1, p2, color, 1)
    # 椒鹽雜點
    for _ in range(700):
        y, x = int(rng.integers(0, 60)), int(rng.integers(0, 200))
        img[y, x] = tuple(int(c) for c in rng.integers(0, 255, size=3))

    cv2.imwrite(path, img)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="ddddocr-vote 範例")
    ap.add_argument("image", nargs="?", help="驗證碼圖片路徑")
    ap.add_argument("--demo", action="store_true", help="自己合成一張測試圖")
    ap.add_argument("--min-votes", type=int, default=4, help="信心門檻（預設 4）")
    args = ap.parse_args()

    if args.demo:
        path = make_demo_image("demo_captcha.png")
        print("已合成測試圖：%s（合成圖比真實驗證碼好認，數字不具參考價值）\n" % path)
    elif args.image:
        path = args.image
    else:
        ap.print_help()
        return 1

    ocr = VotingOcr()
    result = ocr.classify(path)

    print("答案      ：%s" % result.text)
    print("票數      ：%d / %d（得票率 %.0f%%）" % (result.votes, result.total, result.ratio * 100))
    print("是否有信心：%s（門檻 %d 票）"
          % ("是" if result.confident(args.min_votes) else "否", args.min_votes))
    print("\n各策略候選：")
    for i, c in enumerate(result.candidates, 1):
        print("  %2d. %s" % (i, c))
    if result.errors:
        print("\n跳過的變體：")
        for e in result.errors:
            print("  - %s" % e)

    if not result.confident(args.min_votes):
        print("\n→ 票數未達門檻。實務上這時換一張新的驗證碼，通常比硬猜划算。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
