"""ddddocr-vote — 用「多策略前處理 + 投票」提升 ddddocr 的驗證碼辨識率。

單次呼叫 ddddocr 的結果不穩定：同一張圖，換一種二值化方式常常就會得到不同答案。
本套件的作法是把同一張圖做成多種前處理版本，各自送進 ddddocr 辨識，
再對所有候選答案投票取多數；票數本身可以當成信心指標。

用法：

    from ddddocr_vote import VotingOcr

    ocr = VotingOcr()
    result = ocr.classify("captcha.png")
    print(result.text, result.votes, result.total)

    # 只在夠有信心時才採用（票數不足代表這張圖很難辨識，
    # 通常換一張新的驗證碼比硬猜划算）
    if result.confident(min_votes=4):
        submit(result.text)
    else:
        refresh_captcha()

授權：MIT
"""

from .voting import (  # noqa: F401
    OcrResult,
    VotingOcr,
    default_variants,
)

__version__ = "1.0.0"
__all__ = ["VotingOcr", "OcrResult", "default_variants"]
