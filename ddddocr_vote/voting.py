"""多策略前處理 + 投票的核心實作。

設計原則
--------
1. **前處理策略是可替換的**：`default_variants()` 只是一組在雜訊型驗證碼上
   表現不錯的預設值，不同的驗證碼樣式適合的組合不一樣。你可以自己傳一組
   `variants` 進來，或在預設值上增減。
2. **票數就是信心**：8 個候選答案裡有 6 個一致，跟只有 2 個一致，代表的
   把握程度差很多。`OcrResult.votes` 讓呼叫端自己決定門檻。
3. **不吞例外**：某個前處理變體失敗時只跳過該變體（並記在 `errors`），
   不讓整次辨識掛掉；但如果全部都失敗，會照實拋出。
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 一個「變體」＝(名稱, 把灰階/彩色圖轉成待辨識影像的函式)
Variant = Tuple[str, Callable[[np.ndarray], Optional[np.ndarray]]]


@dataclass
class OcrResult:
    """一次辨識的結果。"""

    text: str
    """得票最高的答案（保留原始大小寫）。"""

    votes: int
    """該答案的得票數。"""

    total: int
    """實際成功產出的候選數（失敗的變體不計入）。"""

    candidates: List[str] = field(default_factory=list)
    """所有候選答案，依產生順序。除錯時很有用。"""

    errors: List[str] = field(default_factory=list)
    """失敗的變體名稱與原因。"""

    def confident(self, min_votes: int = 4) -> bool:
        """票數是否達到門檻。

        門檻要自己依實際樣式調——票數天花板等於變體數量，
        變體換了門檻也要跟著換。
        """
        return self.votes >= min_votes

    @property
    def ratio(self) -> float:
        """得票率（0.0 ~ 1.0）。total 為 0 時回 0.0。"""
        return (self.votes / self.total) if self.total else 0.0


def _denoise(gray: np.ndarray) -> Optional[np.ndarray]:
    """中值濾波 + Otsu 二值化 + 連通元件去噪 + 閉運算。

    針對「細碎雜點 + 干擾線」型的驗證碼：先靠面積與高度濾掉小碎塊，
    再用閉運算把筆畫被咬斷的地方接回來。
    """
    med = cv2.medianBlur(gray, 3)
    _, binary = cv2.threshold(med, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    for i in range(1, num_labels):
        # 面積太小或高度太矮的連通塊視為雜訊。字元通常又高又有一定面積。
        if stats[i, cv2.CC_STAT_AREA] > 30 and stats[i, cv2.CC_STAT_HEIGHT] > 8:
            cleaned[labels == i] = 255

    result = cv2.bitwise_not(cleaned)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)


def _otsu(gray: np.ndarray, blur: int = 5) -> Optional[np.ndarray]:
    """單純的中值濾波 + Otsu 二值化。去噪較保守，適合筆畫細的字。"""
    med = cv2.medianBlur(gray, blur)
    _, out = cv2.threshold(med, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def _channel(color: np.ndarray, index: int) -> Optional[np.ndarray]:
    """取單一色版再二值化。

    干擾線與字元顏色不同時特別有效——在某個色版裡干擾線可能整條消失。
    """
    if color.ndim != 3 or color.shape[2] <= index:
        return None
    ch = cv2.medianBlur(color[:, :, index], 3)
    _, out = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def default_variants() -> Sequence[Variant]:
    """預設的前處理組合。

    回傳 (名稱, 函式) 序列；函式收到的是原圖（BGR 彩色），
    回傳待辨識影像，或回 None 表示這個變體不適用（例如灰階圖沒有色版可拆）。
    """
    return (
        ("raw", lambda img: img),
        ("denoise", lambda img: _denoise(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))),
        ("otsu5", lambda img: _otsu(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), blur=5)),
        ("ch_b", lambda img: _channel(img, 0)),
        ("ch_g", lambda img: _channel(img, 1)),
        ("ch_r", lambda img: _channel(img, 2)),
    )


class VotingOcr:
    """多策略投票辨識器。

    :param models: ddddocr 實例清單。預設同時用新舊兩個內建模型——
        它們對同一張圖的判斷常常不同，正是投票要的多樣性來源。
    :param variants: 前處理策略。預設見 :func:`default_variants`。
    :param case_sensitive: 投票時是否區分大小寫。多數驗證碼不分大小寫，
        預設 False（統一小寫後投票，但回傳保留第一次出現的原始大小寫）。
    """

    def __init__(self, models=None, variants: Optional[Sequence[Variant]] = None,
                 case_sensitive: bool = False):
        if models is None:
            import ddddocr  # 延後匯入：只有用預設模型時才需要這個相依
            models = [
                ddddocr.DdddOcr(show_ad=False),
                ddddocr.DdddOcr(show_ad=False, old=True),
            ]
        if not models:
            raise ValueError("models 不可為空")

        self.models = list(models)
        self.variants = list(variants) if variants is not None else list(default_variants())
        self.case_sensitive = case_sensitive

    # ---- 內部工具 ----

    @staticmethod
    def _load(image) -> np.ndarray:
        """接受檔案路徑、bytes 或已解碼的 numpy 影像。"""
        if isinstance(image, np.ndarray):
            return image
        if isinstance(image, (bytes, bytearray)):
            buf = np.frombuffer(bytes(image), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("讀不到影像：請確認路徑或位元組內容正確")
        return img

    @staticmethod
    def _encode(img: np.ndarray) -> bytes:
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("影像編碼失敗")
        return buf.tobytes()

    # ---- 主要 API ----

    def classify(self, image) -> OcrResult:
        """辨識一張驗證碼，回傳投票結果。

        :param image: 檔案路徑、圖片 bytes，或 OpenCV 影像。
        """
        img = self._load(image)

        candidates: List[str] = []
        errors: List[str] = []

        for name, fn in self.variants:
            try:
                processed = fn(img)
            except Exception as exc:                      # noqa: BLE001
                errors.append("%s: 前處理失敗 %r" % (name, exc))
                continue
            if processed is None:
                continue

            try:
                payload = self._encode(processed)
            except Exception as exc:                      # noqa: BLE001
                errors.append("%s: 編碼失敗 %r" % (name, exc))
                continue

            for idx, model in enumerate(self.models):
                try:
                    text = model.classification(payload)
                except Exception as exc:                  # noqa: BLE001
                    errors.append("%s/model%d: 辨識失敗 %r" % (name, idx, exc))
                    continue
                if text:
                    candidates.append(text)

        if not candidates:
            raise RuntimeError(
                "所有前處理策略都沒有產出結果；errors=%s" % (errors or "(無)"))

        votes = Counter()
        first_seen = {}
        for text in candidates:
            key = text if self.case_sensitive else text.lower()
            votes[key] += 1
            first_seen.setdefault(key, text)

        key, count = votes.most_common(1)[0]
        return OcrResult(
            text=first_seen[key],
            votes=count,
            total=len(candidates),
            candidates=candidates,
            errors=errors,
        )
