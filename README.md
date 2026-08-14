# ddddocr-vote

用「多策略前處理 + 投票」提升 [ddddocr](https://github.com/sml2h3/ddddocr) 的驗證碼辨識率。

## 這是在解什麼問題

單次呼叫 ddddocr 的結果**不穩定**：同一張圖，換一種二值化方式常常就會得到不同答案。
對雜訊多、有干擾線的驗證碼尤其明顯。

作法很單純——把同一張圖做成多種前處理版本，各自送進 ddddocr 辨識，再對所有候選答案投票取多數。
額外的好處是**票數本身就是信心指標**：8 個候選裡有 6 個一致，跟只有 2 個一致，把握程度差很多。

```
原圖 ─┬─ 原圖直送 ────────┬─ ddddocr(新模型) ─┐
      ├─ 去噪二值化 ──────┤                    ├─ 投票 ─→ 答案 + 票數
      ├─ Otsu 二值化 ─────┤─ ddddocr(舊模型) ─┘
      └─ R/G/B 各色版 ────┘
```

## 安裝

```bash
pip install -r requirements.txt
# 或直接把 ddddocr_vote/ 複製進你的專案
```

需要 `ddddocr`、`opencv-python`、`numpy`。

## 用法

```python
from ddddocr_vote import VotingOcr

ocr = VotingOcr()
result = ocr.classify("captcha.png")

print(result.text)    # 得票最高的答案
print(result.votes)   # 該答案得幾票
print(result.total)   # 總共幾個候選
print(result.ratio)   # 得票率
```

### 用票數決定要不要送出

這是實務上最有價值的一點。**票數不足時，換一張新的驗證碼通常比硬猜划算**：

```python
for attempt in range(10):
    img = fetch_captcha()
    result = ocr.classify(img)
    if result.confident(min_votes=4):
        submit(result.text)
        break
    refresh_captcha()   # 信心不足，不浪費一次提交機會
```

### 換掉前處理策略

預設那組只是「在雜訊型驗證碼上表現不錯」的起點，**不同樣式適合的組合不一樣**：

```python
import cv2
from ddddocr_vote import VotingOcr, default_variants

my_variants = list(default_variants()) + [
    ("blur7", lambda img: cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 7)),
]
ocr = VotingOcr(variants=my_variants)
```

也可以自己傳 `models=[...]`（任何有 `.classification(bytes)` 方法的物件都行）。

## 關於準確率的誠實說明

**這個套件不保證任何準確率數字。**

作者在自己的情境下（單一種樣式、雜訊與干擾線都不少的英數驗證碼）做過調整，
從單次呼叫的**約 25%** 提升到**約 73%**，其中：

- 加入多策略投票：約 25% → 60%
- 再加上「票數不足就換圖」：約 60% → 73%

但這是**在那一種特定樣式上量到的**，不是通用保證。你的驗證碼長得不一樣，
數字就會不一樣——可能更好，也可能沒有幫助。

實際會影響結果的因素：

- 前處理策略是否對得上該樣式的雜訊型態（**這個影響最大**）
- 字元是否黏連、扭曲程度
- ddddocr 的模型本身對該字集的擅長程度
- `min_votes` 門檻設多少（設太高會一直換圖，設太低等於沒篩）

建議拿自己的樣本先跑一輪，用 `result.candidates` 看看各策略分別給出什麼，
再決定要保留、刪除還是新增哪些變體。

## 使用須知

這是一般性的影像辨識工具，用途由使用者自負。

請確認你的使用方式**符合目標網站的服務條款與當地法規**。
驗證碼是網站用來限制自動化存取的機制，繞過它可能違反對方的使用條款；
高頻率的自動化請求也可能對他人的服務造成負擔。

## 授權

MIT — 見 [LICENSE](LICENSE)。

由 [AutoIT Studio](https://autoit.studio) 釋出。
