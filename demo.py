"""以虛構資料示範第四週筆記中的兩項計算。所有文字已預先分詞。"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 依序存放食譜名、已分詞的文字、收藏次數。
RECIPES = [
    ("番茄炒蛋", "番茄炒蛋 番茄 雞蛋 青蔥", 3),
    ("番茄蛋花湯", "番茄蛋花湯 番茄 雞蛋 高湯", 2),
    ("青蔥煎餅", "青蔥煎餅 青蔥 麵粉", 1),
    ("蜂蜜優格", "蜂蜜優格 蜂蜜 優格", 1),
]
# 每筆紀錄是一位虛構使用者和他收藏的食譜索引，由新到舊排列。
FAVORITES = [("甲", 0), ("乙", 0), ("丙", 1), ("丁", 3),
             ("甲", 1), ("丙", 0), ("乙", 2)]


def coverage(recipes, favorites, top_n):
    """同一人收藏多道熱門食譜也只計一次。

    >>> coverage(RECIPES, FAVORITES, 1)
    (3, 4)
    >>> coverage(RECIPES, FAVORITES, 2)
    (3, 4)
    """
    ranked = sorted(range(len(recipes)), key=lambda i: recipes[i][2], reverse=True)
    popular = set(ranked[:top_n])
    users = {u for u, _ in favorites}
    reached = {u for u, item in favorites if item in popular}
    return len(reached), len(users)


def neighbors(recipes, item, k=3):
    """依筆記的排序保留查詢食譜本身。

    >>> neighbors(RECIPES, 0)
    ['番茄炒蛋', '番茄蛋花湯', '青蔥煎餅']
    """
    matrix = TfidfVectorizer().fit_transform(text for _, text, _ in recipes)
    similarities = cosine_similarity(matrix[item], matrix)[0]
    indices = sorted(range(len(recipes)), key=lambda i: similarities[i], reverse=True)
    return [recipes[i][0] for i in indices[:k]]


if __name__ == "__main__":
    reached, total = coverage(RECIPES, FAVORITES, top_n=2)
    print(f"合成範例｜收藏過熱門前兩道其中至少一道的人：{reached}/{total}（{reached/total:.0%}）")
    latest = next(item for user, item in FAVORITES if user == "甲")
    print("甲最近收藏的食譜及相近項目（含原食譜）", "、".join(neighbors(RECIPES, latest)))
