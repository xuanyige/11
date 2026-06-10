# -*- coding: utf-8 -*-
"""训练单股专项模型。

用法：
  python scripts/train_per_stock.py              # 训练 data/watchlist.json
  python scripts/train_per_stock.py 603308 600330
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.per_stock_model import PerStockDailyModel, train_watchlist_models


def main():
    codes = [c.strip().zfill(6) for c in sys.argv[1:] if c.strip()]
    if not codes:
        results = train_watchlist_models(days=1300)
    else:
        results = [PerStockDailyModel(c).train(days=1300) for c in codes]

    print("\n训练完成:")
    for meta in results:
        s = meta.get("cv_summary", {})
        print(
            f"  {meta.get('code')}: "
            f"acc={s.get('direction_accuracy', 0):.1%} "
            f"IC={s.get('rank_ic', 0):+.4f} "
            f"AUC={(s.get('auc') or 0):.4f}"
        )


if __name__ == "__main__":
    main()
