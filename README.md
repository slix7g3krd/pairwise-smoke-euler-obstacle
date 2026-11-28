# pairwise-smoke-euler-obstacle

## 领域

游戏、图形与多媒体

## 主题

欧拉烟雾与移动障碍

## 说明

库朗数自适应子步、障碍掩码版本、内部速度清零。

初始状态下 `graphics/smoke.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
