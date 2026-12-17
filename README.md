# 蜜蜂帝国实验手册

**个人作业**　使用 [AReno](https://github.com/inclusionAI/AReno/tree/51bbb24d00d33934b8d4677537d1b1267ff8e112) 独立微调一次 `Ling-3.0-tiny-JEV`，让蜜蜂根据周围的情况选择下一步动作。

**只提交两张截图**，一张展示训练过程，一张展示本次训练的 Loss 曲线。无需提交模型权重。

![蜜蜂帝国全局视角，画面中可见蜂巢和远处的花丛](assets/bee-world.png)

## 蜜蜂如何选择动作？

**每只蜜蜂都是一个独立的智能体（Agent），所有蜜蜂共享同一个模型。** 上图展示了全局视角。训练时，每条样本只描述一只蜜蜂身边的情况，模型根据这份局部观察从六个动作中选一个。

| 动作 | 选择条件 |
| --- | --- |
| `home` 回巢 | 已经带蜜，优先回蜂巢卸蜜。 |
| `work` 采蜜 | 空手遇到轻蜜，或空手遇到重蜜且有同伴在场。 |
| `call` 召集 | 空手遇到重蜜，身边没有同伴，发出信号召集同伴。 |
| `follow` 跟随 | 准备出发，或空手处在无蜜的花田，附近有信号可跟随。 |
| `explore` 探索 | 准备出发，或空手处在无蜜的花田，附近没有信号，探索新花田。 |
| `wait` 等待 | 在蜂巢休息，尚未准备出发。 |

即使共享同一个模型，蜜蜂也会因观察到的情况不同而选择不同的动作。例如，一只蜜蜂带着蜜，选择 `home` 回巢。另一只蜜蜂空手，独自发现重蜜，选择 `call` 召集同伴。

## 1. 生成训练数据

下图是一条 JEV 样本。第 3 行描述蜜蜂闻到的食物气味，第 22 行将 `follow` 标为 `1`，其余五个动作均为 `0`。

![JEV 样本中的局部观察、六个候选动作和目标标签](assets/jev-sample.png)

将以下代码保存为 `make_data.py`。

```python
import json
from itertools import product
from pathlib import Path
actions = dict(explore="探索花田", follow="跟随信号", home="回巢卸蜜",
               call="召集同伴", work="采蜜或协作搬运", wait="原地等待")
move = dict(type="choice", instructions="选一个动作。", criteria=actions)
samples = [("在蜂巢，正在休息。", "wait"), ("在蜂巢，休息尚未结束。", "wait"),
           ("在蜂巢，准备出发，无信号。", "explore"),
           ("在蜂巢，准备出发，有信号。", "follow")]
bag, food = ["空手", "带蜜"], ["无蜜", "轻蜜", "重蜜"]
flags = ["无", "有"]
samples += [(fmt.format(bag[b], food[f], flags[a], flags[s]),
             "home" if b else "work" if f == 1 or (f == 2 and a) else
             "call" if f == 2 else "follow" if s else "explore")
            for b, f, a, s in product(range(2), range(3), range(2), range(2))
            for fmt in ["{}，{}，{}同伴，{}信号。",
                        "我在花田，{0}。周围{2}同伴，邻田{3}信号，本田资源为{1}。"]]
rows = [dict(id=str(i), request=dict(state=text, questions={"move": move}),
             targets={"move": {k: float(k == label) for k in actions}})
        for i, (text, label) in enumerate(samples, 1)]
assert len(rows) == 52
data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
Path("train.jsonl").write_text(data, encoding="utf-8")
print("train.jsonl", len(rows))
```

在同一目录运行以下命令。

```bash
python3 make_data.py
```

看到 `train.jsonl 52` 即生成成功。24 种花田情形各用两种说法，加上 4 条蜂巢样本，共 52 条。

## 2. 训练模型与查看 Loss

在已安装 AReno 的 CUDA 环境中，进入 `train.jsonl` 所在目录，依次执行以下命令。

### 从 ModelScope 下载模型

下载 [Ling-3.0-tiny 底模](https://www.modelscope.cn/models/inclusionAI/Ling-3.0-tiny) 和 [JEV 适配器](https://www.modelscope.cn/models/AsystemAReno/Ling-3.0-tiny-JEV)。已安装 `modelscope` 和 `tensorboard` 时可跳过第一行。

```bash
python3 -m pip install modelscope tensorboard
modelscope download --model inclusionAI/Ling-3.0-tiny --local_dir ./base
modelscope download --model AsystemAReno/Ling-3.0-tiny-JEV --local_dir ./jev
```

### 启动 Dashboard

```bash
areno dashboard --start --port 8000
```

在浏览器中打开 <http://127.0.0.1:8000>。

### 训练一轮

```bash
areno train --sgl-jev --backend cuda --qlora \
  --ckpt ./base --lora-adapter-path ./jev \
  --dataset-path ./train.jsonl --save-path ./bee-ft \
  --metrics-log-dir ./bee-ft/events \
  --lora-rank 16 --lora-alpha 32 --lr 2e-4 \
  --max-context-len 4096 --world-size 1 --tp-size 1 \
  --batch-size 4 --mini-bs 1 --epochs 1 --seed 2026
```

## 提交作业

1. 训练过程截图一张。
2. Dashboard 中本次训练的 Loss 曲线截图一张。

**Loss 曲线示例**

![交叉熵损失随训练步数变化的示例曲线](assets/loss-curve.png)
