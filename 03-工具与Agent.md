# 03. 工具与 Agent

## 学习目标

本章掌握：

1. Tool 的设计方法。
2. LangChain Agent 的执行循环。
3. 带工具、结构化输出、memory 的 Agent。

## 1. Tool 是什么

Tool 是模型能调用的外部能力，本质是一个有类型、有描述的函数。

![Agent 工具调用循环](./assets/02-agent-tool-loop.svg)

模型不会真的“执行 Python”。它做的是：

```text
判断是否需要工具
  -> 选择工具
  -> 生成参数
  -> 等待工具结果
  -> 基于结果继续回答
```

好工具的特征：

| 设计点 | 好写法 | 差写法 |
|---|---|---|
| 名称 | `calculate_discount` | `do_it` |
| 参数 | `price: float, rate: float` | `x, y` |
| docstring | 说明用途、参数、单位 | “计算一下” |
| 返回值 | 简洁、稳定 | 巨大原始对象 |
| 权限 | 工具内部校验 | 完全信任模型 |

## 2. 第一个工具 Agent

文件：`src/04_tool_agent.py`

```python
from langchain.agents import create_agent
from langchain.tools import tool
from src.settings import get_chat_model


@tool
def calculate_discount(price: float, rate: float) -> float:
    """Calculate discounted price. rate is a decimal, for example 0.2 means 20% off."""
    return round(price * (1 - rate), 2)


agent = create_agent(
    model=get_chat_model(temperature=0),
    tools=[calculate_discount],
    system_prompt=(
        "你是一个严谨的电商价格助手。"
        "遇到折扣、满减、价格计算时必须调用工具，不要心算。"
    ),
)

result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "一件商品 199 元，打八折后多少钱？"}
        ]
    }
)

print(result["messages"][-1].content)
```

运行：

```bash
PYTHONPATH=. uv run python src/04_tool_agent.py
```

观察点：

- 如果打开 LangSmith trace，可以看到工具调用步骤。
- docstring 越清楚，模型越容易正确调用。
- 工具返回值越简洁，后续推理越稳定。

练习：

1. 增加工具 `calculate_full_reduction(total: float, threshold: float, discount: float)`。
2. 提问：“满 300 减 40，买了 328 元，最后多少钱？”
3. 检查模型是否选对工具。

## 3. Agent loop

LangChain Agent 可以理解成：

```text
输入消息
  -> 模型判断是否需要工具
  -> 如果需要，生成 tool call
  -> 执行工具
  -> 工具结果放回消息列表
  -> 模型继续判断
  -> 直到生成最终回答
```

普通模型调用只生成一次。Agent 可以围绕工具执行多步循环。

## 4. 带结构化输出的 Agent

文件：`src/05_agent_structured.py`

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool
from src.settings import get_chat_model


class TravelPlan(BaseModel):
    city: str
    days: int
    budget_level: str = Field(description="low, medium, high")
    must_do: list[str]


@tool
def get_city_tip(city: str) -> str:
    """Get local travel tip for a city."""
    tips = {
        "杭州": "西湖、灵隐寺、龙井村适合 2 到 3 天慢游。",
        "上海": "外滩、武康路、博物馆和城市漫步适合 2 到 4 天。",
    }
    return tips.get(city, "暂无本地建议。")


agent = create_agent(
    model=get_chat_model(
        temperature=0,
        extra_body={"thinking": {"type": "disabled"}},
    ),
    tools=[get_city_tip],
    system_prompt="你是一个旅行规划助手。制定计划前先查询城市建议。",
    response_format=TravelPlan,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "给我一个杭州 3 天游计划，中等预算。"}]}
)

print(result["structured_response"])
```

运行：

```bash
PYTHONPATH=. uv run python src/05_agent_structured.py
```

观察点：

- 最终结构化结果在 `result["structured_response"]`。
- 业务系统可以直接保存结构化计划。
- 因为这里使用了 `response_format=TravelPlan`，属于结构化输出场景，所以模型初始化时显式关闭 thinking。

## 5. 多轮记忆

文件：`src/06_memory.py`

```python
from langchain.agents import create_agent
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver
from src.settings import get_chat_model

agent = create_agent(
    model=get_chat_model(temperature=0),
    tools=[],
    system_prompt="你是一个简洁的学习教练。",
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": str(uuid7())}}

agent.invoke(
    {"messages": [{"role": "user", "content": "我叫小林，正在学 LangChain。"}]},
    config=config,
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么？我在学什么？"}]},
    config=config,
)

print(result["messages"][-1].content)
```

运行：

```bash
PYTHONPATH=. uv run python src/06_memory.py
```

关键概念：

| 概念 | 说明 |
|---|---|
| `thread_id` | 一段对话或任务的唯一标识 |
| checkpointer | 保存消息历史和中间状态 |
| memory | 本质是被保存并重新传入的上下文 |

生产注意：

- `InMemorySaver` 只适合本地实验。
- 生产要使用数据库持久化 checkpointer。
- 不要把所有历史无脑塞进上下文，要做摘要、裁剪、检索。

## 6. 工具安全

工具按风险分层：

![工具风险分层](./assets/03-tool-risk-layers.svg)

| 风险 | 示例 | 处理方式 |
|---|---|---|
| 低 | 查天气、计算、查公开文档 | 可直接执行 |
| 中 | 查订单、查用户资料 | 权限校验和审计 |
| 高 | 发邮件、退款、删数据、执行命令 | 人工确认、白名单、强校验 |

不要指望一句 prompt 阻止所有高风险动作。安全逻辑要写在工具和流程里。

## 本章验收

你应该能回答：

1. Tool 的 docstring 为什么重要？
2. `create_agent` 至少需要哪些组成部分？
3. `thread_id` 和 memory 的关系是什么？
4. 为什么高风险工具不能只靠 prompt 管？
