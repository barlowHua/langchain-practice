# 04. LangGraph 工作流

## 学习目标

本章掌握：

1. 为什么复杂业务流程需要 LangGraph。
2. State、Node、Edge、Conditional edge 的设计方法。
3. 如何在 LangGraph 节点中使用 LLM。

## 1. 为什么需要 LangGraph

当业务有明确流程时，不应该完全交给 Agent 自由发挥。

![LangGraph 工作流思维](./assets/04-langgraph-workflow.svg)

例如客服系统：

```text
读取用户问题
  -> 分类：退款 / 技术问题 / 投诉 / 其他
  -> 检索知识库
  -> 生成回复
  -> 如果高风险，进入人工审核
  -> 发送回复
```

这类任务更像工作流，而不是聊天。LangGraph 的价值是把流程做成可执行、可测试、可恢复的图。

## 2. 四个核心概念

| 概念 | 类比 | 作用 |
|---|---|---|
| State | 表单 / 上下文对象 | 保存当前任务必要信息 |
| Node | 一个处理步骤 | 读 state，返回 state 更新 |
| Edge | 流程连线 | 决定下一步 |
| Conditional edge | 条件分支 | 根据 state 动态路由 |

设计顺序：

```text
先画流程
再定义 state
再写节点函数
再连边
最后测试节点和整体图
```

## 3. 不调用模型的最小图

这个最小图最终会被连接成下面的结构：

![LangGraph 最小图线框](./assets/08-langgraph-minimal-wireframe.svg)

读图方式：

1. `START` 是图的入口。
2. `classify` 节点读取 `question`，写入 `category`。
3. `choose_route` 根据 `category` 返回 `refund`、`technical` 或 `general`。
4. `add_conditional_edges` 根据返回值跳到对应回答节点。
5. 每个回答节点执行完后都通过普通 `add_edge` 连接到 `END`。

文件：`src/07_langgraph_basic.py`

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class SupportState(TypedDict):
    question: str
    category: str
    answer: str


def classify(state: SupportState):
    question = state["question"]
    if "退款" in question or "退钱" in question:
        return {"category": "refund"}
    if "报错" in question or "崩溃" in question:
        return {"category": "technical"}
    return {"category": "general"}


def answer_refund(state: SupportState):
    return {"answer": "退款问题需要核对订单状态，请提供订单号。"}


def answer_technical(state: SupportState):
    return {"answer": "技术问题请提供报错截图、操作步骤和设备信息。"}


def answer_general(state: SupportState):
    return {"answer": "请补充更多背景信息，我会继续协助。"}


def choose_route(state: SupportState):
    return state["category"]


builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("answer_refund", answer_refund)
builder.add_node("answer_technical", answer_technical)
builder.add_node("answer_general", answer_general)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    choose_route,
    {
        "refund": "answer_refund",
        "technical": "answer_technical",
        "general": "answer_general",
    },
)
builder.add_edge("answer_refund", END)
builder.add_edge("answer_technical", END)
builder.add_edge("answer_general", END)

graph = builder.compile()

print(graph.invoke({"question": "我要退款", "category": "", "answer": ""}))
print(graph.invoke({"question": "App 一打开就崩溃", "category": "", "answer": ""}))
```

运行：

```bash
PYTHONPATH=. uv run python src/07_langgraph_basic.py
```

观察点：

- 这是完全确定性的图，不依赖 LLM。
- 节点只返回需要更新的字段。
- 条件路由由 `choose_route` 控制。

练习：

1. 增加 `billing` 分类。
2. 增加 `answer_billing` 节点。
3. 输入：“我被扣了两次钱”。

## 4. 在节点里使用 LLM

不是每个节点都要用 LLM。科学做法是分类：

| 节点类型 | 是否需要 LLM |
|---|---|
| 数据校验 | 通常不需要 |
| 权限判断 | 不应该交给 LLM |
| 文本分类 | 可以用 LLM，也可以用规则 |
| 数据库查询 | 不需要 LLM 直接执行 |
| 生成回复 | 常用 LLM |
| 是否退款、删除、发送 | 必须用确定性规则和人审 |

## 5. LLM 分类节点

文件：`src/08_langgraph_llm.py`

```python
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from src.settings import get_chat_model


class Classification(BaseModel):
    category: Literal["refund", "technical", "general"] = Field(description="问题分类")
    confidence: float = Field(description="0 到 1 的置信度")


class SupportState(TypedDict):
    question: str
    category: str
    confidence: float
    answer: str


model = get_chat_model(
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)
classifier = model.with_structured_output(Classification)


def classify_with_llm(state: SupportState):
    result = classifier.invoke(
        [
            {
                "role": "system",
                "content": "你是客服问题分类器。只能分类为 refund、technical、general。请以 JSON 格式输出，只输出 JSON。字段必须是 category 和 confidence。",
            },
            {"role": "user", "content": state["question"]},
        ]
    )
    return {"category": result.category, "confidence": result.confidence}


def answer_refund(state: SupportState):
    return {"answer": "这是退款问题。请提供订单号，我会帮你核对退款条件。"}


def answer_technical(state: SupportState):
    return {"answer": "这是技术问题。请提供报错信息、复现步骤和设备环境。"}


def answer_general(state: SupportState):
    return {"answer": "这是通用问题。请补充你的具体目标或背景。"}


def route(state: SupportState):
    if state["confidence"] < 0.6:
        return "general"
    return state["category"]


builder = StateGraph(SupportState)
builder.add_node("classify", classify_with_llm)
builder.add_node("answer_refund", answer_refund)
builder.add_node("answer_technical", answer_technical)
builder.add_node("answer_general", answer_general)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {
        "refund": "answer_refund",
        "technical": "answer_technical",
        "general": "answer_general",
    },
)
builder.add_edge("answer_refund", END)
builder.add_edge("answer_technical", END)
builder.add_edge("answer_general", END)

graph = builder.compile()

print(
    graph.invoke(
        {
            "question": "昨天付款后页面一直 500，但钱已经扣了",
            "category": "",
            "confidence": 0,
            "answer": "",
        }
    )
)
```

运行：

```bash
PYTHONPATH=. uv run python src/08_langgraph_llm.py
```

观察点：

- LLM 只负责分类，不负责整个业务流程。
- 低置信度时用确定性规则降级。
- 分类结果是结构化对象，方便路由。
- 这里使用 `with_structured_output(Classification)`，因此显式关闭 thinking，避免模型返回额外 reasoning 内容影响结构化解析。

## 本章验收

你应该能回答：

1. State 应该存什么，不应该存什么？
2. Node 应该返回完整 state 还是 state 更新？
3. conditional edge 解决什么问题？
4. 为什么不要让 LLM 直接决定是否退款？
