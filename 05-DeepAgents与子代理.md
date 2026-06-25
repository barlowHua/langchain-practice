# 05. Deep Agents 与子代理

## 学习目标

本章掌握：

1. Deep Agents 和 LangChain Agent 的区别。
2. 什么任务适合 Deep Agents。
3. 如何使用 subagents 进行上下文隔离和任务委托。

## 1. Deep Agents 解决什么问题

LangChain Agent 是精简、可组合的 harness。Deep Agents 是能力更完整的 harness。

典型复杂任务：

```text
帮我调研 LangGraph 的核心概念，比较它和 LangChain 的区别，
整理成一份可以给团队分享的学习报告。
```

这个任务包含：

- 拆解问题。
- 搜集资料。
- 保存中间结果。
- 压缩上下文。
- 委托子任务。
- 最后写报告。

Deep Agents 适合这种开放式、多步、上下文较长的任务。

## 2. Deep Agents 与 LangChain Agent 对比

| 维度 | LangChain Agent | Deep Agents |
|---|---|---|
| 默认能力 | 精简，可自己组合 | 规划、文件系统、上下文管理、子代理等能力更完整 |
| 控制度 | 更细 | 更偏开箱即用 |
| 适合任务 | 明确工具调用、业务助手 | 研究、报告、多步骤开放任务 |
| 学习难度 | 低到中 | 中 |
| 生产要求 | 需要 trace、测试、权限 | 同样需要 trace、测试、权限 |

## 3. 最小 Deep Agent

文件：`src/09_deep_agent_basic.py`

```python
from deepagents import create_deep_agent
from src.settings import get_chat_model


def get_learning_rule(topic: str) -> str:
    """Return learning rule for a technical topic."""
    rules = {
        "langchain": "先学模型、消息、工具、结构化输出，再学 create_agent。",
        "langgraph": "先画流程，再定义 state、node、edge、conditional edge。",
        "deepagents": "先理解它是带规划、文件系统、子代理能力的高层 harness。",
    }
    return rules.get(topic.lower(), "没有找到对应学习规则。")


agent = create_deep_agent(
    model=get_chat_model(temperature=0),
    tools=[get_learning_rule],
    system_prompt=(
        "你是 AI 工程学习教练。"
        "回答必须包含：学习顺序、练习任务、验收标准。"
    ),
)

result = agent.invoke(
    {
        "messages": [
            {"role": "user", "content": "我想学习 LangGraph，请给我三步计划。"}
        ]
    }
)

print(result["messages"][-1].content)
```

运行：

```bash
PYTHONPATH=. uv run python src/09_deep_agent_basic.py
```

观察点：

- Deep Agent 也可以接普通 Python 工具。
- 它适合复杂任务，但仍然依赖清晰 prompt 和安全工具。

## 4. 子代理为什么重要

子代理的核心价值是上下文隔离。

![Deep Agents 子代理架构](./assets/05-deepagents-subagents.svg)

```text
主 Agent：协调、决策、最终回答
研究子代理：搜索、阅读、整理资料
写作子代理：生成报告
审查子代理：检查漏洞、不确定性和格式
```

如果主 Agent 自己完成所有搜索和阅读，消息上下文会越来越臃肿。子代理可以把大量中间过程隔离起来，只把总结交回主 Agent。

适合使用子代理：

- 多步任务会污染主上下文。
- 某个子任务需要特殊指令。
- 某个子任务需要不同工具集。
- 主 Agent 应专注协调，而不是处理细节。

不适合使用子代理：

- 简单单步任务。
- 需要保留所有中间上下文。
- 子代理开销大于收益。

## 5. 带子代理的 Deep Agent

文件：`src/10_deep_agent_subagents.py`

```python
from deepagents import create_deep_agent
from src.settings import get_chat_model


def search_local_docs(query: str) -> str:
    """Search local documentation snippets by keyword."""
    docs = {
        "langchain": "LangChain 提供模型、工具、Agent、结构化输出等高层抽象。",
        "langgraph": "LangGraph 是低层编排框架，适合有状态、长任务、条件路由和恢复。",
        "deepagents": "Deep Agents 提供规划、文件系统、子代理和上下文管理等预置能力。",
    }
    query_lower = query.lower()
    hits = [v for k, v in docs.items() if k in query_lower or query_lower in v.lower()]
    return "\n".join(hits) if hits else "没有找到资料。"


research_subagent = {
    "name": "research-agent",
    "description": "用于深入调研 LangChain、LangGraph、Deep Agents 的概念和差异。",
    "system_prompt": (
        "你是技术研究员。"
        "必须调用 search_local_docs 搜集资料。"
        "输出限制在 300 字以内，包含：事实、推断、待验证。"
    ),
    "tools": [search_local_docs],
}

agent = create_deep_agent(
    model=get_chat_model(temperature=0),
    tools=[search_local_docs],
    subagents=[research_subagent],
    system_prompt=(
        "你是主协调 Agent。"
        "遇到需要比较或调研的问题，先委托 research-agent。"
        "最终输出面向工程师的学习建议。"
    ),
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "比较 LangChain、LangGraph、Deep Agents，告诉我先学哪个。",
            }
        ]
    }
)

print(result["messages"][-1].content)
```

运行：

```bash
PYTHONPATH=. uv run python src/10_deep_agent_subagents.py
```

观察点：

- 子代理是否被调用，取决于主 Agent 是否认为需要委托。
- `description` 越清楚，主 Agent 越容易选对子代理。
- 子代理工具集应该尽量小。

练习：

1. 增加 `writer-agent`，专门负责把研究结果写成 Markdown。
2. 增加 `review-agent`，专门检查缺失章节和不确定结论。
3. 修改主 Agent prompt，要求先 research，再 writer，再 review。

## 本章验收

你应该能回答：

1. Deep Agents 和 LangChain Agent 的差异是什么？
2. 子代理主要解决什么问题？
3. 为什么子代理的 `description` 很关键？
4. 什么任务不适合直接使用 Deep Agents？
