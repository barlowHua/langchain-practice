# 02. LangChain 基础：Model、Prompt、结构化输出

## 学习目标

本章掌握 LangChain 的三个基础能力：

1. 模型调用。
2. Message / Prompt 设计。
3. 结构化输出。

## 1. Model 是什么

模型负责理解和生成，但默认有局限：

- 不知道你的私有数据。
- 不能天然访问 API 或数据库。
- 输出自然语言，不一定稳定。
- 没有长期状态，除非你传入历史或使用 memory。

所以真实项目会逐步引入 prompt、tools、structured output、memory 和 graph。

## 2. 最小模型调用

文件：`src/01_model.py`

```python
from src.settings import get_chat_model

model = get_chat_model(temperature=0)

response = model.invoke("用三句话解释 LangChain 是什么。")
print(response.content)
```

运行：

```bash
PYTHONPATH=. uv run python src/01_model.py
```

观察点：

- `response` 是消息对象，不是纯字符串。
- `response.content` 才是文本内容。
- `temperature=0` 输出更稳定。
- `temperature=0.8` 输出更发散。

练习：

1. 把问题改成“LangGraph 是什么”。
2. 连续运行三次，观察输出是否一致。
3. 把 temperature 改成 `0.8` 再运行三次。

## 3. Message 和 Prompt

LLM 对话不是简单字符串，而是消息列表。

| role | 作用 |
|---|---|
| system | 定义身份、规则、边界、输出格式 |
| user | 用户输入 |
| assistant | 模型历史回复 |
| tool | 工具调用结果 |

好的 system prompt 应包括：

```text
角色：你是谁
目标：你要完成什么
规则：必须做什么，禁止做什么
上下文：能依据什么信息回答
输出：必须以什么格式返回
失败：信息不足时怎么处理
```

文件：`src/02_prompt.py`

```python
from src.settings import get_chat_model

model = get_chat_model(temperature=0)

messages = [
    {
        "role": "system",
        "content": (
            "你是一个严谨的 AI 工程助教。"
            "回答必须分为：概念、例子、常见误区。"
            "如果信息不足，明确说“信息不足”。"
        ),
    },
    {"role": "user", "content": "什么是 tool calling？"},
]

response = model.invoke(messages)
print(response.content)
```

运行：

```bash
PYTHONPATH=. uv run python src/02_prompt.py
```

观察点：

- system prompt 会显著影响输出结构。
- 删除 system prompt 后，输出格式会更不可控。

## 4. 为什么需要结构化输出

自然语言适合给人读，结构化输出适合给系统用。

不稳定输出：

```text
用户想学习 LangGraph，难度中等，建议先看状态图。
```

稳定输出：

```json
{
  "topic": "LangGraph",
  "level": "beginner",
  "next_step": "学习 StateGraph",
  "confidence": 0.82
}
```

只要后续代码要依赖模型输出，就应该优先使用结构化输出。

## 5. Pydantic 结构化输出

文件：`src/03_structured_output.py`

```python
from pydantic import BaseModel, Field
from src.settings import get_chat_model


class LearningIntent(BaseModel):
    topic: str = Field(description="用户要学习的主题")
    level: str = Field(description="beginner, intermediate, advanced 三选一")
    next_step: str = Field(description="建议用户下一步做什么")
    confidence: float = Field(description="0 到 1 之间的置信度")


model = get_chat_model(
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)
structured_model = model.with_structured_output(LearningIntent)

message = [
    {
        "role": "system",
        "content": (
            "请以 JSON 格式输出，且只输出 JSON，不要输出解释文字。"
            "字段必须是：topic, level, next_step, confidence。"
            "level 只能是 beginner、intermediate、advanced 之一；confidence 是 0 到 1 的数字。"
        ),
    },
    {
        "role": "user",
        "content": "我会Python，但不懂LangGraph，想做一个客服Agent。"
    }
]

result = structured_model.invoke(message)
    
print(result)
print(result.topic)
print(result.next_step)
```

运行：

```bash
PYTHONPATH=. uv run python src/03_structured_output.py
```

观察点：

- `result` 是 `LearningIntent` 对象。
- 你可以直接访问 `result.topic`。
- 不需要自己解析 JSON 字符串。
- 使用 DeepSeek 等默认开启 thinking 的 OpenAI-compatible 后端时，结构化输出建议显式传 `extra_body={"thinking": {"type": "disabled"}}`，减少 reasoning 内容对结构化解析的干扰。

练习：

1. 增加字段 `risks: list[str]`。
2. 增加字段 `estimated_days: int`。
3. 输入一个模糊需求，看模型如何填字段。

## 本章验收

你应该能回答：

1. `model.invoke("...")` 和 `model.invoke([...messages])` 有什么区别？
2. system prompt 适合写什么，不适合写什么？
3. 为什么结构化输出比“要求模型输出 JSON”更可靠？
