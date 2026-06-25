# 09. Codex 与 OpenAI 兼容模式

## 学习目标

本章解决你的实际使用方式：

1. Codex 作为 AI 编程助手，负责帮你改代码、写文档、跑命令。
2. LangChain 项目的运行时模型不依赖 Codex，也不要求 OpenAI API key。
3. 代码统一按 OpenAI-compatible 方式接入模型后端；DeepSeek 只是一个示例后端。

![Codex 与 OpenAI-compatible 后端分工](./assets/07-codex-deepseek-workflow.svg)

## 1. 先区分两个角色

| 角色 | 作用 | 项目里需要配置什么 |
|---|---|---|
| Codex | 帮你在本地写代码、改文档、运行测试、分析报错 | 不需要在项目里配置 Codex API |
| OpenAI-compatible 后端 | 你的 LangChain / LangGraph / Deep Agents 程序运行时调用的模型 | 需要该后端的 API key、base URL、model |

执行链路是：

```text
你 -> Codex：请帮我写一个 LangChain Agent
Codex -> 本地文件：生成 Python 代码
Python 程序 -> OpenAI-compatible API：运行时调用模型
```

所以 Codex 有没有 OpenAI API 权限，不影响你的项目调用 DeepSeek、OpenRouter、vLLM、LiteLLM 或企业模型网关。

## 2. 为什么用兼容模式

不要把业务代码写死到某个 provider：

```python
from langchain_deepseek import ChatDeepSeek
```

更推荐在学习项目里统一用：

```python
from langchain_openai import ChatOpenAI
```

然后通过环境变量切换：

```text
OPENAI_COMPAT_BASE_URL=https://api.deepseek.com
OPENAI_COMPAT_MODEL=deepseek-v4-flash
OPENAI_COMPAT_API_KEY=你的_deepseek_key
```

这样以后换后端时，业务代码不动，只改 `.env`：

| 后端 | 需要改什么 |
|---|---|
| DeepSeek | base URL、model、DeepSeek key |
| OpenRouter | base URL、model、OpenRouter key |
| vLLM | 本地或服务器 base URL、模型名 |
| LiteLLM | LiteLLM proxy base URL、模型名 |
| 企业网关 | 企业网关 base URL、模型名、内部 key |

## 3. 安装依赖

```bash
uv add langchain langgraph deepagents langchain-openai python-dotenv pydantic pytest
```

如果要用 OpenAI SDK 直接排障：

```bash
uv add openai
```

不用 `uv` 时：

```bash
pip install -U langchain langgraph deepagents langchain-openai python-dotenv pydantic pytest openai
```

## 4. `.env` 配置

以 DeepSeek 为例：

```bash
OPENAI_COMPAT_API_KEY=你的_deepseek_key
OPENAI_COMPAT_BASE_URL=https://api.deepseek.com
OPENAI_COMPAT_MODEL=deepseek-v4-flash

# 可选：LangSmith trace
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=你的_langsmith_key
LANGSMITH_PROJECT=langchain-practice
```

注意：

- `OPENAI_COMPAT_API_KEY` 里放的是兼容后端的 key，不是必须放 OpenAI 官方 key。
- 不要把真实 key 写进 Markdown、Git、AGENTS.md 或截图里。
- DeepSeek 当前官方文档列出的 OpenAI-compatible base URL 是 `https://api.deepseek.com`。

## 5. 统一模型入口

文件：`src/settings.py`

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

OPENAI_COMPAT_MODEL = os.getenv("OPENAI_COMPAT_MODEL", "deepseek-v4-flash")
OPENAI_COMPAT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "https://api.deepseek.com")
OPENAI_COMPAT_API_KEY = os.getenv("OPENAI_COMPAT_API_KEY")


def get_chat_model(temperature: float = 0, **kwargs):
    """Create the default OpenAI-compatible chat model used by all examples."""
    return ChatOpenAI(
        model=OPENAI_COMPAT_MODEL,
        api_key=OPENAI_COMPAT_API_KEY,
        base_url=OPENAI_COMPAT_BASE_URL,
        temperature=temperature,
        max_retries=2,
        **kwargs,
    )
```

以后所有示例都写：

```python
from src.settings import get_chat_model

model = get_chat_model(temperature=0)
```

不要在业务文件里散落模型名、base URL 和 API key。

### 结构化输出时关闭 thinking

DeepSeek 这类后端可能默认开启 thinking。普通问答可以保留默认行为，但当你使用结构化输出时，例如：

```python
model.with_structured_output(MySchema)
```

或：

```python
create_agent(..., response_format=MySchema)
```

建议创建模型时显式关闭 thinking：

```python
model = get_chat_model(
    temperature=0,
    extra_body={"thinking": {"type": "disabled"}},
)
```

原因是结构化输出需要模型严格返回 schema 所需内容，thinking 产生的 reasoning 内容可能增加解析和兼容风险。这个参数会通过 `**kwargs` 传给 `ChatOpenAI`，再由 OpenAI-compatible 请求体发送给后端。

## 6. 连通性检查

先确认环境变量能读到：

```bash
uv run python -c "import os; from dotenv import load_dotenv; load_dotenv(); print(bool(os.getenv('OPENAI_COMPAT_API_KEY')))"
```

输出应为：

```text
True
```

再确认 LangChain 能调用兼容后端：

```bash
uv run python - <<'PY'
from src.settings import OPENAI_COMPAT_MODEL, OPENAI_COMPAT_BASE_URL, get_chat_model

model = get_chat_model(temperature=0)
print("model:", OPENAI_COMPAT_MODEL)
print("base_url:", OPENAI_COMPAT_BASE_URL)
print(model.invoke("只回复 ok").content)
PY
```

如果失败，优先检查：

1. `OPENAI_COMPAT_API_KEY` 是否正确。
2. 账户余额或额度是否可用。
3. `OPENAI_COMPAT_BASE_URL` 是否正确。
4. 当前模型名是否可用。
5. `langchain-openai` 是否安装。
6. 网络是否能访问该 base URL。

## 7. 直接用 OpenAI SDK 排障

当你怀疑是 LangChain 封装问题时，可以用 OpenAI SDK 直接测兼容后端。

文件：`src/check_openai_compat.py`

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.environ["OPENAI_COMPAT_API_KEY"],
    base_url=os.environ["OPENAI_COMPAT_BASE_URL"],
)

response = client.chat.completions.create(
    model=os.environ["OPENAI_COMPAT_MODEL"],
    messages=[
        {"role": "system", "content": "你是一个简洁助手。"},
        {"role": "user", "content": "只回复 ok"},
    ],
    stream=False,
)

print(response.choices[0].message.content)
```

运行：

```bash
PYTHONPATH=. uv run python src/check_openai_compat.py
```

判断方式：

| 结果 | 说明 |
|---|---|
| 直接 SDK 成功，LangChain 失败 | 多半是 `langchain-openai` 参数、版本或封装兼容问题 |
| 直接 SDK 也失败 | 多半是 key、额度、网络、模型名或后端服务问题 |

## 8. DeepSeek 作为示例后端的注意点

截至 2026-06-22，DeepSeek 官方文档列出：

```text
base_url: https://api.deepseek.com
model: deepseek-v4-flash / deepseek-v4-pro
```

建议：

| 场景 | 推荐 |
|---|---|
| 日常学习、快速实验、工具调用 Agent | `deepseek-v4-flash` |
| 更复杂推理、报告质量要求更高 | `deepseek-v4-pro` |
| 旧教程中的 `deepseek-chat` | 只作为兼容 fallback，不建议新项目依赖 |
| 旧教程中的 `deepseek-reasoner` | 不适合本手册工具调用 Agent 示例 |

DeepSeek 官方说明 `deepseek-chat`、`deepseek-reasoner` 将在 2026-07-24 15:59 UTC 退役。LangChain 官方 DeepSeek 文档也说明 `deepseek-reasoner` 不支持 tool calling / structured output。本手册大量使用工具调用和结构化输出，所以不要把它作为默认模型。

## 9. 在 Codex 中怎么提需求

给 Codex 的需求要明确目录、目标、验证方式。例如：

```text
请按 /Users/huayafei/LangChain学习/03-工具与Agent.md 的说明，
在当前项目生成 src/04_tool_agent.py。
运行时模型使用 src/settings.py 里的 get_chat_model，
不要写死 DeepSeek provider，也不要要求 OpenAI 官方 API key。
写完后运行 PYTHONPATH=. uv run python src/04_tool_agent.py 验证。
```

再例如：

```text
请把这个 LangChain Agent 改成 OpenAI-compatible 兼容模式，
模型入口统一走 src/settings.py:get_chat_model，
base_url、model、api_key 都从环境变量读取。
```

## 10. 常见错误

### 1. 把 DeepSeek provider 写死在业务代码里

不推荐：

```python
from langchain_deepseek import ChatDeepSeek
```

推荐：

```python
from src.settings import get_chat_model
model = get_chat_model()
```

### 2. 误以为 `OPENAI_COMPAT_API_KEY` 必须是 OpenAI key

这里的命名表示“兼容 OpenAI API 协议的 key”。如果后端是 DeepSeek，就填 DeepSeek key。

### 3. 把 key 写进代码

错误：

```python
api_key = "sk-..."
```

正确：

```python
api_key = os.environ["OPENAI_COMPAT_API_KEY"]
```

### 4. 每个文件都写一遍模型配置

错误：

```python
ChatOpenAI(model="deepseek-v4-flash", base_url="https://api.deepseek.com")
```

散落在很多业务文件里。

正确：

```python
from src.settings import get_chat_model
model = get_chat_model()
```

## 本章验收

你应该能做到：

1. 说清楚 Codex 和 OpenAI-compatible 后端的分工。
2. 在 `.env` 中配置 `OPENAI_COMPAT_API_KEY`、`OPENAI_COMPAT_BASE_URL`、`OPENAI_COMPAT_MODEL`。
3. 用 `get_chat_model()` 调用兼容后端。
4. 用 OpenAI SDK 直连脚本排查连接问题。
5. 让 Codex 修改代码时，不再把项目绑定到 DeepSeek provider 或 OpenAI 官方 API key。
