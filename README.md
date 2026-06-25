# LangChain 学习手册

这是拆分后的章节版学习资料，适合按顺序学习，也适合后续按主题查找。

## 推荐阅读顺序

1. [00-学习路线与心智模型.md](./00-学习路线与心智模型.md)
2. [01-环境搭建.md](./01-环境搭建.md)
3. [02-LangChain基础.md](./02-LangChain基础.md)
4. [03-工具与Agent.md](./03-工具与Agent.md)
5. [04-LangGraph工作流.md](./04-LangGraph工作流.md)
6. [05-DeepAgents与子代理.md](./05-DeepAgents与子代理.md)
7. [06-实战项目-研究报告助理.md](./06-实战项目-研究报告助理.md)
8. [07-测试观测与生产化.md](./07-测试观测与生产化.md)
9. [08-检查题与官方资料.md](./08-检查题与官方资料.md)
10. [09-Codex与OpenAI兼容模式.md](./09-Codex与OpenAI兼容模式.md)

## 图示索引

这些图都放在 [assets](./assets/) 目录中，已嵌入相关章节：

![LLM 应用六层架构](./assets/01-llm-app-stack.svg)

![Agent 工具调用循环](./assets/02-agent-tool-loop.svg)

![LangGraph 工作流思维](./assets/04-langgraph-workflow.svg)

![Codex 与 OpenAI-compatible 后端分工](./assets/07-codex-deepseek-workflow.svg)

## 学习目标

学完后应能做到：

1. 解释 LangChain、LangGraph、Deep Agents 的定位和边界。
2. 用 LangChain 写模型调用、结构化输出、工具调用和 Agent。
3. 用 LangGraph 把业务流程拆成 state、node、edge、conditional edge。
4. 用 Deep Agents 构建带子代理的多步研究助理。
5. 给工具、流程和 Agent 输出加最小测试与质量门。
6. 说清楚一个 Agent 从 demo 到生产还缺哪些工程能力。
7. 在没有 OpenAI API key 的情况下，用 OpenAI-compatible 后端，例如 DeepSeek API，跑通本手册示例。

## 怎么使用这套文档

每章都按以下结构组织：

- 学习目标：本章要掌握什么。
- 核心概念：为什么需要这个能力。
- 动手实验：具体文件、代码、运行命令。
- 观察点：运行后要看什么。
- 练习：自己改一版。
- 验收：确认是否真的学会。

旧版完整手册仍保留在：

- `/Users/huayafei/langchain-learning-manual.md`
- `/Users/huayafei/langchain-learning-workbook.md`
