# LangChain Chain Demo - 基础 LCEL 语法

这是一个展示 LangChain 基础 LCEL 语法的示例项目。

## 文件说明

- `demo.py`: 包含四个示例代码，展示了 LangChain 中基础 LCEL 语法的使用方法
- `.env`: 环境变量配置文件（需要填写自己的 API 密钥）

## 示例内容

### 示例 1: LCEL 语法的使用
使用 `|` 符号创建链，结合 PromptTemplate、ChatOpenAI 和 JsonOutputParser

### 示例 2: 基于 LCEL 的简单链
创建一个简单的数学问题解答链

### 示例 3: 基于 LCEL 的顺序链
创建两个链，先解释概念，再对解释进行总结

### 示例 4: 处理文档的链
使用 LCEL 创建一个处理多个文档的链

## 依赖安装

```bash
pip install langchain langchain-openai langchain-community python-dotenv
```

## 运行方式

1. 在 `.env` 文件中填写自己的 API 密钥和基础 URL
2. 运行 `python demo.py`

## 环境配置

在 `.env` 文件中配置以下环境变量：

```
OPENAI_API_KEY1=你的API密钥
OPENAI_BASE_URL=API基础URL
```

## 支持的模型

本项目使用 DeepSeek 支持的模型 `deepseek-chat`，你也可以根据需要修改为其他支持的模型。
