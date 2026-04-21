# LangChain LCEL Advanced Demo

这是一个展示 LangChain LCEL 语法高级特性的示例项目。

## 文件说明

- `demo3.py`: 包含五个示例代码，展示了 LangChain 中 LCEL 语法的高级特性
- `.env`: 环境变量配置文件（需要填写自己的 API 密钥）

## 示例内容

### 示例 1: create_stuff_documents_chain 的使用
使用 LCEL 创建文档处理链，从多个文档中提取信息回答问题

### 示例 2: RunnableParallel 的使用
使用 RunnableParallel 并行执行两个独立的链（笑话和事实）

### 示例 3: RunnablePassthrough 的使用
使用 RunnablePassthrough 进行数据传递，同时对文本进行分析和总结

### 示例 4: 链式调用与数据转换
创建多步骤链：翻译 -> 改写 -> 总结

### 示例 5: 条件分支链
根据条件选择不同的处理链（积极解读 vs 批判分析）

## 依赖安装

```bash
pip install langchain langchain-openai langchain-community python-dotenv
```

## 运行方式

1. 在 `.env` 文件中填写自己的 API 密钥和基础 URL
2. 运行 `python demo3.py`

## 环境配置

在 `.env` 文件中配置以下环境变量：

```
OPENAI_API_KEY1=你的API密钥
OPENAI_BASE_URL=API基础URL
```

## 支持的模型

本项目使用 DeepSeek 支持的模型 `deepseek-chat`，你也可以根据需要修改为其他支持的模型。
