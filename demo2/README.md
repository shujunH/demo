# LangChain Traditional Chains Demo

这是一个展示 LangChain 传统 Chain 使用方法的示例项目（使用 LCEL 实现）。

## 文件说明

- `demo2.py`: 包含四个示例代码，展示了 LangChain 中传统 Chain 的使用方法
- `.env`: 环境变量配置文件（需要填写自己的 API 密钥）

## 示例内容

### 示例 1: LLMChain 的使用
使用 LCEL 创建一个简单的数学问题解答链

### 示例 2: SimpleSequentialChain 的使用
创建两个链，先解释概念，再对解释进行总结

### 示例 3: SequentialChain 的使用
创建两个链，输入多个参数，先解释概念并举例，再对解释进行总结

### 示例 4: 多步骤顺序链
创建四个链：翻译成中文 -> 总结摘要 -> 识别语言 -> 评论

## 依赖安装

```bash
pip install langchain langchain-openai langchain-community python-dotenv
```

## 运行方式

1. 在 `.env` 文件中填写自己的 API 密钥和基础 URL
2. 运行 `python demo2.py`

## 环境配置

在 `.env` 文件中配置以下环境变量：

```
OPENAI_API_KEY1=你的API密钥
OPENAI_BASE_URL=API基础URL
```

## 支持的模型

本项目使用 DeepSeek 支持的模型 `deepseek-chat`，你也可以根据需要修改为其他支持的模型。
