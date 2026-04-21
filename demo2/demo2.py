# 导入依赖包
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
import os
import dotenv
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough

# 加载环境变量
dotenv.load_dotenv()

# 设置 OpenAI API 密钥和基础 URL
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY1")
os.environ['OPENAI_BASE_URL'] = os.getenv("OPENAI_BASE_URL")

# 初始化语言模型 - 使用 DeepSeek 支持的模型
chat_model = ChatOpenAI(model="deepseek-chat")

print("=== 示例 1: LLMChain 的使用（使用 LCEL 实现）===")
# 创建提示词模板
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "你是一个数学高手"),
    ("human", "帮我解决如下的数学问题：{question}")
])

# 使用 LCEL 创建链（模拟 LLMChain）
llm_chain = prompt_template | chat_model

# 调用链
response = llm_chain.invoke({"question": "1 + 2 * 3 = ?"})
print(f"问题：1 + 2 * 3 = ?")
print(f"答案：{response.content}")

print("\n=== 示例 2: SimpleSequentialChain 的使用（使用 LCEL 实现）===")
# 定义第一个链：解释概念
prompt1 = ChatPromptTemplate.from_messages([
    ("system", "你是一位精通各领域知识的知名教授"),
    ("human", "请你尽可能详细的解释一下：{input}"),
])

# 定义第二个链：总结内容
prompt2 = ChatPromptTemplate.from_messages([
    ("system", "你非常善于提取文本中的重要信息，并做出简短的总结"),
    ("human", "这是针对一个提问的完整的解释说明内容：{description}"),
    ("human", "请你根据上述说明，尽可能简短的输出重要的结论，请控制在20个字以内"),
])

# 使用 LCEL 创建顺序链
def format_description(inputs):
    return {"description": inputs.content}

simple_sequential_chain = prompt1 | chat_model | format_description | prompt2 | chat_model

# 调用链
response = simple_sequential_chain.invoke({"input": "什么是LangChain?"})
print(f"问题：什么是LangChain?")
print(f"总结：{response.content}")

print("\n=== 示例 3: SequentialChain 的使用（使用 LCEL 实现）===")
# 定义第一个链：解释概念
promptA = ChatPromptTemplate.from_messages([
    ("system", "你是一位精通各领域知识的知名教授"),
    ("human", "请你先尽可能详细的解释一下：{knowledge}，并且{action}"),
])

# 定义第二个链：总结内容
promptB = ChatPromptTemplate.from_messages([
    ("system", "你非常善于提取文本中的重要信息，并做出简短的总结"),
    ("human", "这是针对一个提问完整的解释说明内容：{schainA_chains_key}"),
    ("human", "请你根据上述说明，尽可能简短的输出重要的结论，请控制在100个字以内"),
])

# 使用 LCEL 创建顺序链
def format_for_summary(inputs):
    return {"schainA_chains_key": inputs.content}

sequential_chain = promptA | chat_model | format_for_summary | promptB | chat_model

# 调用链
response = sequential_chain.invoke({
    "knowledge": "中国足球为什么踢得烂",
    "action": "举一个实际的例子"
})
print(f"问题：中国足球为什么踢得烂，举一个实际的例子")
print(f"总结：{response.content}")

print("\n=== 示例 4: 多步骤顺序链（翻译->总结->识别语言->评论）===")
# 定义第一个链：翻译成中文
prompt_translate = ChatPromptTemplate.from_messages([
    ("system", "你是一个翻译专家"),
    ("human", "把下面内容翻译成中文:\n\n{content}"),
])

# 定义第二个链：总结摘要
prompt_summary = ChatPromptTemplate.from_messages([
    ("system", "你是一个总结专家"),
    ("human", "用一句话总结下面内容:\n\n{chinese_review}"),
])

# 定义第三个链：识别语言
prompt_language = ChatPromptTemplate.from_messages([
    ("system", "你是一个语言识别专家"),
    ("human", "下面内容是什么语言:\n\n{chinese_summary}"),
])

# 定义第四个链：评论
prompt_comment = ChatPromptTemplate.from_messages([
    ("system", "你是一个评论家"),
    ("human", "请使用指定的语言对以下内容进行评论:\n\n内容:{chinese_summary}\n\n语言:{language}"),
])

# 使用 LCEL 创建多步骤顺序链
# 步骤1: 翻译
def step1_translate(inputs):
    return prompt_translate | chat_model

# 步骤2: 总结
def step2_summary(chinese_review):
    return prompt_summary | chat_model

# 步骤3: 识别语言
def step3_language(chinese_summary):
    return prompt_language | chat_model

# 步骤4: 评论
def step4_comment(data):
    return prompt_comment | chat_model

# 测试内容
content = "Recently, we welcomed several new team members who have made significant contributions to their respective departments. I would like to recognize Jane Smith for her outstanding performance in customer service. Jane has consistently received positive feedback from our clients. Furthermore, please remember that the open enrollment period for our employee benefits program is fast approaching."

# 执行多步骤链
print(f"原文：{content[:100]}...")

# 步骤1: 翻译
chain1 = prompt_translate | chat_model
response1 = chain1.invoke({"content": content})
chinese_review = response1.content
print(f"翻译：{chinese_review[:100]}...")

# 步骤2: 总结
chain2 = prompt_summary | chat_model
response2 = chain2.invoke({"chinese_review": chinese_review})
chinese_summary = response2.content
print(f"总结：{chinese_summary}")

# 步骤3: 识别语言
chain3 = prompt_language | chat_model
response3 = chain3.invoke({"chinese_summary": chinese_summary})
language = response3.content
print(f"语言：{language}")

# 步骤4: 评论
chain4 = prompt_comment | chat_model
response4 = chain4.invoke({"chinese_summary": chinese_summary, "language": language})
comment = response4.content
print(f"评论：{comment}")

print("\n所有示例执行完成！")
