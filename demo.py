# 导入依赖包
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
import os
import dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

# 加载环境变量
dotenv.load_dotenv()

# 设置 OpenAI API 密钥和基础 URL
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY1")
os.environ['OPENAI_BASE_URL'] = os.getenv("OPENAI_BASE_URL")

# 初始化语言模型 - 使用 DeepSeek 支持的模型
chat_model = ChatOpenAI(model="deepseek-chat")

print("=== 示例 1: LCEL 语法的使用 ===")
# 定义Json解析器
parser = JsonOutputParser()

# 以PromptTemplate为例
prompt_template = PromptTemplate.from_template(
    template="回答用户的查询\n 满足的格式为{format_instructions}\n 问题为{question}\n",
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# 使用 | 符号创建链
chain = prompt_template | chat_model | parser

# 调用链
joke_query = "告诉我一个笑话。"
json_result = chain.invoke(input={"question": joke_query})
print(json_result)

print("\n=== 示例 2: 基于 LCEL 的简单链 ===")
# 创建提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个数学高手"),
    ("human", "帮我解决如下的数学问题：{question}")
])

# 使用 LCEL 创建链
math_chain = prompt | chat_model

# 调用链
response = math_chain.invoke({"question": "1 + 2 * 3 = ?"})
print(response.content)

print("\n=== 示例 3: 基于 LCEL 的顺序链 ===")
# 定义第一个链：解释概念
prompt1 = ChatPromptTemplate.from_messages([
    ("system", "你是一位精通各领域知识的知名教授"),
    ("human", "请你尽可能详细的解释一下：{knowledge}"),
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

sequential_chain = prompt1 | chat_model | format_description | prompt2 | chat_model

# 调用链
response = sequential_chain.invoke({"knowledge": "什么是LangChain?"})
print(response.content)

print("\n=== 示例 4: 处理文档的链 ===")
# 定义提示词模板
prompt = PromptTemplate.from_template("""
基于文档内容，回答以下问题：

文档：
{docs}

问题：香蕉是什么颜色的？
""")

# 准备文档
docs = [
    Document(
        page_content="苹果，学名Malus pumila Mill.，别称西洋苹果、柰，属于蔷薇科苹果属的植物。苹果是全球最广泛种植和销售的水果之一，具有悠久的栽培历史和广泛的分布范围。苹果的原始种群主要起源于中亚的天山山脉附近，尤其是现代哈萨克斯坦的阿拉木图地区，提供了所有现代苹果品种的基因库。苹果通过早期的贸易路线，如丝绸之路，从中亚向外扩散到全球各地。"
    ),
    Document(
        page_content="香蕉是黄色的水果，主要产自热带地区。"
    ),
    Document(
        page_content="蓝莓是蓝色的浆果，含有抗氧化物质。"
    )
]

# 格式化文档内容
def format_docs(inputs):
    return {"docs": "\n".join([doc.page_content for doc in inputs["docs"]])}

# 创建链
document_chain = format_docs | prompt | chat_model

# 执行链
result = document_chain.invoke({"docs": docs})
print(result.content)

print("\n所有示例执行完成！")
