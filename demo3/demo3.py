# 导入依赖包
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
import os
import dotenv
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# 加载环境变量
dotenv.load_dotenv()

# 设置 OpenAI API 密钥和基础 URL
os.environ['OPENAI_API_KEY'] = os.getenv("OPENAI_API_KEY1")
os.environ['OPENAI_BASE_URL'] = os.getenv("OPENAI_BASE_URL")

# 初始化语言模型 - 使用 DeepSeek 支持的模型
chat_model = ChatOpenAI(model="deepseek-chat")

print("=== 示例 1: create_stuff_documents_chain 的使用 ===")
# 定义提示词模板
prompt = PromptTemplate.from_template("""
基于文档内容，回答以下问题：

文档：
{docs}

问题：{question}
""")

# 准备文档
docs = [
    Document(
        page_content="苹果，学名Malus pumila Mill.，别称西洋苹果、柰，属于蔷薇科苹果属的植物。苹果是全球最广泛种植和销售的水果之一，具有悠久的栽培历史和广泛的分布范围。苹果的原始种群主要起源于中亚的天山山脉附近，尤其是现代哈萨克斯坦的阿拉木图地区，提供了所有现代苹果品种的基因库。苹果通过早期的贸易路线，如丝绸之路，从中亚向外扩散到全球各地。"
    ),
    Document(
        page_content="香蕉是黄色的水果，主要产自热带地区。香蕉富含钾元素，对心脏健康有益。"
    ),
    Document(
        page_content="蓝莓是蓝色的浆果，含有抗氧化物质。蓝莓被称为超级食物，对眼睛和大脑都有好处。"
    )
]

# 格式化文档内容
def format_docs(docs_list):
    return "\n".join([doc.page_content for doc in docs_list])

# 创建链
document_chain = (
    {"docs": lambda x: format_docs(x["docs"]), "question": RunnablePassthrough()}
    | prompt
    | chat_model
    | StrOutputParser()
)

# 执行链
result = document_chain.invoke({"docs": docs, "question": "香蕉是什么颜色的？有什么好处？"})
print(f"问题：香蕉是什么颜色的？有什么好处？")
print(f"答案：{result}")

print("\n=== 示例 2: RunnableParallel 的使用（并行执行）===")
# 定义两个独立的提示词
prompt_joke = ChatPromptTemplate.from_messages([
    ("system", "你是一个幽默大师"),
    ("human", "给我讲一个关于{topic}的笑话"),
])

prompt_fact = ChatPromptTemplate.from_messages([
    ("system", "你是一个知识渊博的教授"),
    ("human", "给我讲一个关于{topic}的有趣事实"),
])

# 创建两个独立的链
joke_chain = prompt_joke | chat_model | StrOutputParser()
fact_chain = prompt_fact | chat_model | StrOutputParser()

# 使用 RunnableParallel 并行执行
parallel_chain = RunnableParallel(
    joke=joke_chain,
    fact=fact_chain
)

# 执行并行链
result = parallel_chain.invoke({"topic": "人工智能"})
print(f"话题：人工智能")
print(f"笑话：{result['joke']}")
print(f"事实：{result['fact']}")

print("\n=== 示例 3: RunnablePassthrough 的使用（数据传递）===")
# 创建一个链，将输入数据传递给多个步骤
prompt_analysis = ChatPromptTemplate.from_messages([
    ("system", "你是一个文本分析专家"),
    ("human", "分析以下文本的情感和主题：\n\n{text}"),
])

prompt_summary = ChatPromptTemplate.from_messages([
    ("system", "你是一个总结专家"),
    ("human", "用一句话总结以下文本：\n\n{text}"),
])

# 创建分析链
analysis_chain = prompt_analysis | chat_model | StrOutputParser()

# 创建总结链
summary_chain = prompt_summary | chat_model | StrOutputParser()

# 使用 RunnablePassthrough 创建一个链，同时进行分析和总结
full_chain = RunnableParallel(
    analysis=analysis_chain,
    summary=summary_chain,
    original=RunnablePassthrough()
)

# 执行链
text = "今天天气真好，阳光明媚，我感到非常开心和满足。"
result = full_chain.invoke({"text": text})
print(f"原文：{text}")
print(f"分析：{result['analysis']}")
print(f"总结：{result['summary']}")

print("\n=== 示例 4: 链式调用与数据转换 ===")
# 定义一个复杂的链，包含多个转换步骤
prompt_step1 = ChatPromptTemplate.from_messages([
    ("system", "你是一个翻译专家"),
    ("human", "将以下英文翻译成中文：\n\n{text}"),
])

prompt_step2 = ChatPromptTemplate.from_messages([
    ("system", "你是一个文本改写专家"),
    ("human", "将以下中文改写成更正式的表达：\n\n{text}"),
])

prompt_step3 = ChatPromptTemplate.from_messages([
    ("system", "你是一个总结专家"),
    ("human", "用一句话总结以下内容：\n\n{text}"),
])

# 创建链式调用
def extract_content(response):
    return {"text": response}

chain = (
    prompt_step1
    | chat_model
    | StrOutputParser()
    | (lambda x: {"text": x})
    | prompt_step2
    | chat_model
    | StrOutputParser()
    | (lambda x: {"text": x})
    | prompt_step3
    | chat_model
    | StrOutputParser()
)

# 执行链
english_text = "Artificial intelligence is changing the world in many ways."
result = chain.invoke({"text": english_text})
print(f"原文（英文）：{english_text}")
print(f"最终总结：{result}")

print("\n=== 示例 5: 条件分支链 ===")
# 定义两个不同的处理链
prompt_positive = ChatPromptTemplate.from_messages([
    ("system", "你是一个积极向上的导师"),
    ("human", "用积极的方式解读以下内容：\n\n{text}"),
])

prompt_negative = ChatPromptTemplate.from_messages([
    ("system", "你是一个批判性思考者"),
    ("human", "用批判的方式分析以下内容：\n\n{text}"),
])

# 创建两个链
positive_chain = prompt_positive | chat_model | StrOutputParser()
negative_chain = prompt_negative | chat_model | StrOutputParser()

# 创建一个函数来决定使用哪个链
def route_chain(inputs):
    text = inputs["text"]
    mode = inputs.get("mode", "positive")
    
    if mode == "positive":
        return positive_chain.invoke({"text": text})
    else:
        return negative_chain.invoke({"text": text})

# 测试条件分支
text_to_analyze = "失败是成功之母"
print(f"文本：{text_to_analyze}")
print(f"积极解读：{route_chain({'text': text_to_analyze, 'mode': 'positive'})}")
print(f"批判分析：{route_chain({'text': text_to_analyze, 'mode': 'negative'})}")

print("\n所有示例执行完成！")
