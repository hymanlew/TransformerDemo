import gradio as gr
from transformers import *
# from transformers import pipeline

# 样例1: 文本分类
# 通过 Interface 加载 pipeline 并启动服务
# 执行后会自动下载 pytorch 的对应的嵌入 model，默认是下载到本用户空间目录下的 cache 文件夹中
# （C:\Users\hyman\.cache\huggingface\hub）中
gr.Interface.from_pipeline(
    pipeline("text-classification", model="uer/roberta-base-finetuned-dianping.chinese")
).launch()

# 样例2: 阅读理解
gr. Interface.from_pipeline(
    # 第一个参数名是 Hugging Face 官方定义的标准任务名称，对应特定的数据处理流程和模型接口。
    # 这些标识符是在源码中硬编码的，所以不能随意写
    pipeline("question-answering", model="uer/roberta-base-chinese-extractive.qa")
).launch()

