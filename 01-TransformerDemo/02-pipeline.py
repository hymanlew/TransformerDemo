"""
pipeline 作用：
- 将数据预处理、模型调用、结果后处理三部分组装成的流水线（管道），使能够直接输入文本并获得最终的答案。
- 实现流程：Tokenizer -> model -> post processing（positive、negative 积极的，消极的）
"""
from transformers.pipelines import SUPPORTED_TASKS
from pprint import pprint

# 查看 Pipeline 支持的任务类型
pprint(SUPPORTED_TASKS.keys())

for k, v in SUPPORTED_TASKS.items():
    print(k, v)

# -----------------------------------

from transformers import pipeline, QuestionAnsweringPipeline

# Pipeline 的创建与使用
# 根据任务类型直接创建 Pipeline, 如果不指定模型的话，默认都是英文的模型
# 任务类型是固定的（硬编码），任务类型及对应的模型，就在 SUPPORTED_TASKS 中
pipe = pipeline("text-classification")
# 直接输入文本，它就会自动解析
pipe(["very good!", "vary bad!"])

# 指定任务类型，再指定模型，创建基于指定模型的 Pipeline（中文解析）
# https://huggingface.co/models
pipe = pipeline("text-classification", model="uer/roberta-base-finetuned-dianping-chinese")
pipe("我觉得不太行！")

# -----------------------------------

from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 预先加载模型，再创建 Pipeline，这种方式必须同时指定 model 和 tokenizer
# 这里是序列分类的模型
model = AutoModelForSequenceClassification.from_pretrained("uer/roberta-base-finetuned-dianping-chinese")
tokenizer = AutoTokenizer.from_pretrained("uer/roberta-base-finetuned-dianping-chinese")
pipe = pipeline("text-classification", model=model, tokenizer=tokenizer)
pipe("我觉得不太行！")

# 现在时的模型，是运行在 CPU 上的，因为没有显示指定运行在 GPU
print(pipe.model.device)

# -----------------------------------

# 查看运行在 CPU 与 GPU 上的时间差距
import torch
import time

def calac(pipe : pipeline):
    times = []
    for i in range(100):
        torch.cuda.synchronize()
        start = time.time()
        pipe("我觉得不太行！")
        torch.cuda.synchronize()
        end = time.time()
        times.append(end - start)
    print(sum(times) / 100)

# 使用 CPU 进行推理（不带 device）
pipe = pipeline("text-classification", model="uer/roberta-base-finetuned-dianping-chinese", device=0)
print(pipe.model.device)
calac(pipe)

# 使用GPU进行推理，显示指定 GPU 设备（device 表示第几张显卡）
pipe = pipeline("text-classification", model="uer/roberta-base-finetuned-dianping-chinese", device=0)
print(pipe.model.device)
calac(pipe)


# 确定 Pipeline 各个参数（以阅读理解为例）
qa_pipe = pipeline("question-answering", model="uer/roberta-base-chinese-extractive-qa")
print(qa_pipe)

# 这个 pipeline 就是导入的包，实现类。在上一句中也会打印出来。直接可以点击阅读到源码中去看
# QuestionAnsweringPipeline
qa_pipe(question="中国的首都是哪里？", context="中国的首都是北京", max_answer_len=1)

# -----------------------------------

import requests
from PIL import Image
from PIL import ImageDraw

# 其他 Pipeline 示例，0 样本的目标检测（创建的就是 zero-shot-pipeline）
checkpoint = "google/owlvit-base-patch32"
detector_pipe = pipeline(model=checkpoint, task="zero-shot-object-detection")
# 是一个沙滩，上面有一块布，布上有帽子，眼镜，书等等
url = "https://unsplash.com/photos/oj0zeY2Ltk4/download?ixid=MnwxMjA3fDB8MXxzZWFyY2h8MTR8fHBpY25pY3xlbnwwfHx8fDE2Nzc0OTE1NDk&force=true&w=640"
im = Image.open(requests.get(url, stream=True).raw)
predictions = detector_pipe(
    im,
    # 直接以文本的方式问大模型，也没有提供示例，所以叫 zero shot
    candidate_labels=["hat", "sunglasses", "book"],
)
# 会打印出找到的物品，及其对应的坐标位置
print(predictions)

# 在图片上画出来找到的物品
draw = ImageDraw.Draw(im)
for prediction in predictions:
    # 坐标
    box = prediction["box"]
    # 物品名字
    label = prediction["label"]
    # 匹配的分数
    score = prediction["score"]
    xmin, ymin, xmax, ymax = box.values()
    # 画一个长方形
    draw.rectangle((xmin, ymin, xmax, ymax), outline="red", width=1)
    # 在长方形左上角，写上指定的字
    draw.text((xmin, ymin), f"{label}: {round(score,2)}", fill="red")

# -----------------------------------

# Pipeline 背后的实现
from transformers import *
import torch

# - Step1 初始化 Tokenizer
# - Step2 初始化 Model
tokenizer = AutoTokenizer.from_pretrained("uer/roberta-base-finetuned-dianping-chinese")
model = AutoModelForSequenceClassification.from_pretrained("uer/roberta-base-finetuned-dianping-chinese")

# - Step3 数据预处理
#   - 返回 pytorch tensor
input_text = "我觉得不太行！"
inputs = tokenizer(input_text, return_tensors="pt")
print(inputs)

# - Step4 模型预测
res = model(**inputs)
print(res)

# - Step5 结果后处理
# 将预测结果重新整理（规一化），规划到 0~1 之间，且总和为 1
logits = torch.softmax(res.logits, dim=-1)
print(logits)

# 将规整后的结果，取最大值，获取其值
# 这个值就对应着 model 的 config 中的 id2label（0 negative消极，1 positive积极）
pred = torch.argmax(logits).item()
print(pred)

result = model.config.id2label.get(pred)
print(result)

