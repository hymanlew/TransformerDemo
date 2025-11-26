"""
- datasets 库是一个简单易用的数据集加载库，可以方便快捷的从本地或者
 HuggingFace Hub 加载数据集。
- 公开数据集地址（可直接加载免费使用）：https://huggingface.co/datasets
- 文档地址：https://huggingface.co/docs/datasets/index

- datasets 库的核心作用是高效加载、预处理数据，并自动将训练数据划分为训练集、验证集和测试集，
是为模型训练，及将企业私有数据（日志、用户输入）格式化（满足模型输入要求），提供了标准化数据管道。
- 数据集是用于训练、评估和优化模型的结构化数据集合，通过提供输入样本与目标结果的对应关系，使模型能够学习任务规律并验证其泛化能力。**是训练模型用的。**

核心优势
- 速度比 Pandas 快 10 倍以上（基于 Apache Arrow 格式）。
- 支持多线程/多进程加速（通过 `num_proc` 参数）。
- **跨框架兼容**：输出可直接用于 PyTorch、TensorFlow、JAX 等框架。
- **版本控制与可复现性**：数据集和数据处理脚本可版本化管理，确保实验可复现。
- **数据可视化**：快速查看数据统计和样本分布（通过 `.features` 和 `.to_pandas()`）

Datasets 基本使用
- 加载在线数据集（load_dataset）
- 加载数据集某一项任务（load_dataset）
- 按照数据集划分进行加载（load_dataset)
- 查看数据集（index and slice)
- 数据集划分（train_test _split)
- 数据选取与过滤（select and filter)
- 数据映射（map)
- 保存与加载（save_to_disk / load from_disk)
"""
from datasets import *

# 加载在线数据集（中文新闻标题数据集）
datasets = load_dataset("madao33/new-title-chinese")

# 加载数据集合集中的某一项任务，第一个是数据集，第二个是任务（这里是 布尔问答 任务）
boolq_dataset = load_dataset("super_glue", "boolq")

# 按照数据集划分进行加载，即仅加载训练集
dataset = load_dataset("madao33/new-title-chinese", split="train")
# 加载前 100 条
dataset = load_dataset("madao33/new-title-chinese", split="train[:100]")
# 加载前一半
dataset = load_dataset("madao33/new-title-chinese", split="train[:50%]")
# 整个集合分两次加载，一次一半
dataset = load_dataset("madao33/new-title-chinese", split=["train[:50%]", "train[50%:]"])

# 提取，查看数据集
print(datasets["train"][0])
print(datasets["train"]["title"][:5])
print(datasets["train"].column_names)

"""
数据集划分是为了防止模型在训练时偷看答案（过拟合），通过保留独立验证集/测试集来客观评估模型真实性能。
划分对象：数据集划分通常是对原始数据集的完整训练集（train split） 进行二次划分，生成新的子集（如 train → new_train + validation）。
小数据场景（<10k 样本）：80% 训练，10% 验证，10% 测试
大数据场景（>100k 样本）：98% 训练，1% 验证，1% 测试

为什么不全量加载？
训练效率：小比例数据用于快速原型验证（如调试代码时用 1% 数据）
资源限制：100GB 数据无法一次性加载到内存，需动态流式加载
特殊任务：Few-shot 学习故意限制训练样本数量

数据集划分的核心逻辑是 模拟模型在未知数据上的表现，通过比例控制与分层策略确保评估结果的可靠性。
"""
# 数据集划分, 将当前数据集按比例划分（全部数据为 1，指定的为测试集占比，剩余的是训练集）
dataset = boolq_dataset["train"]
dataset = datasets["train"]
dataset.train_test_split(test_size=0.1)


# 分类数据集再按照比例划分，使得划分出的类型占比比较均衡
# stratify_by_column 指定按标签分类，保证划分后的数据集中各类标签比例与原数据集一致，避免数据偏差
dataset.train_test_split(test_size=0.1, stratify_by_column="label")

"""
对数据集进行划分（训练集/测试集）、采样（前100条）、过滤（筛选特定内容）、转换（添加前缀）。
最终目标是为模型训练提供结构化和清洗后的数据。

在企业项目中，此类代码通常用于以下场景：
- 模型训练前的数据准备：确保数据格式统一、去除噪声数据、增强数据多样性。
- 快速验证模型原型：通过小样本（如 train[:100]）快速测试模型流程。
- 数据探索与分析（EDA）：通过过滤（如筛选含“中国”的标题）理解数据分布。
- 特征工程：通过 map 添加前缀或修改字段，构建适合模型输入的格式。

典型应用领域：
- 自然语言处理（NLP）：如新闻标题分类、文本生成。
- 问答系统：如使用 super_glue/boolq 训练问答模型。
- 数据质量检查：过滤无效样本或敏感内容（如政治相关标题）。
"""
# 数据选取与过滤
# 选取，选取索引为0和1的两条样本，用于调试或抽样检查
datasets["train"].select([0, 1])
# 过滤，筛选出标题中包含“中国”的样本。
filter_dataset = datasets["train"].filter(lambda example: "中国" in example["title"])
print(filter_dataset["title"][:5])

# 数据映射 - 转换 - 添加前缀
# 数据增强或统一数据格式（如添加任务标识）
def add_prefix(example):
    example["title"] = 'Prefix: ' + example["title"]
    return example

prefix_dataset = datasets.map(add_prefix)
prefix_dataset["train"][:10]["title"]

# --------------------------------------

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")

# 对特定部分数据处理，截断（content，title）
def preprocess_function(example, tokenizer=tokenizer):
    model_inputs = tokenizer(example["content"], max_length=512, truncation=True)
    labels = tokenizer(example["title"], max_length=32, truncation=True)
    # label 就是 title 编码的结果
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


processed_datasets = datasets.map(preprocess_function)
processed_datasets = datasets.map(preprocess_function, num_proc=4)
processed_datasets = datasets.map(preprocess_function, batched=True)
processed_datasets = datasets.map(preprocess_function, batched=True, remove_columns=datasets["train"].column_names)

# 保存与加载
processed_datasets.save_to_disk("./processed_data")
processed_datasets = load_from_disk("./processed_data")

# 加载本地数据集
# 直接加载文件作为数据集
dataset = load_dataset("csv", data_files="./files/chines_word.csv", split="train")
dataset = Dataset.from_csv("./files/chines_word.csv")

# 加载文件夹内全部文件作为数据集
dataset = load_dataset("csv", data_files=["./files/a.csv", "./files/b.csv"], split='train')

# --------------------------------

import pandas as pd

# 通过预先加载的其他格式数据，转换并加载数据集
data = pd.read_csv("./files/chines_word.csv")
data.head()

dataset = Dataset.from_pandas(data)

# List 格式的数据需要内嵌{}，明确数据字段
data = [{"text": "abc"}, {"text": "def"}]
# data = ["abc", "def"]
Dataset.from_list(data)


# 通过自定义加载脚本，去加载数据集
load_dataset("json", data_files="./cmrc2018_trial.json", field="data")

dataset = load_dataset("./load_script.py", split="train")
print(dataset)


# # Dataset with DataCollator
from transformers import  DataCollatorWithPadding

dataset = load_dataset("csv", data_files="./ChnSentiCorp_htl_all.csv", split='train')
dataset = dataset.filter(lambda x: x["review"] is not None)
print(dataset)


def process_function(examples):
    tokenized_examples = tokenizer(examples["review"], max_length=128, truncation=True)
    tokenized_examples["labels"] = examples["label"]
    return tokenized_examples


tokenized_dataset = dataset.map(process_function, batched=True, remove_columns=dataset.column_names)
print(tokenized_dataset[:3])

collator = DataCollatorWithPadding(tokenizer=tokenizer)


from torch.utils.data import DataLoader

dl = DataLoader(tokenized_dataset, batch_size=4, collate_fn=collator, shuffle=True)

num = 0
for batch in dl:
    print(batch["input_ids"].size())
    num += 1
    if num > 10:
        break
