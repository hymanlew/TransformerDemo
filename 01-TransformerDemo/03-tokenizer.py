"""
Tokenizer 基本使用：
  - 加载保存(from_pretrained/save_pretrained)
  - 句子分词(tokenize)
  - 查看词典(vocab)
  - 索引转换(convert tokens to ids/convert ids to_tokens)
  - 填充截断(padding/truncation)
  - 其他输入(attention mask/token type ids)
"""
from transformers import AutoTokenizer

# 待处理的语句
sen = "弱小的我也有大梦想!"

# Step1 加载与保存
# 不同的模型对应的是不同的分词器，而 AutoTokenizer 类就可以根据模型名，自动匹配到对应的分词器中
# 从 HuggingFace 加载，输入模型名称，即可加载对应的分词器
# 默认是自动下载到（C:\Users\hyman\.cache\huggingface\hub）中
tokenizer = AutoTokenizer.from_pretrained("uer/roberta-base-finetuned-dianping-chinese")
print(tokenizer)

# tokenizer 保存到本地，再进行加载
tokenizer.save_pretrained("./roberta_tokenizer")

# 从本地加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained("./roberta_tokenizer/")

# Step2 句子分词，拆词的效果取决于使用的模型（模型中的词典）
tokens = tokenizer.tokenize(sen)
print(tokens)

# Step3 查看词典（字符集）
print(tokenizer.vocab)
print(tokenizer.vocab_size)

# Step4 索引转换
# 将词序列转换为 id 序列（向量化, 张量 tensor）
ids = tokenizer.convert_tokens_to_ids(tokens)
print(ids)

# 将id序列转换为token序列（分词后的结果）
tokens = tokenizer.convert_ids_to_tokens(ids)
print(tokens)

# 将token序列转换为string（原字符串）
str_sen = tokenizer.convert_tokens_to_string(tokens)
print(str_sen)

# 更便捷的实现方式
# 将字符串转换为id序列，又称之为编码。参数为不添加开始-结束的标识 id
ids = tokenizer.encode(sen, add_special_tokens=True)
print(ids)

# 将id序列转换为字符串，又称之为解码。参数为跳过开始-结束的标识 id。并且一定要与 encode 相对应
str_sen = tokenizer.decode(ids, skip_special_tokens=False)
print(str_sen)


# Step5 填充与截断，数据维度对齐
# 填充 padding
ids = tokenizer.encode(sen, padding="max_length", max_length=15)
print(ids)

# 截断 truncation
ids = tokenizer.encode(sen, max_length=5, truncation=True)
print(ids)


# Step6 其他输入部分
ids = tokenizer.encode(sen, padding="max_length", max_length=15)
print(ids)

# 并且在数据处理时，必须要告诉模型，哪些是填充的，哪些是真实的数据
attention_mask = [1 if idx != 0 else 0 for idx in ids]
token_type_ids = [0] * len(ids)
# 分别是原 id 序列，序列中真实数据与填充数据分布，掩码数字 0 用于跟序列数字组合，来筛选出真实数据
print(ids, attention_mask, token_type_ids)


# Step7 快速调用方式（对 step6 整个的封装）
inputs = tokenizer.encode_plus(sen, padding="max_length", max_length=15)
print(inputs)
# 简写方式
inputs = tokenizer(sen, padding="max_length", max_length=15)
print(inputs)


# Step8 处理batch数据
sens = ["弱小的我也有大梦想",
        "有梦想谁都了不起",
        "追逐梦想的心，比梦想本身，更可贵"]
res = tokenizer(sens)
print(res)

# 单条循环处理
for i in range(1000):
        tokenizer(sen)

# 处理batch数据
res = tokenizer([sen] * 1000)

# ----------------------------------------

# Fast / Slow Tokenizer
# 前者基于Rust实现，速度快（模型如果支持的话，默认就是使用这个）
# 后者基于Python实现，速度慢
sen = "弱小的我也有大Dreaming!"

fast_tokenizer = AutoTokenizer.from_pretrained("uer/roberta-base-finetuned-dianping-chinese")
print(fast_tokenizer)
slow_tokenizer = AutoTokenizer.from_pretrained("uer/roberta-base-finetuned-dianping-chinese", use_fast=False)
print(slow_tokenizer)

# 单条循环处理
for i in range(10000):
        fast_tokenizer(sen)

# 单条循环处理
for i in range(10000):
        slow_tokenizer(sen)

# 处理batch数据
res = fast_tokenizer([sen] * 10000)
res = slow_tokenizer([sen] * 10000)

# 是否返回词语中的，词与位置的映射关系，return_offsets_mapping
inputs = fast_tokenizer(sen, return_offsets_mapping=True)
print(inputs)

print(inputs.word_ids())
inputs = slow_tokenizer(sen, return_offsets_mapping=True)

# ----------------------------------
# 特殊Tokenizer的加载
from transformers import AutoTokenizer

# 新版本的transformers（>4.34），加载 THUDM/chatglm 会报错，因此这里替换为了天宫的模型
tokenizer = AutoTokenizer.from_pretrained("Skywork/Skywork-13B-base", trust_remote_code=True)
print(tokenizer)

tokenizer.save_pretrained("skywork_tokenizer")
tokenizer = AutoTokenizer.from_pretrained("skywork_tokenizer", trust_remote_code=True)
tokenizer.decode(tokenizer.encode(sen))
