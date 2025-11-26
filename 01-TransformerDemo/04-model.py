"""
Transformers 库中具体有哪些嵌入模型，可以查看 huggingface.co 官网（国内镜像站 hf-mirror.com），
在标题栏中有 models 一项。这里列出的模型都可以免费加载使用。

Transformers 库就是基于原始的 Transformer 架构的，它分为：
- 编码器（Encoder)、解码器（Decoder）模型
- Encoder 部分接收输入并构建其完整的特征表示
- Decoder 部分使用 Encoder 的编码结果，以及其他的输入，生成目标序列
- 无论是编码器还是解码器，均由多个 TransformerBlock 堆鲁而成。TransformerBlock 由注意力机制（Attention），多头注意力，和 FFN（feed forward 全连接层）组成。

模型类型
- 编码器模型：自编码模型，使用 Encoder，拥有双向的注意力机制，即计算每一个词的特征时都看到完整上下文
- 解码器模型：自回归模型，使用 Decoder，拥有单向的注意力机制，即计算每一个词的特征时都只能看到上文，无法看到下文
- 编码器解码器模型：序列化到序列模型，使用 Encoder+Decoder，Encoder 部分使用双向的注意力，Decoder 部分使用单向注意力

| 模型类型                           | 常用预训练模型                    | 适用任务                         |
| ---------------------------------- | --------------------------------- | -------------------------------- |
| 编码器模型，自编码模型             | ALBERT, BERT, DiStiIBERT, ROBERTa | 文本分类、命名实体识别、阅读理解 |
| 解码器模型，自回归模型             | GPT, GPT-2, Bloom, LLaMA          | 文本生成                         |
| 编码器解码器模型，序列化到序列模型 | BART, T5,Marian,mBART, GLM        | 文本摘要、机器翻译               |

Model Head
- Model Head 是连接在模型后的层，通常为1个或多个全连接层
- Model Head 将模型的编码的表示结果进行映射，以解决不同类型的任务
- 它就是表示一种任务头（因为不同任务会有不同的映射），所以使用时，可根据不同的任务，去选择对应的任务头
- hidden states：是输入的整个序列的每一个 token 的编码结果

使用方法
模型加载与保存：
- 在线加载
- 模型下载
- 离线加载
- 模型加载参数

模型调用：
- 不带 model head 的模型
- 调用带 model head 的模型调用
"""
from transformers import AutoConfig, AutoModel, AutoTokenizer

# 模型加载与保存
# 在线加载，force_download 如果下载过再重新下载
model = AutoModel.from_pretrained("hfl/rbt3", force_download=True)

# 模型下载，一是从 huggingface 官网下载（一个文件一个文件的下载）二是（需要科学）
# git clone "https://huggingface.co/hfl/rbt3"
# 只下载指定的模型（.bin 就是模型文件）
# git lfs clone "https://huggingface.co/hfl/rbt3" --include="*.bin"

# 离线加载
model = AutoModel.from_pretrained("./rbt3")

# 模型加载参数
print(model.config)
config = AutoConfig.from_pretrained("./rbt3/")
print(config)

# 完整的模型参数
print(config.output_attentions)

# ---------------------------------

from transformers import BertConfig

# 模型调用
sen = "弱小的我也有大梦想！"
tokenizer = AutoTokenizer.from_pretrained("rbt3")
inputs = tokenizer(sen, return_tensors="pt")
print(inputs)

# 不带Model Head的模型调用
model = AutoModel.from_pretrained("rbt3", output_attentions=True)
output = model(**inputs)
# 只会输出源 tensor 数据（未被封装的源数据）
print(output)
print(output.last_hidden_state.size())
len(inputs["input_ids"][0])


# 带Model Head的模型调用
from transformers import AutoModelForSequenceClassification, BertForSequenceClassification

# num_labels 指定文本可被分类的种类个数（就例如性别有两类，而身高可以自定义很多范围）
clz_model = AutoModelForSequenceClassification.from_pretrained("rbt3", num_labels=10)
# 输出经过封装后的结果（这个模型是文本分类模型，所以返回的是封装的分值）
print(clz_model(**inputs))
print(clz_model.config.num_labels)
