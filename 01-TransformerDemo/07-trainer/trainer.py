"""
Trainer 是 transformers 库提供的训练函数，内部封装了完整的训练、评估逻辑，并集成了多种的后端，如 DeepSpeed、Pytorch FSDP 等，
搭配 TrainingArguments 对训练过程中的各项参数进行配置，可以非常方便快捷地启动，模型单机 / 分布式训练。

需要注意的是：使用 Trainer 进行模型训练，对模型的输入输出是有限制的，要求模型返回元组或者ModelOutput 的子类。如果输入中提供了 labels，
模型要能返回loss结果，如果是元组，要求loss为元组中第一个值。
即并不是所有的模型（或自定义的模型）都可以用 Trainer 进行训练了，要求模型的输入输出符合要求。但是 huggingface 自带的模型应该都符合要求，因为这个是它自己的训练函数。

文档地址：https://huggingface.co/docs/transformers/main_classes/trainer#trainer

模型微调代码优化：
- 任务类型：文本分类
- 使用模型：hfl/rbt3
- 优化内容：使用Trainer + TrainingArgument 优化 + 训练流程

```python
from transformers import Trainer, TrainingArguments
#创建TrainingArguments
training_args = TrainingArguments(...)
#创建Trainer
trainer =Trainer(args=training_args,..)
#模型训练
trainer.train()
#模型评估
trainer.evaluate()
#模型预测
trainer.predict()
```
"""
