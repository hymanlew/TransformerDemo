"""
- evaluate 库是一个非常简单易用的机器学习模型评估函数库，只需要一行代码便可以加载各种任务的评估函数
- 函数库地址：https://huggingface.co/evaluate-metric
- 文档地址：https://huggingface.co/docs/evaluate/index

Evaluate 基本使用
- 查看支持的评估函数(list_evaluation_modules)
- 加载评估函数(load)
- 查看评估函数说明(inputs_description)
- 评估指标计算(compute)
  - 全局计算(compute)
  - 迭代计算(add/add batch)
- 计算多个评估指标(combine)
- 评估结果对比可视化(radar_plot)
"""
import evaluate

# 查看支持的评估函数
# 在2024-01-11的测试中，list_evaluation_modules无法完全显示支持的评估函数，但不影响使用
# 完成的评估函数可以在 https://huggingface.co/evaluate-metric 中查看
print(evaluate.list_evaluation_modules())

evaluate.list_evaluation_modules(
  module_type="comparison",
  include_community=False,
  with_details=True)


# ## 加载评估函数

# In[3]:


accuracy = evaluate.load("accuracy")


# In[4]:


accuracy


# ## 查看函数说明

# In[8]:


print(accuracy.description)


# In[9]:


print(accuracy.inputs_description)


# In[10]:


accuracy


# ## 评估指标计算——全局计算

# In[11]:


accuracy = evaluate.load("accuracy")
results = accuracy.compute(references=[0, 1, 2, 0, 1, 2], predictions=[0, 1, 1, 2, 1, 0])
results


# ## 评估指标计算——迭代计算

# In[4]:


accuracy = evaluate.load("accuracy")
for ref, pred in zip([0,1,0,1], [1,0,0,1]):
    accuracy.add(references=ref, predictions=pred)
accuracy.compute()


# In[5]:


accuracy = evaluate.load("accuracy")
for refs, preds in zip([[0,1],[0,1]], [[1,0],[0,1]]):
    accuracy.add_batch(references=refs, predictions=preds)
accuracy.compute()


# ## 多个评估指标计算

# In[10]:


clf_metrics = evaluate.combine(["accuracy", "f1", "recall", "precision"])
clf_metrics


# In[11]:


clf_metrics


# In[12]:


clf_metrics.compute(predictions=[0, 1, 0], references=[0, 1, 1])


# ## 评估结果对比可视化

# In[7]:


from evaluate.visualization import radar_plot   # 目前只支持雷达图


# In[8]:


data = [
   {"accuracy": 0.99, "precision": 0.8, "f1": 0.95, "latency_in_seconds": 33.6},
   {"accuracy": 0.98, "precision": 0.87, "f1": 0.91, "latency_in_seconds": 11.2},
   {"accuracy": 0.98, "precision": 0.78, "f1": 0.88, "latency_in_seconds": 87.6}, 
   {"accuracy": 0.88, "precision": 0.78, "f1": 0.81, "latency_in_seconds": 101.6}
   ]
model_names = ["Model 1", "Model 2", "Model 3", "Model 4"]


# In[9]:


plot = radar_plot(data=data, model_names=model_names)


# In[ ]:




