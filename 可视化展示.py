import numpy as np
import matplotlib.pyplot as plt

# 假设数据：绿色是正样本，红色是通过正态分布采样得到的负样本，黄色是随机采样得到的负样本
# 我们先生成一些示例数据

# 设定样本数量
n_positive = 1  # 1个正样本
n_cluster1 = 18  # 属于与正样本同一个聚类的其他样本
n_cluster2 = 18  # 属于另一个聚类的负样本

# 生成正样本（绿色）
positive_sample = np.array([[0, 0]])

# 生成同一聚类的其他样本（灰色）
cluster1_samples = np.random.normal(loc=0, scale=0.9, size=(n_cluster1, 2))

# 生成不同聚类的负样本（蓝色）
cluster2_samples = np.random.normal(loc=1.7, scale=0.9, size=(n_cluster2, 2))

# 红色负样本（通过正态分布采样，围绕正样本）
normal_negative_samples = np.random.multivariate_normal(mean=positive_sample[0], cov=np.identity(2) * 0.1, size=1)

# 黄色负样本（随机采样）
random_negative_samples = np.random.choice(range(n_cluster2), size=1, replace=False)
random_sample = cluster2_samples[random_negative_samples]

# 可视化
plt.figure(figsize=(8, 6))

# 绘制正样本
plt.scatter(positive_sample[:, 0], positive_sample[:, 1], color='green', s=100, marker='x', label='Positive Sample')

# 绘制同聚类样本（灰色）
plt.scatter(cluster1_samples[:, 0], cluster1_samples[:, 1], color='gray', marker='x', label='Same-label samples as the positive')

# 绘制不同聚类的负样本（蓝色）
plt.scatter(cluster2_samples[:, 0], cluster2_samples[:, 1], color='blue', marker='x', label='Other Cluster Samples')

# 绘制基于正态分布采样的负样本（红色）
plt.scatter(normal_negative_samples[:, 0], normal_negative_samples[:, 1], color='red', s=100, marker='x', label='Normal Distribution Negative Sample')

# 绘制随机负样本（黄色）
plt.scatter(random_sample[:, 0], random_sample[:, 1], color='orange', s=100, marker='x', label='Random Negative Sample')

# 设置图形标签和标题
plt.xlabel('')
plt.ylabel('')
plt.title('Visualization of Positive and Negative Samples')
plt.legend()

# 显示图形
plt.show()
