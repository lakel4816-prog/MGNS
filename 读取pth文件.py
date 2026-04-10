from sklearn.manifold import TSNE


def plot_tsne_visual_embeddings_with_negative_samples(entity_visual_np, visual_mapping_dict, entity_id_to_show,
                                                      n_neighbors=5):
    """
    使用 t-SNE 降维并可视化实体的视觉特征及其负样本
    """
    # 降维：t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(entity_visual_np)

    # 获取目标实体的特征和位置
    target_entity_position = reduced_features[entity_id_to_show]

    # 获取负样本的特征
    negative_sample_positions = []
    for neighbor_id in visual_mapping_dict[entity_id_to_show][:n_neighbors]:
        negative_sample_positions.append(reduced_features[neighbor_id])

    # 绘图
    plt.figure(figsize=(10, 8))

    # 绘制目标实体
    plt.scatter(target_entity_position[0], target_entity_position[1], c='blue', marker='o', label="Target Entity")

    # 绘制负样本
    negative_sample_positions = np.array(negative_sample_positions)
    plt.scatter(negative_sample_positions[:, 0], negative_sample_positions[:, 1], c='red', marker='x',
                label="Negative Samples")

    # 为图像添加标签和标题
    plt.title(f"Entity {entity_id_to_show} and its {n_neighbors} nearest negative samples (t-SNE)")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend()
    plt.show()


# 示例：使用t-SNE可视化
plot_tsne_visual_embeddings_with_negative_samples(entity_visual_np, visual_mapping_dict, entity_id_to_show)
