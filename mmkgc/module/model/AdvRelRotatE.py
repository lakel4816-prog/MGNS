import torch
import torch.autograd as autograd
import torch.nn as nn
from .Model import Model
from args import get_args
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.autograd import Variable
import numpy as np
args = get_args()
import pickle
from torch_geometric.nn import GATConv
from torch_geometric.data import Batch

class ResidualGAT(nn.Module):
    def __init__(self, in_dim, out_dim=None, heads=1, alpha=0.5):
        super(ResidualGAT, self).__init__()
        out_dim = out_dim if out_dim else in_dim  # 保持输入输出维度一致
        self.gat = GATConv(in_dim, out_dim, heads=heads, concat=False)
        self.alpha = alpha  # 控制 GAT 影响

    def forward(self, x, edge_index):

        gat_out = self.gat(x, edge_index)

        # return (1 - self.alpha) * x + self.alpha * gat_out  # 保持维度一致，影响较小
        return x + self.alpha * gat_out  # 保持维度一致，影响较小

class AdvRelRotatE(Model):

    def __init__(
        self,
        ent_tot,
        rel_tot,
        dim=100,
        margin=6.0,
        epsilon=2.0,
        img_emb=None,
        text_emb=None,
        edge_index=None
    ):

        super(AdvRelRotatE, self).__init__(ent_tot, rel_tot)
        assert img_emb is not None
        assert text_emb is not None
        assert edge_index is not None  # 确保邻接矩阵已传入
        self.use_gpu=True
        self.variance=290
        self.p_norm = 1
        self.norm_flag=True
        self.margin = margin
        self.epsilon = epsilon
        self.dim_e = dim * 2
        #self.dim_e = dim
        self.dim_r = dim
        self.ent_embeddings = nn.Embedding(self.ent_tot, self.dim_e)
        self.rel_embeddings = nn.Embedding(self.rel_tot, self.dim_r)
        self.ent_embedding_range = nn.Parameter(
            torch.Tensor([(self.margin + self.epsilon) / self.dim_e]),
            requires_grad=False
        )
        self.img_dim = img_emb.shape[1]
        self.text_dim = text_emb.shape[1]
        self.img_embeddings = nn.Embedding.from_pretrained(img_emb).requires_grad_(False)#直接加载进来了
        self.text_embeddings = nn.Embedding.from_pretrained(text_emb).requires_grad_(False)
        self.device = torch.device("cuda" if self.use_gpu else "cpu")
        self.edge_index = edge_index  # 邻接矩阵
        self.edge_index = self.edge_index.to(self.device)
        self.gat = ResidualGAT(self.dim_e, heads=1, alpha=0.01)
        
        
        # img_pool = torch.nn.AvgPool2d(4, stride=4)
        # img_emb = img_pool(img_emb.view(-1, 64, 64))
        # img_emb = img_emb.view(img_emb.size(0), -1)

        # txt_pool = nn.AdaptiveAvgPool2d(output_size=(4, 64))
        # text_emb = txt_pool(text_emb.view(-1, 12, 64))
        # text_emb = text_emb.view(text_emb.size(0), -1)
        # self.img_embeddings = nn.Embedding.from_pretrained(img_emb).requires_grad_(False)
        # self.text_embeddings = nn.Embedding.from_pretrained(text_emb).requires_grad_(True)
        # self.img_proj = nn.Linear(self.img_dim, self.dim_e)
        # self.text_proj = nn.Linear(self.text_dim, self.dim_e)
        self.img_proj = nn.Sequential(
            nn.Linear(self.img_dim, self.dim_e),
            nn.ReLU(),
            nn.Linear(self.dim_e, self.dim_e)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, self.dim_e),
            nn.ReLU(),
            nn.Linear(self.dim_e, self.dim_e)
        )

        self.ent_attn = nn.Linear(self.dim_e, 1, bias=False)#实体注意，上下文权重
        self.ent_attn.requires_grad_(True)
        nn.init.uniform_(#初始化ent_embeddings层的权重
            tensor=self.ent_embeddings.weight.data,
            a=-self.ent_embedding_range.item(),
            b=self.ent_embedding_range.item()
        )
        self.rel_embedding_range = nn.Parameter(
            torch.Tensor([(self.margin + self.epsilon) / self.dim_r]),
            requires_grad=False
        )
        nn.init.uniform_(
            tensor=self.rel_embeddings.weight.data,
            a=-self.rel_embedding_range.item(),
            b=self.rel_embedding_range.item()
        )
        self.margin = nn.Parameter(torch.Tensor([margin]))
        self.margin.requires_grad = False

        self.rel_gate = nn.Embedding(self.rel_tot, 1)
        nn.init.uniform_(#初始化rel_gate层的权重
            tensor=self.rel_gate.weight.data,
            a=-self.ent_embedding_range.item(),
            b=self.ent_embedding_range.item()
        )

        self.adv_scores = nn.Sequential(
            nn.Linear(self.dim_e, self.dim_e),
            nn.ReLU(),
            nn.Linear(self.dim_e, 1)
        )
        self.rel_projection = nn.Linear(250, 500)  # 将关系的维度从 250 调整为 500

        
        # self.device = torch.device("cuda" if self.use_gpu else "cpu")
        # self.edge_index = self.edge_index.to(self.device)
        # self.ent_embeddings.weight.data = self.ent_embeddings.weight.data.to(self.device)
        # self.updated_ent_embeddings=None
        # self.updated_ent_embeddings = self.gat(self.ent_embeddings.weight, self.edge_index)




    def to_var(self, x, use_gpu):
        if use_gpu:
            return Variable(torch.from_numpy(x).cuda())
        else:
            return Variable(torch.from_numpy(x))
    def to_var1(self, x, use_gpu=False):
        if isinstance(x, torch.Tensor):
            # 如果已经是Tensor，直接使用 .cuda() 或 .to()
            return Variable(x.cuda() if use_gpu else x)
        else:
            # 如果是numpy数组，使用 from_numpy()
            return Variable(torch.from_numpy(x).cuda() if use_gpu else torch.from_numpy(x))

    
    def gated_fusion(self, emb, rel):
        # emb: batch_size x dim
        # rel: batch_size x dim
        w = torch.sigmoid(emb * rel)
        return w * emb + (1 - w) * rel
        

    def get_joint_embeddings(self, es, ev, et, rg):
        e = torch.stack((es, ev, et), dim=1)#e的形状是(batch_size, 3, embedding_dim)
        u = torch.tanh(e)
        scores = self.ent_attn(u).squeeze(-1)#scores的形状是(batch_size, 3)
        attention_weights = torch.softmax(scores / torch.sigmoid(rg), dim=-1) #attention_weights的形状是(batch_size, 3)
        context_vectors = torch.sum(attention_weights.unsqueeze(-1) * e, dim=1)
        return context_vectors

    
    def cal_score(self, embs):
        return self._calc(embs[0], embs[2], embs[1], "")
    

    def _calc(self, h, t, r, mode):#transE
        r = self.rel_projection(r)  # 调整关系的维度
        if self.norm_flag:
            h = F.normalize(h, 2, -1)# L2正则化
            r = F.normalize(r, 2, -1)
            t = F.normalize(t, 2, -1)
        if mode != 'normal':#没看懂
            h = h.view(-1, r.shape[0], h.shape[-1])
            t = t.view(-1, r.shape[0], t.shape[-1])
            r = r.view(-1, r.shape[0], r.shape[-1])
        if mode == 'head_batch':
            score = h + (r - t)
        else:
            score = (h + r) - t
        score = torch.norm(score, self.p_norm, dim=-1).flatten()
        return score
    def _calc1(self, h, t, r, mode):  # transE
        r = self.rel_projection(r)  # 调整关系的维度
        if self.norm_flag:
            h = F.normalize(h, 2, -1)  # L2 正则化
            r = F.normalize(r, 2, -1)
            t = F.normalize(t, 2, -1)

        if mode != 'normal':  # mode 不是 'normal' 时，调整维度
            h = h.unsqueeze(0)  # 将 h 变为二维 (1, 500)
            t = t.unsqueeze(0)  # 将 t 变为二维 (1, 500)
            r = r.unsqueeze(0)  # 将 r 变为二维 (1, 500) 或 (1, 500, relation_dim)
        
        if mode == 'head_batch':  # 头实体批量处理
            score = h + (r - t)
        else:
            score = (h + r) - t

        score = torch.norm(score, self.p_norm, dim=-1).flatten()
        return score

    def forward(self, data):
        # print("data:",data)
        batch_h = data['batch_h']
        batch_t = data['batch_t']
        batch_r = data['batch_r']
        mode = data['mode']
        #print("batch_h:",batch_h)
        # h = self.updated_ent_embeddings[batch_h]
        # t = self.updated_ent_embeddings[batch_t]
        # r = self.rel_embeddings(batch_r)
        full_h = self.ent_embeddings.weight  # 整个图的头实体特征 [num_nodes, embedding_dim]
        full_t = self.ent_embeddings.weight  # 整个图的尾实体特征 [num_nodes, embedding_dim]
        h_gat = self.gat(full_h, self.edge_index)  # 整个图的头实体增强特征
        t_gat = self.gat(full_t, self.edge_index)  # 整个图的尾实体增强特征
        h = h_gat[batch_h]  # 当前批次的头实体特征
        t = t_gat[batch_t]  # 当前批次的尾实体特征
        r = self.rel_embeddings(batch_r)
        # h = self.ent_embeddings(batch_h)
        # t = self.ent_embeddings(batch_t)
        # h = self.gat(h, self.edge_index)
        # t = self.gat(t, self.edge_index)
        

        h_img_emb = self.img_proj(self.img_embeddings(batch_h))
        t_img_emb = self.img_proj(self.img_embeddings(batch_t))
        h_text_emb = self.text_proj(self.text_embeddings(batch_h))
        t_text_emb = self.text_proj(self.text_embeddings(batch_t))
        rg = self.rel_gate(batch_r)
        h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
        score = self.margin - self._calc(h_joint, t_joint, r, mode)#包括正样本和负样本
        return score
            
         
    def calc_pscore_with_gaussian_sampling_visual(self, data):#计算正样本聚类评分

        batch_h = data['batch_h']
        batch_t = data['batch_t']
        batch_r = data['batch_r']
        mode = data['mode']

        p_h = batch_h[0:args.batch_size]
        p_t = batch_t[0:args.batch_size]
        p_r = batch_r[0:args.batch_size]

        full_h = self.ent_embeddings.weight  # 整个图的头实体特征 [num_nodes, embedding_dim]
        full_t = self.ent_embeddings.weight  # 整个图的尾实体特征 [num_nodes, embedding_dim]
        h_gat = self.gat(full_h, self.edge_index)  # 整个图的头实体增强特征
        t_gat = self.gat(full_t, self.edge_index)  # 整个图的尾实体增强特征
        h = h_gat[p_h]  # 当前批次的头实体特征
        t = t_gat[p_t]  # 当前批次的尾实体特征
        r = self.rel_embeddings(p_r)
        h_img_emb = self.img_proj(self.img_embeddings(p_h))
        t_img_emb = self.img_proj(self.img_embeddings(p_t))

        score = (self.margin - self._calc(h, t_img_emb, r, "tail_batch")+self.margin - self._calc(h_img_emb, t, r, "head_batch"))/2
            
        
        return score
    def calc_pscore_with_gaussian_sampling_text(self, data):#计算正样本聚类评分

        batch_h = data['batch_h']
        batch_t = data['batch_t']
        batch_r = data['batch_r']
        mode = data['mode']
        # batch_h=self.to_var(data['batch_h'], True)
        # batch_t=self.to_var(data['batch_t'], True)
        # batch_r=self.to_var(data['batch_r'], True)
        p_h = batch_h[0:args.batch_size]
        p_t = batch_t[0:args.batch_size]
        p_r = batch_r[0:args.batch_size]
        # print("p_h:",p_h)
        # h = self.updated_ent_embeddings[p_h]
        # t = self.updated_ent_embeddings[p_t]
        # r = self.rel_embeddings(p_r)
        full_h = self.ent_embeddings.weight  # 整个图的头实体特征 [num_nodes, embedding_dim]
        full_t = self.ent_embeddings.weight  # 整个图的尾实体特征 [num_nodes, embedding_dim]
        h_gat = self.gat(full_h, self.edge_index)  # 整个图的头实体增强特征
        t_gat = self.gat(full_t, self.edge_index)  # 整个图的尾实体增强特征
        h = h_gat[p_h]  # 当前批次的头实体特征
        t = t_gat[p_t]  # 当前批次的尾实体特征
        r = self.rel_embeddings(p_r)

        # r = self.rel_embeddings(p_r)
        # h = self.ent_embeddings(p_h)
        # t = self.ent_embeddings(p_t)
        # r = self.rel_embeddings(p_r)
        # h = self.gat(h, self.edge_index)
        # t = self.gat(t, self.edge_index)
        # h = self.ent_embeddings(p_h)
        # t = self.ent_embeddings(p_t)
        # r = self.rel_embeddings(p_r)
        # h_img _emb= self.img_proj(self.img_embeddings(p_h))
        # t_img_emb = self.img_proj(self.img_embeddings(p_t))
        h_text_emb = self.text_proj(self.text_embeddings(p_h))
        t_text_emb = self.text_proj(self.text_embeddings(p_t))
        # rg = self.rel_gate(batch_r)
        # h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        # t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
        score = (self.margin - self._calc(h, t_text_emb, r, "tail_batch")+self.margin - self._calc(h_text_emb, t, r, "head_batch"))/2
            
        
        return score
    
    def forward_and_return_embs(self, data):#一批三元组的得分
        #print(data)

        batch_h = data['batch_h']
        batch_t = data['batch_t']
        batch_r = data['batch_r']
        mode = data['mode']
        # print("batch_h:",batch_h)
        # print("self.updated_ent_embeddings:", self.updated_ent_embeddings.device)
        # print("batch_h:", batch_h.device)
        # h = self.updated_ent_embeddings[batch_h]
        # t = self.updated_ent_embeddings[batch_t]
        # r = self.rel_embeddings(batch_r)

        full_h = self.ent_embeddings.weight  # 整个图的头实体特征 [num_nodes, embedding_dim]
        full_t = self.ent_embeddings.weight  # 整个图的尾实体特征 [num_nodes, embedding_dim]
        h_gat = self.gat(full_h, self.edge_index)  # 整个图的头实体增强特征
        t_gat = self.gat(full_t, self.edge_index)  # 整个图的尾实体增强特征
        h = h_gat[batch_h]  # 当前批次的头实体特征
        t = t_gat[batch_t]  # 当前批次的尾实体特征
        r = self.rel_embeddings(batch_r)

        # h = self.ent_embeddings(batch_h)
        # t = self.ent_embeddings(batch_t)
        # r = self.rel_embeddings(batch_r)
        # h = self.gat(h, self.edge_index)
        # t = self.gat(t, self.edge_index)

        # r = self.rel_embeddings(batch_r)
        h_img_emb = self.img_proj(self.img_embeddings(batch_h))
        t_img_emb = self.img_proj(self.img_embeddings(batch_t))
        h_text_emb = self.text_proj(self.text_embeddings(batch_h))
        t_text_emb = self.text_proj(self.text_embeddings(batch_t))
        rg = self.rel_gate(batch_r)
        h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
        score = self.margin - self._calc(h_joint, t_joint, r, mode)
        return score, [h_joint, r, t_joint]
    
    def get_batch_ent_embs(self, data):
        return self.ent_embeddings(data)
    
    def get_batch_vis_embs(self, data):
        return self.img_proj(self.img_embeddings(data))

    def get_batch_text_embs(self, data):
        return self.text_proj(self.text_embeddings(data))

    def get_batch_ent_multimodal_embs(self, data):
        return self.ent_embeddings(data), self.img_proj(self.img_embeddings(data)), self.text_proj(self.text_embeddings(data))
    
    def get_fake_score(
        self,
        batch_h,
        batch_r, 
        batch_t,
        mode,
        fake_hv=None, 
        fake_tv=None,
        fake_ht=None,
        fake_tt=None
    ):
        if fake_hv is None or fake_tv is None or fake_ht is None or fake_tt is None:
            raise NotImplementedError
        h = self.ent_embeddings(batch_h)
        t = self.ent_embeddings(batch_t)
        r = self.rel_embeddings(batch_r)
        h_img_emb = self.img_proj(self.img_embeddings(batch_h))
        t_img_emb = self.img_proj(self.img_embeddings(batch_t))
        h_text_emb = self.text_proj(self.text_embeddings(batch_h))
        t_text_emb = self.text_proj(self.text_embeddings(batch_t))
        # the fake joint embedding
        rg = self.rel_gate(batch_r)
        h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
        h_fake = self.get_joint_embeddings(h, fake_hv, fake_ht, rg)
        t_fake = self.get_joint_embeddings(t, fake_tv, fake_tt, rg)
        score_h = self.margin - self._calc(h_fake, t_joint, r, mode)
        score_t = self.margin - self._calc(h_joint, t_fake, r, mode)
        score_all = self.margin - self._calc(h_fake, t_fake, r, mode)
        return [score_h, score_t, score_all], [h_fake, r, t_fake]
    
    def sample_similar_entity_mapping(self):
        """
        基于聚类中心顺序和正态分布生成负样本，并返回映射后的实体 ID 字典。

        :param epoch: 当前训练的 epoch 数
        :param sigma: 高斯噪声的标准差
        :return: 两个字典 {entity_id: mapped_visual_id} 和 {entity_id: mapped_text_id}
        """
        # 初始化虚拟映射表（仅第一次运行时初始化）
        if not hasattr(self, "visual_old2new"):
            self.visual_old2new = {i: i for i in range(15000)}
            self.text_old2new = {i: i for i in range(15000)}
            self.visual_cluster_order_map = {}  # {标签: 顺序}
            self.text_cluster_order_map = {}  # {标签: 顺序}

        # 每 3 个 epoch 更新聚类和虚拟映射
        # 对视觉特征进行聚类
        entity_visual = self.img_proj(self.img_embeddings(self.to_var1(torch.arange(0, 15000), use_gpu=True)))
        kmeans_visual = KMeans(n_clusters=100, random_state=42)
        entity_visual_np = entity_visual.detach().cpu().numpy()
        visual_labels = kmeans_visual.fit_predict(entity_visual_np)

        # 对文本特征进行聚类
        entity_text = self.text_proj(self.text_embeddings(self.to_var1(torch.arange(0, 15000), use_gpu=True)))
        kmeans_text = KMeans(n_clusters=100, random_state=42)
        entity_text_np = entity_text.detach().cpu().numpy()
        text_labels = kmeans_text.fit_predict(entity_text_np)

        # 计算视觉特征的聚类中心顺序
        visual_centers = torch.tensor(kmeans_visual.cluster_centers_, device=entity_visual.device)
        visual_cluster_order_map = self.calculate_cluster_order(visual_centers)
        print("visual_centers.shape:",visual_centers.shape)
        print("visual_centers:",visual_centers)

        # 计算文本特征的聚类中心顺序
        text_centers = torch.tensor(kmeans_text.cluster_centers_, device=entity_text.device)
        text_cluster_order_map = self.calculate_cluster_order(text_centers)

        # 更新类属性
        self.visual_cluster_order_map = visual_cluster_order_map
        self.text_cluster_order_map = text_cluster_order_map

        new_visual_labels = [visual_cluster_order_map[l] for l in visual_labels]
        new_text_labels = [text_cluster_order_map[l] for l in text_labels]

        # 更新虚拟映射表
        self.visual_old2new = {old_idx: new_idx for new_idx, old_idx in enumerate(np.argsort(new_visual_labels))}
        self.text_old2new = {old_idx: new_idx for new_idx, old_idx in enumerate(np.argsort(new_text_labels))}

            

        # 初始化结果字典
        visual_mapping_dict = {}
        text_mapping_dict = {}
        visual_new2old = {v: k for k, v in self.visual_old2new.items()}
        text_new2old = {v: k for k, v in self.text_old2new.items()}

        # 遍历所有实体
        for entity_id in range(15000):
            v_visual_id = self.visual_old2new[entity_id]  # 假设这里映射为虚拟 ID
            v_text_id = self.text_old2new[entity_id]  # 假设这里映射为虚拟 ID
            # 使用正态分布生成负样本索引（视觉特征）
            visual_negative_sample = np.random.normal(0.0, 1.0, 1) * self.variance + v_visual_id
            visual_negative_sample = (visual_negative_sample.astype(np.int64) + 15000) % 15000  # 确保索引在范围内
            # 映射到虚拟 ID
            visual_mapped_ids = [visual_new2old[visual_negative_sample[0]]]#不是很懂
            visual_mapping_dict[entity_id] = visual_mapped_ids

            # 使用正态分布生成负样本索引（文本特征）
            text_negative_sample = np.random.normal(0.0, 1.0, 1) * self.variance + v_text_id
            text_negative_sample = (text_negative_sample.astype(np.int64) + 15000) % 15000  # 确保索引在范围内
            # 映射到虚拟 ID
            text_mapped_ids = [text_new2old[text_negative_sample[0]]]
            text_mapping_dict[entity_id] = text_mapped_ids

        return visual_mapping_dict, text_mapping_dict

    def calculate_cluster_order(self, centers):
        """
        计算聚类中心的顺序。

        :param centers: 聚类中心的张量 [n_clusters, embedding_dim]
        :return: 聚类中心顺序字典 {cluster_label: order}
        """
        center_labels = list(range(len(centers)))
        cluster_order_map = {}
        order = 0

        # 初始化当前聚类中心
        current_center = centers[0]
        centers = centers[1:]
        center_labels = center_labels[1:]
        cluster_order_map[0] = order
        order += 1

        while len(centers) > 0:
            # 计算当前中心与其他中心的距离
            dists = torch.nn.functional.pairwise_distance(current_center.unsqueeze(0), centers)
            _, top_i = dists.topk(1, largest=False)
            top_i = top_i.item()

            # 获取下一个最近中心的标签和特征
            current_label = center_labels[top_i]
            current_center = centers[top_i]

            # 更新顺序映射
            cluster_order_map[current_label] = order
            center_labels = center_labels[:top_i] + center_labels[top_i + 1:]
            centers = torch.cat([centers[:top_i], centers[top_i + 1:]], dim=0)
            order += 1

        return cluster_order_map

 
    
    def get_fake_embs(
        self,
        batch_h,
        batch_r, 
        batch_t,
        visual_mapping_dict, 
        text_mapping_dict
    ):
        new_batch_visual_t = np.array([visual_mapping_dict.get(id.item(), id.item()) for id in batch_t])
        new_batch_visual_t= self.to_var1(new_batch_visual_t, use_gpu=True)
        new_batch_text_t = np.array([text_mapping_dict.get(id.item(), id.item()) for id in batch_t])
        new_batch_text_t= self.to_var1(new_batch_text_t, use_gpu=True)

        new_batch_visual_h = np.array([visual_mapping_dict.get(id.item(), id.item()) for id in batch_h])
        new_batch_visual_h= self.to_var1(new_batch_visual_h, use_gpu=True)
        new_batch_text_h = np.array([text_mapping_dict.get(id.item(), id.item()) for id in batch_h])
        new_batch_text_h= self.to_var1(new_batch_text_h, use_gpu=True)
        
        
        # print("batch_h:",batch_h)
        

        h = self.ent_embeddings(batch_h)

        t = self.ent_embeddings(batch_t)
        r = self.rel_embeddings(batch_r)
        h_img_emb = self.img_proj(self.img_embeddings(new_batch_visual_h))
        t_img_emb = self.img_proj(self.img_embeddings(new_batch_visual_t))
        h_text_emb = self.text_proj(self.text_embeddings( new_batch_text_h))
        t_text_emb = self.text_proj(self.text_embeddings(new_batch_text_t))
        t_text_emb = t_text_emb.squeeze(1)
        h_text_emb = h_text_emb.squeeze(1)
        h_img_emb = h_img_emb.squeeze(1)
        t_img_emb = t_img_emb.squeeze(1)
        rg = self.rel_gate(batch_r)
        h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)


        
        # with open("text_sampled_embeddings.pkl", "rb") as f:
        #     text_embeddings_dict = pickle.load(f)
        # with open("visual_sampled_embeddings.pkl", "rb") as f:
        #     visual_embeddings_dict = pickle.load(f)

        # for i in range(h_img_emb.size(0)):  # 遍历每个实体索引
        #     h_img_emb[i] = visual_embeddings_dict[batch_h[i].item()]
        #     t_img_emb[i] = visual_embeddings_dict[batch_t[i].item()]
        #     h_text_emb[i] = text_embeddings_dict[batch_h[i].item()]
        #     t_text_emb[i] = text_embeddings_dict[batch_t[i].item()]
        # tail_neg_text=self.sample_similar_entity_text_embedding(batch_t, text_labels, entity_text)
        # tail_neg_visual=self.sample_similar_entity_visual_embedding(batch_t, visual_labels, entity_visual)
        # head_neg_text=self.sample_similar_entity_text_embedding(batch_h, text_labels, entity_text)
        # head_neg_visual=self.sample_similar_entity_visual_embedding(batch_h, visual_labels, entity_visual)
        return [h_joint, r,  t_joint]

    def get_negative_score_visual(
        self,
        batch_h,
        batch_r, 
        batch_t,
        visual_mapping_dict, 
        text_mapping_dict
    ):
        new_batch_visual_t = np.array([visual_mapping_dict.get(id.item(), id.item()) for id in batch_t])
        new_batch_visual_t= self.to_var1(new_batch_visual_t, use_gpu=True)
        new_batch_text_t = np.array([text_mapping_dict.get(id.item(), id.item()) for id in batch_t])
        new_batch_text_t= self.to_var1(new_batch_text_t, use_gpu=True)

        new_batch_visual_h = np.array([visual_mapping_dict.get(id.item(), id.item()) for id in batch_h])
        new_batch_visual_h= self.to_var1(new_batch_visual_h, use_gpu=True)
        new_batch_text_h = np.array([text_mapping_dict.get(id.item(), id.item()) for id in batch_h])
        new_batch_text_h= self.to_var1(new_batch_text_h, use_gpu=True)

        full_h = self.ent_embeddings.weight  # 整个图的头实体特征 [num_nodes, embedding_dim]
        full_t = self.ent_embeddings.weight  # 整个图的尾实体特征 [num_nodes, embedding_dim]
        h_gat = self.gat(full_h, self.edge_index)  # 整个图的头实体增强特征
        t_gat = self.gat(full_t, self.edge_index)  # 整个图的尾实体增强特征
        h = h_gat[batch_h]  # 当前批次的头实体特征
        t = t_gat[batch_t]  # 当前批次的尾实体特征
        r = self.rel_embeddings(batch_r)

        h_img_emb = self.img_proj(self.img_embeddings(new_batch_visual_h))
        t_img_emb = self.img_proj(self.img_embeddings(new_batch_visual_t))
        h_text_emb = self.text_proj(self.text_embeddings( new_batch_text_h))
        t_text_emb = self.text_proj(self.text_embeddings(new_batch_text_t))
        t_text_emb = t_text_emb.squeeze(1)
        h_text_emb = h_text_emb.squeeze(1)
        h_img_emb = h_img_emb.squeeze(1)
        t_img_emb = t_img_emb.squeeze(1)


        score = (self.margin - self._calc(h, t_img_emb, r, "tail_batch")+self.margin - self._calc(h_img_emb, t, r, "head_batch"))/2
        return score
    def get_negative_score_text(
        self,
        batch_h,
        batch_r, 
        batch_t,
        visual_mapping_dict, 
        text_mapping_dict
    ):
        new_batch_visual_t = np.array([visual_mapping_dict.get(id.item(), id.item()) for id in batch_t])
        new_batch_visual_t= self.to_var1(new_batch_visual_t, use_gpu=True)
        new_batch_text_t = np.array([text_mapping_dict.get(id.item(), id.item()) for id in batch_t])
        new_batch_text_t= self.to_var1(new_batch_text_t, use_gpu=True)

        new_batch_visual_h = np.array([visual_mapping_dict.get(id.item(), id.item()) for id in batch_h])
        new_batch_visual_h= self.to_var1(new_batch_visual_h, use_gpu=True)
        new_batch_text_h = np.array([text_mapping_dict.get(id.item(), id.item()) for id in batch_h])
        new_batch_text_h= self.to_var1(new_batch_text_h, use_gpu=True)
        
        
        # print("batch_h:",batch_h)
                
        # h = self.updated_ent_embeddings[batch_h]
        # t = self.updated_ent_embeddings[batch_t]
        # r = self.rel_embeddings(batch_r)
        full_h = self.ent_embeddings.weight  # 整个图的头实体特征 [num_nodes, embedding_dim]
        full_t = self.ent_embeddings.weight  # 整个图的尾实体特征 [num_nodes, embedding_dim]
        h_gat = self.gat(full_h, self.edge_index)  # 整个图的头实体增强特征
        t_gat = self.gat(full_t, self.edge_index)  # 整个图的尾实体增强特征
        h = h_gat[batch_h]  # 当前批次的头实体特征
        t = t_gat[batch_t]  # 当前批次的尾实体特征
        r = self.rel_embeddings(batch_r)
        

        # h = self.ent_embeddings(batch_h)
        # t = self.ent_embeddings(batch_t)
        # r = self.rel_embeddings(batch_r)
        # h = self.gat(h, self.edge_index)
        # t = self.gat(t, self.edge_index)
        h_img_emb = self.img_proj(self.img_embeddings(new_batch_visual_h))
        t_img_emb = self.img_proj(self.img_embeddings(new_batch_visual_t))
        h_text_emb = self.text_proj(self.text_embeddings( new_batch_text_h))
        t_text_emb = self.text_proj(self.text_embeddings(new_batch_text_t))
        t_text_emb = t_text_emb.squeeze(1)
        h_text_emb = h_text_emb.squeeze(1)
        h_img_emb = h_img_emb.squeeze(1)
        t_img_emb = t_img_emb.squeeze(1)

        
        # with open("text_sampled_embeddings.pkl", "rb") as f:
        #     text_embeddings_dict = pickle.load(f)
        # with open("visual_sampled_embeddings.pkl", "rb") as f:
        #     visual_embeddings_dict = pickle.load(f)

        # for i in range(h_img_emb.size(0)):  # 遍历每个实体索引
        #     h_img_emb[i] = visual_embeddings_dict[batch_h[i].item()]
        #     t_img_emb[i] = visual_embeddings_dict[batch_t[i].item()]
        #     h_text_emb[i] = text_embeddings_dict[batch_h[i].item()]
        #     t_text_emb[i] = text_embeddings_dict[batch_t[i].item()]
        # tail_neg_text=self.sample_similar_entity_text_embedding(batch_t, text_labels, entity_text)
        # tail_neg_visual=self.sample_similar_entity_visual_embedding(batch_t, visual_labels, entity_visual)
        # head_neg_text=self.sample_similar_entity_text_embedding(batch_h, text_labels, entity_text)
        # head_neg_visual=self.sample_similar_entity_visual_embedding(batch_h, visual_labels, entity_visual)

        score = (self.margin - self._calc(h, t_text_emb, r, "tail_batch")+self.margin - self._calc(h_text_emb, t, r, "head_batch"))/2



        return score

        
        # # the fake joint embedding
        # rg = self.rel_gate(batch_r)
        # h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        # t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
        # h_fake = self.get_joint_embeddings(h, fake_hv, fake_ht, rg)
        # t_fake = self.get_joint_embeddings(t, fake_tv, fake_tt, rg)
        # score_h = self.margin - self._calc(h_fake, t_joint, r, mode)
        # score_t = self.margin - self._calc(h_joint, t_fake, r, mode)
        # score_all = self.margin - self._calc(h_fake, t_fake, r, mode)
        # return [score_h, score_t, score_all], [h_fake, r, t_fake]

    def predict(self, data):
        score = -self.forward(data)
        return score.cpu().data.numpy()

    def regularization(self, data):
        batch_h = data['batch_h']
        batch_t = data['batch_t']
        batch_r = data['batch_r']
        h = self.ent_embeddings(batch_h)
        t = self.ent_embeddings(batch_t)
        r = self.rel_embeddings(batch_r)
        regul = (torch.mean(h ** 2) +
                 torch.mean(t ** 2) +
                 torch.mean(r ** 2)) / 3
        return regul
    
    def get_attention(self, es, ev, et):
        # es, ev, et: [num_ent, emb_dim]
        e = torch.stack((es, ev, et), dim=1)
        u = torch.tanh(e)
        scores = self.ent_attn(u).squeeze(-1)
        attention_weights = torch.softmax(scores, dim=-1)
        return attention_weights

    def get_attention_weight(self, h, t):
        h = torch.LongTensor([h])
        t = torch.LongTensor([t])
        h_s = self.ent_embeddings(h)
        t_s = self.ent_embeddings(t)
        h_img_emb = self.img_proj(self.img_embeddings(h))
        t_img_emb = self.img_proj(self.img_embeddings(t))
        h_text_emb = self.text_proj(self.text_embeddings(h))
        t_text_emb = self.text_proj(self.text_embeddings(t))
        # the fake joint embedding
        h_attn = self.get_attention(h_s, h_img_emb, h_text_emb)
        t_attn = self.get_attention(t_s, t_img_emb, t_text_emb)
        return h_attn, t_attn
