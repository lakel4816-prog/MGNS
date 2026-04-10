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
import torch
import torch.autograd as autograd
import torch.nn as nn
from .Model import Model
import pickle
class AdvRelRotatEDB15K1(Model):

    def __init__(
        self,
        ent_tot,
        rel_tot,
        dim=100,
        margin=6.0,
        epsilon=2.0,
        img_emb=None,
        text_emb=None
    ):

        super(AdvRelRotatEDB15K1, self).__init__(ent_tot, rel_tot)
        assert img_emb is not None
        assert text_emb is not None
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

        self.ent_attn = nn.Linear(self.dim_e, 1, bias=False)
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
    

    # def _calc(self, h, t, r, mode):
    #     pi = self.pi_const

    #     re_head, im_head = torch.chunk(h, 2, dim=-1)
    #     re_tail, im_tail = torch.chunk(t, 2, dim=-1)

    #     phase_relation = r / (self.rel_embedding_range.item() / pi)

    #     re_relation = torch.cos(phase_relation)
    #     im_relation = torch.sin(phase_relation)

    #     re_head = re_head.view(-1,
    #                            re_relation.shape[0], re_head.shape[-1]).permute(1, 0, 2)
    #     re_tail = re_tail.view(-1,
    #                            re_relation.shape[0], re_tail.shape[-1]).permute(1, 0, 2)
    #     im_head = im_head.view(-1,
    #                            re_relation.shape[0], im_head.shape[-1]).permute(1, 0, 2)
    #     im_tail = im_tail.view(-1,
    #                            re_relation.shape[0], im_tail.shape[-1]).permute(1, 0, 2)
    #     im_relation = im_relation.view(
    #         -1, re_relation.shape[0], im_relation.shape[-1]).permute(1, 0, 2)
    #     re_relation = re_relation.view(
    #         -1, re_relation.shape[0], re_relation.shape[-1]).permute(1, 0, 2)

    #     if mode == "head_batch":
    #         re_score = re_relation * re_tail + im_relation * im_tail
    #         im_score = re_relation * im_tail - im_relation * re_tail
    #         re_score = re_score - re_head
    #         im_score = im_score - im_head
    #     else:
    #         re_score = re_head * re_relation - im_head * im_relation
    #         im_score = re_head * im_relation + im_head * re_relation
    #         re_score = re_score - re_tail
    #         im_score = im_score - im_tail

    #     score = torch.stack([re_score, im_score], dim=0)
    #     score = score.norm(dim=0).sum(dim=-1)
    #     print("scoreshape:",score.shape)
    #     print("score:",score.permute(1, 0).flatten())
    #     return score.permute(1, 0).flatten()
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

        h = self.ent_embeddings(batch_h)
        t = self.ent_embeddings(batch_t)
        r = self.rel_embeddings(batch_r)
        h_img_emb = self.img_proj(self.img_embeddings(batch_h))
        t_img_emb = self.img_proj(self.img_embeddings(batch_t))
        h_text_emb = self.text_proj(self.text_embeddings(batch_h))
        t_text_emb = self.text_proj(self.text_embeddings(batch_t))
        rg = self.rel_gate(batch_r)
        h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
        score = self.margin - self._calc(h_joint, t_joint, r, mode)
        return score
            
         
    def calc_pscore_with_gaussian_sampling_visual(self, data):#计算正样本聚类评分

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

        h = self.ent_embeddings(p_h)
        t = self.ent_embeddings(p_t)
        r = self.rel_embeddings(p_r)
        h_img_emb = self.img_proj(self.img_embeddings(p_h))
        t_img_emb = self.img_proj(self.img_embeddings(p_t))
        # h_text_emb = self.text_proj(self.text_embeddings(p_h))
        # t_text_emb = self.text_proj(self.text_embeddings(p_t))
        # rg = self.rel_gate(batch_r)
        # h_joint = self.get_joint_embeddings(h, h_img_emb, h_text_emb, rg)
        # t_joint = self.get_joint_embeddings(t, t_img_emb, t_text_emb, rg)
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

        h = self.ent_embeddings(p_h)
        t = self.ent_embeddings(p_t)
        r = self.rel_embeddings(p_r)
        # h_img_emb = self.img_proj(self.img_embeddings(p_h))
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
        h = self.ent_embeddings(batch_h)
        t = self.ent_embeddings(batch_t)
        r = self.rel_embeddings(batch_r)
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
            self.visual_old2new = {i: i for i in range(12842)}
            self.text_old2new = {i: i for i in range(12842)}
            self.visual_cluster_order_map = {}  # {标签: 顺序}
            self.text_cluster_order_map = {}  # {标签: 顺序}

        # 每 3 个 epoch 更新聚类和虚拟映射
        # 对视觉特征进行聚类
        entity_visual = self.img_proj(self.img_embeddings(self.to_var1(torch.arange(0, 12842), use_gpu=True)))
        kmeans_visual = KMeans(n_clusters=100, random_state=42)
        entity_visual_np = entity_visual.detach().cpu().numpy()
        visual_labels = kmeans_visual.fit_predict(entity_visual_np)

        # 对文本特征进行聚类
        entity_text = self.text_proj(self.text_embeddings(self.to_var1(torch.arange(0, 12842), use_gpu=True)))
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
        # print("visual_cluster_order_map:",visual_cluster_order_map)
        # print("visual_labels:",visual_labels)#一定攻克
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
        for entity_id in range(12842):
            v_visual_id = self.visual_old2new[entity_id]  # 假设这里映射为虚拟 ID
            v_text_id = self.text_old2new[entity_id]  # 假设这里映射为虚拟 ID
            # 使用正态分布生成负样本索引（视觉特征）
            visual_negative_sample = np.random.normal(0.0, 1.0, 1) * self.variance + v_visual_id
            visual_negative_sample = (visual_negative_sample.astype(np.int64) + 12842) % 12842  # 确保索引在范围内
            # 映射到虚拟 ID
            visual_mapped_ids = [visual_new2old[visual_negative_sample[0]]]#不是很懂
            visual_mapping_dict[entity_id] = visual_mapped_ids

            # 使用正态分布生成负样本索引（文本特征）
            text_negative_sample = np.random.normal(0.0, 1.0, 1) * self.variance + v_text_id
            text_negative_sample = (text_negative_sample.astype(np.int64) + 12842) % 12842  # 确保索引在范围内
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

    # def sample_similar_entity_embedding(self, sigma=0.1):
    #     """
    #     为批次中的每个实体生成其最相似的实体的嵌入，同时输出一个字典，其中键为实体ID，值为高斯采样后的嵌入。
        
    #     :param batch_ids: 当前批次的实体ID张量 [batch_size]
    #     :param labels: 聚类标签数组 [num_entities]
    #     :param features: 特征矩阵 [num_entities, embedding_dim]
    #     :param feature_type: 特征类型（"text" 或 "visual"）
    #     :param sigma: 高斯噪声的标准差
    #     :return: 字典 {entity_id: 高斯采样嵌入}
    #     """
    #     entityid = self.to_var1(torch.arange(0, 15000), use_gpu=True)#entityid: tensor([    0,     1,     2,  ..., 14997, 14998, 14999], device='cuda:0')
    #     print("entityid:",entityid)
    #     print("img_embeddings device:", self.img_embeddings.weight.device)

    #     entity_visual=self.img_embeddings(entityid)


        
    #     entity_text=self.text_embeddings(entityid)
        
    #     # 对视觉特征进行聚类
    #     kmeans_visual = KMeans(n_clusters=500, random_state=42)
    #     entity_visual1 = entity_visual.detach().cpu().numpy()
    #     visual_labels = kmeans_visual.fit_predict(entity_visual1)

    #     # 对文本特征进行聚类
    #     kmeans_text = KMeans(n_clusters=500, random_state=42)
    #     entity_text1 = entity_text.detach().cpu().numpy()
    #     text_labels = kmeans_text.fit_predict(entity_text1)
        

    #     # 初始化结果字典
    #     text_sampled_embeddings_dict = {}
    #     visual_sampled_embeddings_dict={}


    #     # 遍历批次中的每个实体
    #     for entity_id in entityid:
    #         print("entity_id:",entity_id)
    #         # 获取当前实体的聚类标签
    #         text_entity_label = text_labels[entity_id.item()]
    #         visual_entity_label = visual_labels[entity_id.item()]
    #         # 筛选出同一聚类标签的所有实体索引
    #         same_cluster_indices_text = np.where(text_labels == text_entity_label)[0]
    #         same_cluster_indices_visual = np.where(visual_labels == visual_entity_label)[0]
    #         # 获取该实体的特征
    #         entity_embedding_text = entity_text[entity_id.item()]
    #         entity_embedding_visual = entity_visual[entity_id.item()]

    #         # 计算与该实体同一聚类中其他实体的余弦相似度
    #         similarities_text = []
    #         similarities_visual = []

    #         for idx in same_cluster_indices_text:
    #             if idx != entity_id.item():  # 不与自己比较
    #                 other_embedding = entity_text[idx]
    #                 similarity = torch.cosine_similarity(
    #                     torch.tensor(entity_embedding_text).float(),
    #                     torch.tensor(other_embedding).float(),
    #                     dim=0
    #                 )
    #                 similarities_text.append((idx, similarity.item()))  # 保存索引和相似度

    #         # 按相似度排序，选择与目标实体最相似的实体
    #         similarities_text.sort(key=lambda x: x[1], reverse=True)

    #         if not similarities_text:  # 如果没有找到相似实体
    #             noise = torch.randn_like(entity_embedding_text) * sigma
    #             sampled_embedding =noise+entity_embedding_text
    #         else:  # 选择最相似的实体
    #             most_similar_idx = similarities_text[0][0]
    #             most_similar_embedding = entity_text[most_similar_idx]
    #             noise = torch.randn_like(most_similar_embedding) * sigma
    #             sampled_embedding = most_similar_embedding+noise


    #         text_sampled_embeddings_dict[entity_id.item()] = sampled_embedding



    #         for idx in same_cluster_indices_visual:
    #             if idx != entity_id.item():  # 不与自己比较
    #                 other_embedding = entity_visual[idx]
    #                 similarity = torch.cosine_similarity(
    #                     torch.tensor(entity_embedding_visual).float(),
    #                     torch.tensor(other_embedding).float(),
    #                     dim=0
    #                 )
    #                 similarities_visual.append((idx, similarity.item()))  # 保存索引和相似度

    #         # 按相似度排序，选择与目标实体最相似的实体
    #         similarities_visual.sort(key=lambda x: x[1], reverse=True)

    #         if not similarities_visual:  # 如果没有找到相似实体
    #             noise = torch.randn_like(entity_embedding_visual) * sigma
    #             sampled_embedding =noise+entity_embedding_visual
    #         else:  # 选择最相似的实体
    #             most_similar_idx = similarities_visual[0][0]
    #             most_similar_embedding = entity_visual[most_similar_idx]
    #             noise = torch.randn_like(most_similar_embedding) * sigma
    #             sampled_embedding = most_similar_embedding+noise

    #         visual_sampled_embeddings_dict[entity_id.item()] = sampled_embedding           


    #     return text_sampled_embeddings_dict,visual_sampled_embeddings_dict
    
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

        score = (self.margin - self._calc1(h, t_img_emb, r, "tail_batch")+self.margin - self._calc1(h_img_emb, t, r, "head_batch"))/2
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

        score = (self.margin - self._calc1(h, t_text_emb, r, "tail_batch")+self.margin - self._calc1(h_text_emb, t, r, "head_batch"))/2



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
