# coding:utf-8
from calendar import c
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.optim as optim
import os
import time
import sys
import datetime
import ctypes
import json
import numpy as np
import copy
from tqdm import tqdm
import torch.nn.functional as F
class ModalAlignmentLoss(torch.nn.Module):
    def __init__(self, margin=1.0):
        super(ModalAlignmentLoss, self).__init__()
        self.margin = margin  # 边际参数，控制正负样本之间的最小差异
    
    def forward(self, pos_score, neg_score):
        """
        计算边际损失
        pos_score: 正样本得分
        neg_score: 负样本得分
        """
        # 计算正负样本之间的差异
        loss = torch.max(torch.tensor(0.0).cuda(), self.margin - (pos_score - neg_score))
        
        return torch.mean(loss)

class WCGTrainerGP(object):

    def __init__(self,
                 model=None,
                 data_loader=None,
                 train_times=1000,
                 alpha=0.5,
                 use_gpu=True,
                 opt_method="sgd",
                 save_steps=None,
                 checkpoint_dir=None,
                 generator=None,
                 lrg=None,
                 mu=None):

        self.work_threads = 8
        self.train_times = train_times
        self.margin_alpha = 8  # 你自己设定的超参
        self.opt_method = opt_method
        self.optimizer = None
        self.lr_decay = 0
        self.weight_decay = 0
        self.alpha = alpha
        # learning rate of the generator
        assert lrg is not None
        self.alpha_g = lrg
        self.optimizer_v = None
        self.optimizer_t = None
        self.model = model
        self.data_loader = data_loader
        self.use_gpu = use_gpu
        self.save_steps = save_steps
        self.checkpoint_dir = checkpoint_dir
        
        # the generator part
        assert generator is not None
        assert mu is not None
        self.optimizer_g = None
        self.generator = generator
        self.batch_size = self.model.batch_size
        self.generator.cuda()
        self.mu = mu
        self.beta = 0.1


    def train_one_step(self, data,visual_mapping_dict, text_mapping_dict):
        ######################
        # training D
        ######################
        self.optimizer.zero_grad()
        # print('batch_h',self.to_var(data['batch_h'], self.use_gpu),'batch_t',self.to_var(data['batch_t'], self.use_gpu),'batch_r',self.to_var(data['batch_r'], self.use_gpu),
        #     'batch_y',self.to_var(data['batch_y'], self.use_gpu),
        #     'mode',data['mode'])
        loss, p_score, real_embs = self.model({
            'batch_h': self.to_var(data['batch_h'], self.use_gpu),
            'batch_t': self.to_var(data['batch_t'], self.use_gpu),
            'batch_r': self.to_var(data['batch_r'], self.use_gpu),
            'batch_y': self.to_var(data['batch_y'], self.use_gpu),
            'mode': data['mode']
        })
        loss.backward()
        self.optimizer.step()
        ######################
        # training G
        ######################
        self.optimizer_v.zero_grad()
        loss_v=0.0
        real_embs = [
            real_embs[0][:self.batch_size],
            real_embs[1][:self.batch_size],
            real_embs[2][:self.batch_size]
        ]
        # generate fake multimodal feature
        batch_h_gen = self.to_var(data['batch_h'][0: self.batch_size], self.use_gpu)
        batch_t_gen = self.to_var(data['batch_t'][0: self.batch_size], self.use_gpu)
        batch_r = self.to_var(data['batch_r'][0: self.batch_size], self.use_gpu)
        batch_hs, batch_hv, batch_ht = self.model.model.get_batch_ent_multimodal_embs(batch_h_gen)
        batch_ts, batch_tv, batch_tt = self.model.model.get_batch_ent_multimodal_embs(batch_t_gen)
        batch_gen_hv, batch_gen_ht = self.generator(batch_hs, batch_hv, batch_ht)
        batch_gen_tv, batch_gen_tt = self.generator(batch_ts, batch_tv, batch_tt)

        pos_score_visual=self.model.model.calc_pscore_with_gaussian_sampling_visual({
            'batch_h': self.to_var(data['batch_h'], self.use_gpu),
            'batch_t': self.to_var(data['batch_t'], self.use_gpu),
            'batch_r': self.to_var(data['batch_r'], self.use_gpu),
            'batch_y': self.to_var(data['batch_y'], self.use_gpu),
            'mode': data['mode']
        })

        pos_score_text=self.model.model.calc_pscore_with_gaussian_sampling_text({
            'batch_h': self.to_var(data['batch_h'], self.use_gpu),
            'batch_t': self.to_var(data['batch_t'], self.use_gpu),
            'batch_r': self.to_var(data['batch_r'], self.use_gpu),
            'batch_y': self.to_var(data['batch_y'], self.use_gpu),
            'mode': data['mode']
        })
        

            

        
        neg_score_visual=self.model.model.get_negative_score_visual(batch_h_gen,batch_r, batch_t_gen,visual_mapping_dict, text_mapping_dict)
        loss_part_v = neg_score_visual - pos_score_visual + self.margin_alpha
        loss_part_v = F.relu(loss_part_v)  # clamp到最小0
        # loss_v += self.mu * 10 * (torch.mean(neg_score_visual) - torch.mean(pos_score_visual))
        loss_v += self.mu * 10 * torch.mean(loss_part_v)
        loss_v.backward()
        self.optimizer_v.step()
        ######################
        # training G
        ######################
        self.optimizer_t.zero_grad()
        loss_t=0.0
        neg_score_text=self.model.model.get_negative_score_text(batch_h_gen,batch_r, batch_t_gen,visual_mapping_dict, text_mapping_dict)
        loss_part_t = neg_score_text - pos_score_text + self.margin_alpha
        loss_part_t = F.relu(loss_part_t)  # clamp到最小0
        # loss_t += self.mu * 10 * (torch.mean(neg_score_text) - torch.mean(pos_score_text))
        loss_t += self.mu * 10 * torch.mean(loss_part_t)
        
        
        fake_embs=self.model.model.get_fake_embs(batch_h_gen,batch_r, batch_t_gen,visual_mapping_dict, text_mapping_dict)
        # loss += self.mu * self.calc_gradient_penalty(real_embs, fake_embs)
        loss_t.backward()
        self.optimizer_t.step()

        return loss.item(),loss_v.item(),loss_t.item()
    
    def calc_gradient_penalty(self, real_data, fake_data):
        batchsize = real_data[0].shape[0]
        alpha = torch.rand(batchsize, 1).cuda()
        inter_h = alpha * real_data[0].detach() + ((1 - alpha) * fake_data[0].detach())
        inter_r = alpha * real_data[1].detach() + ((1 - alpha) * fake_data[1].detach())
        inter_t = alpha * real_data[2].detach() + ((1 - alpha) * fake_data[2].detach())
        inter_h = torch.autograd.Variable(inter_h, requires_grad=True)
        inter_r = torch.autograd.Variable(inter_r, requires_grad=True)
        inter_t = torch.autograd.Variable(inter_t, requires_grad=True)
        inters = [inter_h, inter_r, inter_t]
        scores = self.model.model.cal_score(inters)

        gradients = torch.autograd.grad(
            outputs=scores,
            inputs=inters,
            grad_outputs=torch.ones(scores.size()).cuda(),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * self.beta #opt.GP_LAMBDA
        return gradient_penalty

    def run(self):
        if self.use_gpu:
            self.model.cuda()

        if self.optimizer is not None:
            pass
        elif self.opt_method == "Adam" or self.opt_method == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.alpha,
                weight_decay=self.weight_decay,
            )
            self.optimizer_v = optim.Adam(
                self.generator.parameters(),
                lr=self.alpha,
                weight_decay=self.weight_decay,
            )
            self.optimizer_t = optim.Adam(
                self.generator.parameters(),
                lr=self.alpha,#学习率
                weight_decay=self.weight_decay,
            )
            print(
                "Learning Rate of D: {}\nLearning Rate of G: {}".format(
                    self.alpha, self.alpha_g)
            )
        else:
            raise NotImplementedError
        print("Finish initializing...")

        training_range = tqdm(range(self.train_times))
        
        # text_sampled_embeddings_dict,visual_sampled_embeddings_dict=self.model.model.sample_similar_entity_embedding()
        visual_mapping_dict, text_mapping_dict = self.model.model.sample_similar_entity_mapping()

        for epoch in training_range:
            res = 0.0
            res_v = 0.0
            res_t = 0.0
            if epoch%3==0:
                visual_mapping_dict, text_mapping_dict=self.model.model.sample_similar_entity_mapping()
            visual_mapping_dict1=visual_mapping_dict
            text_mapping_dict1=text_mapping_dict
            for data in self.data_loader:
                # loss = self.train_one_step(data,text_sampled_embeddings_dict,visual_sampled_embeddings_dict)
                loss,loss_v, loss_t = self.train_one_step(data,visual_mapping_dict1, text_mapping_dict1)
                res += loss
                res_v+=loss_v
                res_t+=loss_t
            training_range.set_description("Epoch %d |  loss: %f,  loss_v %f,loss_t %f" % (epoch, res, res_v,res_t))
            print("Epoch:",epoch,"model loss:",res)

            if self.save_steps and self.checkpoint_dir and (epoch + 1) % self.save_steps == 0:
                print("Epoch %d has finished, saving..." % (epoch))
                self.model.save_checkpoint(os.path.join(self.checkpoint_dir + "-" + str(epoch) + ".ckpt"))

    def set_model(self, model):
        self.model = model

    def to_var(self, x, use_gpu):
        if use_gpu:
            return Variable(torch.from_numpy(x).cuda())
        else:
            return Variable(torch.from_numpy(x))

    def set_use_gpu(self, use_gpu):
        self.use_gpu = use_gpu

    def set_alpha(self, alpha):
        self.alpha = alpha

    def set_lr_decay(self, lr_decay):
        self.lr_decay = lr_decay

    def set_weight_decay(self, weight_decay):
        self.weight_decay = weight_decay

    def set_opt_method(self, opt_method):
        self.opt_method = opt_method

    def set_train_times(self, train_times):
        self.train_times = train_times

    def set_save_steps(self, save_steps, checkpoint_dir=None):
        self.save_steps = save_steps
        if not self.checkpoint_dir:
            self.set_checkpoint_dir(checkpoint_dir)

    def set_checkpoint_dir(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir


