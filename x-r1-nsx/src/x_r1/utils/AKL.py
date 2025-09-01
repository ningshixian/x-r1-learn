"""
Rethinking Kullback-Leibler Divergence in Knowledge Distillation for Large Language Models
https://arxiv.org/abs/2404.02657
"""
import torch
from torch.nn import functional as F


def get_ratio(teacher_logits, logits, mu=0.5):
    # 计算教师模型和学生模型概率分布之间的差异比例。
    # [B, L, V]
    teacher_logits = torch.masked_fill(teacher_logits, torch.isinf(teacher_logits), 0).to(torch.float32)
    logits = torch.masked_fill(logits, torch.isinf(logits), 0).to(torch.float32)
    
    teacher_probs = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
    student_probs = F.softmax(logits, dim=-1, dtype=torch.float32).detach()

    # 对教师模型的概率按降序排序，并相应重排学生模型的概率
    re_teacher_probs, idx = teacher_probs.sort(dim=-1, descending=True)
    re_student_probs = student_probs.gather(dim=-1, index=idx)

    # 计算两者概率的绝对误差
    errors = torch.abs(re_teacher_probs - re_student_probs)

    cum_sum = torch.cumsum(re_teacher_probs, dim=-1) # B,L,V
    mask = cum_sum > mu
    # mask[:,:,0]=False #第一个概率一定要置False，对应第一个概率>0.5时mask全True
    mask[:,0]=False #第一个概率一定要置False，对应第一个概率>0.5时mask全True

    # 计算高概率区域(s1)和低概率区域(s2)的误差总和
    # s1 = torch.masked_fill(errors, mask, 0.0).sum(dim=-1)
    # s2 = torch.masked_fill(errors, ~mask, 0.0).sum(dim=-1)
    s1 = torch.masked_fill(errors, mask, 0.0)   # [B, L]
    s2 = torch.masked_fill(errors, ~mask, 0.0)   # [B, L]

    # 返回两个区域的误差比例
    return s1/(s1+s2), s2/(s1+s2)

def get_kl(teacher_logits, logits, inf_mask, mask, ratio=None):
    # 计算KL散度损失，可选择加权。
    #ratio: [B,L]

    # teacher_probs = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
    # teacher_logprobs = F.log_softmax(teacher_logits, dim=-1, dtype=torch.float32)
    teacher_probs = torch.exp(teacher_logits)
    teacher_logprobs = teacher_logits
    teacher_prod_probs =  torch.masked_fill(teacher_probs * teacher_logprobs, inf_mask, 0)
    teacher_x =  torch.sum(teacher_prod_probs, dim=-1).view(-1)

    # logprobs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    logprobs = logits
    prod_probs = torch.masked_fill(teacher_probs * logprobs, inf_mask, 0)
    x = torch.sum(prod_probs, dim=-1).view(-1) # [B,L]->[BL]

    # *mask 对padding等无效token的掩码处理
    if ratio == None:
        # distil_loss = torch.sum((teacher_x-x) * mask.view(-1), dim=0) / torch.sum(mask.view(-1), dim=0)
        distil_loss = (teacher_prod_probs-prod_probs)
    else:
        # distil_loss = torch.sum((teacher_x-x) * ratio.view(-1) * mask.view(-1), dim=0) / torch.sum(mask.view(-1), dim=0)
        distil_loss = (teacher_prod_probs-prod_probs) * ratio
    return distil_loss

def AKL(teacher_logits, logits, mask):
    inf_mask = torch.isinf(logits) # [batch, seq, vocab]
    # mask = (no_model_batch["label"] != -100).int() # [batch, seq]
    
    h_ratio, l_ratio = get_ratio(teacher_logits, logits)
    # distil_loss = get_kl(teacher_logits, logits, inf_mask, mask, h_ratio) + get_kl(logits,teacher_logits, inf_mask, mask, l_ratio)
    distil_loss = get_kl(teacher_logits, logits, inf_mask, mask, 0.5) + get_kl(logits,teacher_logits, inf_mask, mask, 0.5)
    return distil_loss
