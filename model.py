"""Shared encoder and objectives for MTRA, VIPMTL and InfoMTL."""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoConfig, AutoModel, AutoTokenizer


def kl_loss_uncertain2(mu, logvar, label_ids=None, mask_key=0, del_mu=False):
    if del_mu:
        kl_loss = -(1 + logvar - logvar.exp()) / 2
    else:
        kl_loss = -(1 + logvar - mu.pow(2) - logvar.exp()) / 2
    if label_ids is not None:
        indices = [k for k, v in enumerate(label_ids) if v == mask_key]
        kl_loss = kl_loss[indices] if len(indices) > 0 else None
    if kl_loss is not None:
        kl_loss = kl_loss.mean(dim=1).mean()
    return kl_loss

class LatentVariableModule2(nn.Module):

    def __init__(self, input_dim=768, feat_dim=512, dropout=0.0, label_nums=None, var_hidden_detach_flag=False):
        super(LatentVariableModule2, self).__init__()
        self.mu_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(input_dim, feat_dim))
        self.label_nums = label_nums
        self.logvar_head = nn.Sequential(nn.Linear(input_dim, feat_dim))
        self.var_hidden_detach_flag = var_hidden_detach_flag

    def forward(self, x, label):
        mu = self.mu_head(x)
        logvar = self.logvar_head(x if not self.var_hidden_detach_flag else x.detach())
        embedding = self._reparameterize(mu, logvar)
        return (mu, logvar, embedding)

    def _reparameterize(self, mu, logvar):
        std = torch.exp(logvar).sqrt()
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

class WeightUncertaintyLoss(nn.Module):

    def __init__(self, tasks_config, query_wul_flag=False, pooling_method='cls', task_uncertainty_weight=[0, 0], RMSE_flag=False):
        """
        Weight Uncertainty Loss: Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics
        """
        super().__init__()
        self.query_wul_flag = query_wul_flag
        self.pooling_method = pooling_method
        self.task_weight_d = dict(zip(['cls', 'res'], task_uncertainty_weight))
        self.task2uncertainty_weight = dict(((k, task_uncertainty_weight[0 if v['task_type'] == 'cls' else 1]) for k, v in tasks_config.items()))
        self.tasks_config = tasks_config
        self.RMSE_flag = RMSE_flag
        if query_wul_flag:
            self.fc = nn.Linear(768, 1)
        else:
            self.task_num = len(tasks_config)
            self.params = nn.Parameter(torch.zeros(self.task_num, requires_grad=True))
            self.task2index = dict(zip(tasks_config.keys(), range(self.task_num)))

    def forward(self, loss, task, sen2_hidden=None):
        if self.query_wul_flag:
            log_var = self.fc(torch.mean(sen2_hidden, 0)) if self.pooling_method == 'avg' else self.fc(sen2_hidden)
        else:
            log_var = self.params[self.task2index[task]]
        if self.task2uncertainty_weight[task] > 0:
            if self.tasks_config[task]['task_type'] == 'res' and (not self.RMSE_flag):
                w_loss = torch.exp(-log_var) * loss + self.task2uncertainty_weight[task] * log_var
            else:
                w_loss = torch.exp(-0.5 * log_var) * loss + self.task2uncertainty_weight[task] * log_var
        else:
            w_loss = torch.exp(-log_var) * loss + 0.5 * log_var
        return w_loss

class SSCModule(nn.Module):

    def __init__(self, hidden_size, dropout_prob=0.2, output_classes=2):
        """
        SSCModule: Single sentence classification
        """
        super().__init__()
        self.output_layer = nn.Sequential(nn.Dropout(dropout_prob), nn.Linear(hidden_size, output_classes))

    def forward(self, x):
        output = self.output_layer(x)
        return output

class MINE(nn.Module):

    def __init__(self, x_dim, y_dim, hidden_dim=64, mine_loss_weight=1.0, merge_flag=False):
        super(MINE, self).__init__()
        self.merge_flag = merge_flag
        if merge_flag:
            self.net = nn.Sequential(nn.Linear(x_dim + y_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        else:
            self.fc1 = nn.Linear(x_dim, hidden_dim)
            self.fc2 = nn.Linear(y_dim, hidden_dim)
            self.fc3 = nn.Linear(hidden_dim, 1)
        self.mine_loss_weight = mine_loss_weight

    def forward(self, x, y):
        if self.merge_flag:
            joint_input = torch.cat((x, y), dim=1)
            t_joint = torch.clamp(self.net(joint_input), min=-5, max=5)
        else:
            joint_input = self.fc1(x) + self.fc2(y)
            t_joint = torch.clamp(self.fc3(F.relu(joint_input)), min=-5, max=5)
        shuffled_idx = torch.randperm(y.size(0))
        y_marginal = y[shuffled_idx]
        if self.merge_flag:
            marginal_input = torch.cat((x, y_marginal), dim=1)
            t_marginal = torch.clamp(self.net(marginal_input), min=-5, max=5)
        else:
            marginal_input = self.fc1(x) + self.fc2(y_marginal)
            t_marginal = torch.clamp(self.fc3(F.relu(marginal_input)), min=-5, max=5)
        mi = torch.mean(t_joint) - self.mine_loss_weight * torch.log(torch.mean(torch.exp(t_marginal)))
        return mi

class MT_DNN(nn.Module):

    def __init__(self, pretrained_model_path, tasks_config, max_length=256, dropout=0.2, var_weight=0.0, infonce_weight=0.0, cl_temperature=1.0, mine_weight=0.0, mine_latent_dim=128, mine_merge_flag=False, task_weight_flag3=False, task_uncertainty_weight=0.0, task_uncertainty_weight2=0.0, from_checkpoint=None):
        super().__init__()

        if pretrained_model_path:
            self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_path)
            self.bert = AutoModel.from_pretrained(pretrained_model_path)
        else:
            model_dir = str(Path(from_checkpoint).parent)
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.bert = AutoModel.from_config(AutoConfig.from_pretrained(model_dir))

        self.hidden_size = self.bert.config.hidden_size
        self.tasks_config = tasks_config
        self.max_length = max_length
        self.var_weight = var_weight
        self.infonce_weight = infonce_weight
        self.mine_weight = mine_weight
        self.task_weight_flag3 = task_weight_flag3
        if infonce_weight > 0:
            from contrastive_loss import InfoNCE
            self.infonce_loss = InfoNCE(temperature=cl_temperature, reduction='mean', negative_mode='unpaired')
        if mine_weight != 0:
            self.mine_nets = nn.ModuleDict({k.value: MINE(self.hidden_size, v['num_classes'], mine_latent_dim, merge_flag=mine_merge_flag) for k, v in tasks_config.items()})
        if var_weight > 0:
            self.var_modules = nn.ModuleDict({k.value: LatentVariableModule2(self.hidden_size, v['num_classes'], dropout=dropout) for k, v in tasks_config.items()})
        else:
            self.cls = nn.ModuleDict({k.value: SSCModule(self.hidden_size, dropout, v['num_classes']) for k, v in tasks_config.items()})
        self.task_criterion = {'cls': nn.CrossEntropyLoss(), 'res': nn.MSELoss()}
        if task_weight_flag3:
            self.multi_task_criterion = WeightUncertaintyLoss(tasks_config, task_uncertainty_weight=[task_uncertainty_weight, task_uncertainty_weight2])

    def forward(self, x, label, task, pos=None):
        inputs = self.tokenizer(text=x, text_pair=None, padding=True, truncation=True, return_tensors='pt', max_length=self.max_length)
        inputs = {k: v.to(next(self.parameters()).device) for k, v in inputs.items()}
        hidden = self.bert(**inputs).last_hidden_state[:, 0, :]
        mu, kl_loss = (None, None)
        task_type = self.tasks_config[task]['task_type']
        if self.var_weight > 0:
            mu, logvar, sample = self.var_modules[task.value](hidden, label)
            if task_type == 'res':
                kl_loss = kl_loss_uncertain2(mu, logvar)
                pred = sample if self.training else mu
            else:
                pred = torch.zeros_like(mu) if self.training else mu
                for i in range(self.tasks_config[task]['num_classes']):
                    term = kl_loss_uncertain2(mu, logvar, label_ids=label, mask_key=i)
                    if term is not None:
                        kl_loss = term if kl_loss is None else kl_loss + term
                    if self.training:
                        indices = [k for k, v in enumerate(label) if v == i]
                        if indices:
                            pred[indices] = sample[indices]
        else:
            pred = self.cls[task.value](F.relu(hidden))
        criterion = self.task_criterion[task_type]
        if isinstance(label, list):
            loss = sum((criterion(pred[:, i], target) for i, target in enumerate(label))) / len(label)
        else:
            loss = criterion(pred, label)
        total_loss = (loss.item(), kl_loss.item() if kl_loss is not None else 0)
        if self.training and kl_loss is not None:
            loss = loss + self.var_weight * kl_loss
        if self.infonce_weight > 0:
            positive = self.bert(**inputs).last_hidden_state[:, 0, :]
            loss = loss + self.infonce_weight * self.infonce_loss(hidden, positive)
        if self.mine_weight != 0:
            target = torch.stack(label, dim=0).t().float() if isinstance(label, list) else F.one_hot(label, num_classes=self.tasks_config[task]['num_classes']).float()
            loss = loss - self.mine_weight * self.mine_nets[task.value](hidden, target)
        if self.task_weight_flag3:
            loss = self.multi_task_criterion(loss, task)
        return (pred, loss, hidden if mu is None else mu, total_loss)
