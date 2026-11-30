import re
import torch

class FGM(object):
    """Reference: https://arxiv.org/pdf/1605.07725.pdf"""

    def __init__(self,
                 model,
                 emb_names=['word_embeddings', "encoder.layer.0"],
                 epsilon=1.0):
        self.model = model
        self.emb_names = emb_names
        self.epsilon = epsilon
        self.emb_backup = {}
        self.grad_backup = {}

    def attack(self, epsilon_var=None):
        """Add adversity."""

        if epsilon_var is None:
            epsilon = self.epsilon
        else:
            epsilon = self.epsilon + epsilon_var * torch.randn(1).cuda()

        for name, param in self.model.named_parameters():
            if param.requires_grad and re.search("|".join(self.emb_names), name):

                self.emb_backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_adv = epsilon * param.grad / norm

                    param.data.add_(r_adv)

    def restore(self):
        """ restore embedding """
        for name, param in self.model.named_parameters():
            if param.requires_grad and re.search("|".join(self.emb_names), name):
                assert name in self.emb_backup
                param.data = self.emb_backup[name]
        self.emb_backup = {}

    def backup_grad(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.grad_backup[name] = param.grad.clone()

    def restore_grad(self):
        for name, param in self.model.named_parameters():

            if param.requires_grad and param.grad is not None:

                if re.search("|".join(self.emb_names), name):
                    param.grad = self.grad_backup[name]
                else:
                    param.grad += self.grad_backup[name]
