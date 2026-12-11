""" Full assembly of the parts to form the complete network """

from .unet_parts import *
from torch import nn
import os
import torch
from torch.distributions import Normal, Independent
from .resnet_backbone import resnet34, resnet18, resnet50, resnet101, resnet152
import torch.nn.functional as F


class SaveFeatures():
    features = None

    def __init__(self, m): self.hook = m.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output): self.features = output

    def remove(self): self.hook.remove()


class UnetBlock(nn.Module):
    def __init__(self, up_in, x_in, n_out):
        super().__init__()
        # super(UnetBlock, self).__init__()
        up_out = x_out = n_out // 2
        self.x_conv = nn.Conv2d(x_in, x_out, 1)
        self.tr_conv = nn.ConvTranspose2d(up_in, up_out, 2, stride=2)

        self.bn = nn.BatchNorm2d(n_out)

    def forward(self, up_p, x_p):
        up_p = self.tr_conv(up_p)
        x_p = self.x_conv(x_p)
        cat_p = torch.cat([up_p, x_p], dim=1)
        return self.bn(F.relu(cat_p))


class ResUNet(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2, pretrained=False):
        super().__init__()
        # super(ResUnet, self).__init__()
        cut, lr_cut = [8, 6]

        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        elif resnet == 'resnet101':
            base_model = resnet101()
        elif resnet == 'resnet152':
            base_model = resnet152
        else:
            raise Exception('The Resnet Model only accept resnet18, resnet34, resnet50,'
                            'resnet101 and resnet152')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.num_classes = num_classes
        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]
        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, self.num_classes, 2, stride=2)

    def forward(self, x):
        x = F.relu(self.rn(x))              # x = [b_size, 2048, 8, 8]

        '''~~~ 0: Decoder ~~~'''
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        fea = x
        output = self.up5(x)
        '''~~~ 0: ENDs ~~~'''

        return output

    def close(self):
        for sf in self.sfs: sf.remove()


class UNet_dist(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2, pretrained=False):
        super().__init__()
        cut, lr_cut = [8, 6]

        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        elif resnet == 'resnet101':
            base_model = resnet101()
        elif resnet == 'resnet152':
            base_model = resnet152
        else:
            raise Exception('The Resnet Model only accept resnet18, resnet34, resnet50,'
                            'resnet101 and resnet152')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.num_classes = num_classes
        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]
        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, self.num_classes*14, 2, stride=2)

    def forward(self, x, training=True):
        rater_num = 6
        x = F.relu(self.rn(x))  # x = [b_size, 2048, 8, 8]
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        output = self.up5(x)

        global_mu = output[:, 0:2, :, :]
        global_sigma = output[:, 2:4, :, :]
        global_sigma = torch.abs(global_sigma)

        mu_residual_list = []
        sigma_rater_list = []
        for i in range(rater_num):
            start_index = 3 + 4 * i
            end_index = start_index + 2
            mu_residual_temp = output[:, start_index:end_index, :, :]
            sigma_rater_temp = output[:, end_index: end_index+2, :, :]
            sigma_rater_temp = torch.abs(sigma_rater_temp)
            mu_residual_list.append(mu_residual_temp)
            sigma_rater_list.append(sigma_rater_temp)

        mu_rater_list = []
        for i in range(rater_num):
            mu_rater_temp = global_mu + mu_residual_list[i]
            mu_rater_list.append(mu_rater_temp)

        global_dist = Independent(Normal(loc=global_mu, scale=global_sigma), 1)
        dist_rater_list = []
        for i in range(rater_num):
            dist_rater_temp = Independent(Normal(loc=mu_rater_list[i], scale=sigma_rater_list[i]), 1)
            dist_rater_list.append(dist_rater_temp)

        if training:
            global_samples = global_dist.rsample([6])
            rater_samples_list = []
            for i in range(rater_num):
                sample_temp = dist_rater_list[i].rsample()
                sample_temp = torch.sigmoid(sample_temp)
                rater_samples_list.append(sample_temp)
        else:
            global_samples = global_dist.sample([50])
            rater_samples_list = []

        global_samples = torch.sigmoid(global_samples)
        return global_mu, global_sigma, mu_rater_list, sigma_rater_list, global_samples, rater_samples_list

    def close(self):
        for sf in self.sfs: sf.remove()


class PADL(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2, rater_num=6, pretrained=False):
        super().__init__()
        cut, lr_cut = [8, 6]
        self.rater_num = rater_num

        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        elif resnet == 'resnet101':
            base_model = resnet101()
        elif resnet == 'resnet152':
            base_model = resnet152
        else:
            raise Exception('The Resnet Model only accept resnet18, resnet34, resnet50,'
                            'resnet101 and resnet152')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.num_classes = num_classes
        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]
        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, 32, 2, stride=2)
        self.bnout = nn.BatchNorm2d(32)

        self.global_mu_head = nn.Conv2d(32, self.num_classes, 1)
        self.global_sigma_head_reduction = nn.Sequential(
                    nn.Conv2d(32, self.num_classes, 1),
                    nn.BatchNorm2d(self.num_classes),
                    nn.ReLU(),
                )
        self.global_sigma_head_output = nn.Conv2d(self.num_classes * 2, self.num_classes, 1)

        self.rater_residual_heads_reduction = list()
        self.rater_residual_heads_output = list()
        self.rater_sigma_heads_reduction = list()
        self.rater_sigma_heads_output = list()
        for i in range(self.rater_num):
            self.rater_residual_heads_reduction.append(
                nn.Sequential(
                    nn.Conv2d(32, self.num_classes, 1),
                    nn.BatchNorm2d(self.num_classes),
                    nn.ReLU(),
                )
            )
            self.rater_residual_heads_output.append(
                nn.Conv2d(self.num_classes * 2, self.num_classes, 1)
            )

            self.rater_sigma_heads_reduction.append(
                nn.Sequential(
                    nn.Conv2d(32, self.num_classes, 1),
                    nn.BatchNorm2d(self.num_classes),
                    nn.ReLU(),
                )
            )
            self.rater_sigma_heads_output.append(
                nn.Conv2d(self.num_classes * 2, self.num_classes, 1)
            )

        self.rater_residual_heads_reduction = nn.ModuleList(self.rater_residual_heads_reduction)
        self.rater_residual_heads_output = nn.ModuleList(self.rater_residual_heads_output)
        self.rater_sigma_heads_reduction = nn.ModuleList(self.rater_sigma_heads_reduction)
        self.rater_sigma_heads_output = nn.ModuleList(self.rater_sigma_heads_output)

    def forward(self, x, training=True):
        x = F.relu(self.rn(x))  # x = [b_size, 2048, 8, 8]
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        global_mu = self.global_mu_head(head_input)
        global_mu_sigmoid = torch.sigmoid(global_mu)
        global_entropy_map = -global_mu_sigmoid * torch.log2(global_mu_sigmoid+1e-6) - \
                             (1 - global_mu_sigmoid) * torch.log2(1 - global_mu_sigmoid+1e-6)
        global_entropy_map = global_entropy_map.detach()
        global_sigma_reduction = self.global_sigma_head_reduction(head_input)
        global_sigma_input = (1 + global_entropy_map) * global_sigma_reduction
        global_sigma_input = torch.cat([global_sigma_input, global_mu], dim=1)
        global_sigma = self.global_sigma_head_output(global_sigma_input)
        global_sigma = torch.abs(global_sigma)

        rater_residual_reduction_list = [self.rater_residual_heads_reduction[i](head_input) for i in range(self.rater_num)]
        rater_residual_input = [(1 + global_entropy_map) * rater_residual_reduction_list[i] for i in range(self.rater_num)]
        rater_residual_input = [torch.cat([rater_residual_input[i], global_mu], dim=1) for i in range(self.rater_num)]
        rater_residual = [self.rater_residual_heads_output[i](rater_residual_input[i]) for i in range(self.rater_num)]

        rater_mu = [rater_residual[i] + global_mu for i in range(self.rater_num)]

        rater_sigma_reduction_list = [self.rater_sigma_heads_reduction[i](head_input) for i in range(self.rater_num)]
        rater_sigma_input = [(1 + global_entropy_map) * rater_sigma_reduction_list[i] for i in range(self.rater_num)]
        rater_sigma_input = [torch.cat([rater_sigma_input[i], rater_mu[i]], dim=1) for i in range(self.rater_num)]
        rater_sigma = [self.rater_sigma_heads_output[i](rater_sigma_input[i]) for i in range(self.rater_num)]

        rater_sigmas = torch.stack(rater_sigma, dim=0)
        rater_sigmas = torch.abs(rater_sigmas)
        rater_mus = torch.stack(rater_mu, dim=0)
        rater_residuals = torch.stack(rater_residual, dim=0)
        rater_dists = list()
        for i in range(self.rater_num):
            rater_dists.append(Independent(Normal(loc=rater_mus[i], scale=rater_sigmas[i], validate_args=False), 1))
        global_dist = Independent(Normal(loc=global_mu, scale=global_sigma, validate_args=False), 1)

        if training:
            rater_samples = [dist.rsample() for dist in rater_dists]
            rater_samples = torch.stack(rater_samples, dim=0)
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = [dist.sample() for dist in rater_dists]
            rater_samples = torch.stack(rater_samples, dim=0)
            global_samples = global_dist.sample([self.rater_num])

        return global_mu, rater_mus, global_sigma, rater_sigmas, rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs: sf.remove()

class NEWPADL_AC(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2, rater_num=6,
                 embed_dim=16, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # ---------------- Backbone ----------------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]

        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, 32, 2, stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # ---------------- Global distribution ----------------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        self.global_sigma_head = nn.Sequential(
            nn.Conv2d(32, num_classes, 1),
            nn.BatchNorm2d(num_classes),
            nn.ReLU(),
            nn.Conv2d(num_classes, num_classes, 1)
        )

        # ---------------- Annotator Embeddings ----------------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        self.mu_offset = nn.Linear(embed_dim, num_classes)
        self.sigma_scale = nn.Linear(embed_dim, num_classes)

        nn.init.zeros_(self.mu_offset.weight)
        nn.init.zeros_(self.mu_offset.bias)
        nn.init.zeros_(self.sigma_scale.weight)
        nn.init.zeros_(self.sigma_scale.bias)

    def forward(self, x, training=True):

        # Backbone
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)
        head_input = F.relu(self.bnout(x))

        # ---------------- Global Distribution ----------------
        global_mu = self.global_mu_head(head_input)
        global_sigma = torch.abs(self.global_sigma_head(head_input)) + 1e-6

        global_dist = Independent(
            Normal(loc=global_mu, scale=global_sigma, validate_args=False), 1
        )

        # ---------------- Annotator Conditioned ----------------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            delta_mu = self.mu_offset(e).view(1, self.num_classes, 1, 1)
            alpha = F.softplus(self.sigma_scale(e)).view(1, self.num_classes, 1, 1)

            mu_r = global_mu + delta_mu
            sigma_r = global_sigma * alpha + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(Normal(loc=mu_r, scale=sigma_r, validate_args=False), 1)
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        # ---------------- Sampling ----------------
        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        # Residuals (for compatibility)
        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals
    

class NEWPADL_AC_FiLM(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # ---------------- Backbone ----------------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]

        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, 32, 2, stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # ---------------- Global Distribution ----------------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        self.global_sigma_head = nn.Sequential(
            nn.Conv2d(32, num_classes, 1),
            nn.BatchNorm2d(num_classes),
            nn.ReLU(),
            nn.Conv2d(num_classes, num_classes, 1)
        )

        # ---------------- Annotator Embeddings ----------------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        # FiLM parameters
        self.gamma_layer = nn.Linear(embed_dim, num_classes)
        self.beta_layer = nn.Linear(embed_dim, num_classes)

        # Sigma reliability scaling
        self.sigma_scale_layer = nn.Linear(embed_dim, num_classes)

        # Stable initialization
        nn.init.ones_(self.gamma_layer.weight)
        nn.init.zeros_(self.gamma_layer.bias)

        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

        nn.init.zeros_(self.sigma_scale_layer.weight)
        nn.init.zeros_(self.sigma_scale_layer.bias)

    def forward(self, x, training=True):

        # ---------------- Backbone ----------------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)
        head_input = F.relu(self.bnout(x))

        # ---------------- Global Distribution ----------------
        global_mu = self.global_mu_head(head_input)
        global_sigma = torch.abs(self.global_sigma_head(head_input)) + 1e-6

        global_dist = Independent(
            Normal(loc=global_mu, scale=global_sigma, validate_args=False), 1
        )

        # ---------------- Annotator-Conditioned ----------------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1, self.num_classes, 1, 1)
            beta = self.beta_layer(e).view(1, self.num_classes, 1, 1)

            mu_r = gamma * global_mu + beta

            alpha = F.softplus(
                self.sigma_scale_layer(e)
            ).view(1, self.num_classes, 1, 1)

            sigma_r = global_sigma * alpha + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(Normal(loc=mu_r,
                                   scale=sigma_r,
                                   validate_args=False), 1)
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        # ---------------- Sampling ----------------
        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()    


class NEWPADL_AC_FiLM_CLASS(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # ---------------- Backbone ----------------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]

        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, 32, 2, stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # ---------------- Global Distribution ----------------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        self.global_sigma_head = nn.Sequential(
            nn.Conv2d(32, num_classes, 1),
            nn.BatchNorm2d(num_classes),
            nn.ReLU(),
            nn.Conv2d(num_classes, num_classes, 1)
        )

        # ---------------- Annotator Embedding ----------------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        # FiLM layers
        self.gamma_layer = nn.Linear(embed_dim, num_classes)
        self.beta_layer = nn.Linear(embed_dim, num_classes)

        self.sigma_scale_layer = nn.Linear(embed_dim, num_classes)

        # ---------------- Class Difficulty ----------------
        self.class_difficulty = nn.Parameter(torch.zeros(num_classes))

        # ---------------- Stable Initialization ----------------
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.ones_(self.gamma_layer.bias)

        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

        nn.init.zeros_(self.sigma_scale_layer.weight)
        nn.init.zeros_(self.sigma_scale_layer.bias)

    def forward(self, x, training=True):

        # -------- Backbone --------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)
        head_input = F.relu(self.bnout(x))

        # -------- Global Distribution --------
        global_mu = self.global_mu_head(head_input)
        global_sigma = torch.abs(self.global_sigma_head(head_input)) + 1e-6

        global_dist = Independent(
            Normal(loc=global_mu, scale=global_sigma, validate_args=False), 1
        )

        # -------- Class Difficulty (bounded 0–1) --------
        difficulty = torch.sigmoid(self.class_difficulty).view(
            1, self.num_classes, 1, 1
        )

        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1, self.num_classes, 1, 1)
            beta = self.beta_layer(e).view(1, self.num_classes, 1, 1)

            # Class-specific FiLM modulation
            mu_r = global_mu + difficulty * (gamma * global_mu + beta)

            alpha = F.softplus(
                self.sigma_scale_layer(e)
            ).view(1, self.num_classes, 1, 1)

            sigma_r = global_sigma * (1 + difficulty * alpha) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(loc=mu_r, scale=sigma_r, validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        # -------- Sampling --------
        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()            


class NEWPADL_AC_FiLM_CLASS_ENTROPY(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # ---------------- Backbone ----------------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2, 4, 5, 6]]

        self.up1 = UnetBlock(512, 256, 256)
        self.up2 = UnetBlock(256, 128, 256)
        self.up3 = UnetBlock(256, 64, 256)
        self.up4 = UnetBlock(256, 64, 256)

        self.up5 = nn.ConvTranspose2d(256, 32, 2, stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # ---------------- Global Distribution ----------------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        self.global_sigma_head = nn.Sequential(
            nn.Conv2d(32, num_classes, 1),
            nn.BatchNorm2d(num_classes),
            nn.ReLU(),
            nn.Conv2d(num_classes, num_classes, 1)
        )

        # ---------------- Annotator Conditioning ----------------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        self.gamma_layer = nn.Linear(embed_dim, num_classes)
        self.beta_layer = nn.Linear(embed_dim, num_classes)
        self.sigma_scale_layer = nn.Linear(embed_dim, num_classes)

        # ---------------- Class Difficulty ----------------
        self.class_difficulty = nn.Parameter(torch.zeros(num_classes))

        # -------- Stable Initialization --------
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.ones_(self.gamma_layer.bias)

        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

        nn.init.zeros_(self.sigma_scale_layer.weight)
        nn.init.zeros_(self.sigma_scale_layer.bias)

    def forward(self, x, training=True):

        # -------- Backbone --------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        # -------- Global μ --------
        global_mu = self.global_mu_head(head_input)

        # -------- Base σ --------
        sigma_base = torch.abs(self.global_sigma_head(head_input)) + 1e-6

        # -------- Entropy (Ambiguity) --------
        prob = torch.sigmoid(global_mu)

        entropy = -prob * torch.log(prob + 1e-6) - \
                  (1 - prob) * torch.log(1 - prob + 1e-6)

        entropy = entropy.detach()  # stabilize training

        # -------- Class Difficulty (scaled 1–2) --------
        difficulty = 1 + torch.sigmoid(self.class_difficulty)
        difficulty = difficulty.view(1, self.num_classes, 1, 1)

        # -------- Entropy-aware Global σ --------
        global_sigma = sigma_base * (1 + difficulty * entropy)

        global_dist = Independent(
            Normal(loc=global_mu, scale=global_sigma, validate_args=False), 1
        )

        # -------- Annotator-specific conditioning --------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1, self.num_classes, 1, 1)
            beta = self.beta_layer(e).view(1, self.num_classes, 1, 1)

            # Class-aware FiLM modulation
            mu_r = global_mu + difficulty * (gamma * global_mu + beta)

            alpha = F.softplus(
                self.sigma_scale_layer(e)
            ).view(1, self.num_classes, 1, 1)

            sigma_r = global_sigma * (1 + difficulty * alpha) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(loc=mu_r,
                           scale=sigma_r,
                           validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        # -------- Sampling --------
        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()            

class NEWPADL_AC_INTERVAR(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # Backbone
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2,4,5,6]]

        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)

        self.up5 = nn.ConvTranspose2d(256,32,2,stride=2)
        self.bnout = nn.BatchNorm2d(32)

        self.global_mu_head = nn.Conv2d(32,num_classes,1)
        self.global_logvar_head = nn.Conv2d(32,num_classes,1)

        # Annotator conditioning
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)
        self.gamma_layer = nn.Linear(embed_dim, num_classes)
        self.beta_layer = nn.Linear(embed_dim, num_classes)
        self.annot_logvar_layer = nn.Linear(embed_dim, num_classes)

        # Class difficulty in log-variance space
        self.class_logvar_difficulty = nn.Parameter(
            torch.zeros(num_classes)
        )

        # Stable init
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.ones_(self.gamma_layer.bias)
        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)
        nn.init.zeros_(self.annot_logvar_layer.weight)
        nn.init.zeros_(self.annot_logvar_layer.bias)

    def forward(self, x, inter_var=None, training=True):

        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        # Global mean
        global_mu = self.global_mu_head(head_input)

        # Base log-variance
        base_logvar = self.global_logvar_head(head_input)

        # -------- Inter-Rater Variance Injection --------
        if inter_var is None:
            # fallback (inference)
            prob = torch.sigmoid(global_mu)
            inter_var = -prob * torch.log(prob+1e-6) - \
                        (1-prob)*torch.log(1-prob+1e-6)

        inter_var = inter_var.detach()

        difficulty = self.class_logvar_difficulty.view(
            1, self.num_classes, 1, 1
        )

        global_logvar = base_logvar + difficulty * inter_var

        global_sigma = torch.exp(0.5 * global_logvar) + 1e-6

        global_dist = Independent(
            Normal(global_mu, global_sigma, validate_args=False), 1
        )

        # -------- Annotator-specific --------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1,self.num_classes,1,1)
            beta  = self.beta_layer(e).view(1,self.num_classes,1,1)

            mu_r = global_mu + (gamma * global_mu + beta)

            annot_logvar = F.softplus(
                self.annot_logvar_layer(e)
            ).view(1,self.num_classes,1,1)

            rater_logvar = global_logvar + annot_logvar

            sigma_r = torch.exp(0.5 * rater_logvar) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(mu_r, sigma_r, validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals            
    
class NEWPADL_AC_SPATIAL(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # -------- Backbone --------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2,4,5,6]]

        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)

        self.up5 = nn.ConvTranspose2d(256,32,2,stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # -------- Global μ --------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        # -------- Global LogVar --------
        self.global_logvar_head = nn.Conv2d(32, num_classes, 1)

        # -------- Shared Spatial Residual --------
        self.shared_residual_head = nn.Conv2d(32, num_classes, 1)

        # -------- Annotator Conditioning --------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        self.gamma_layer = nn.Linear(embed_dim, num_classes)
        self.beta_layer = nn.Linear(embed_dim, num_classes)
        self.residual_scale_layer = nn.Linear(embed_dim, num_classes)
        self.annot_logvar_layer = nn.Linear(embed_dim, num_classes)

        # -------- Class Difficulty (log-var space) --------
        self.class_logvar_difficulty = nn.Parameter(
            torch.zeros(num_classes)
        )

        # -------- Stable Init --------
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.ones_(self.gamma_layer.bias)

        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

        nn.init.zeros_(self.residual_scale_layer.weight)
        nn.init.zeros_(self.residual_scale_layer.bias)

        nn.init.zeros_(self.annot_logvar_layer.weight)
        nn.init.zeros_(self.annot_logvar_layer.bias)

    def forward(self, x, inter_var=None, training=True):

        # -------- Backbone --------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        # -------- Global μ --------
        global_mu = self.global_mu_head(head_input)

        # -------- Shared Spatial Residual Base --------
        spatial_residual_base = self.shared_residual_head(head_input)

        # -------- Global LogVar --------
        base_logvar = self.global_logvar_head(head_input)

        if inter_var is None:
            prob = torch.sigmoid(global_mu)
            inter_var = -prob * torch.log(prob+1e-6) - \
                        (1-prob)*torch.log(1-prob+1e-6)

        inter_var = inter_var.detach()

        difficulty = self.class_logvar_difficulty.view(
            1, self.num_classes, 1, 1
        )

        global_logvar = base_logvar + difficulty * inter_var
        global_sigma = torch.exp(0.5 * global_logvar) + 1e-6

        global_dist = Independent(
            Normal(global_mu, global_sigma, validate_args=False), 1
        )

        # -------- Annotator-Specific --------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1,self.num_classes,1,1)
            beta  = self.beta_layer(e).view(1,self.num_classes,1,1)

            # Lightweight spatial modulation
            residual_scale = self.residual_scale_layer(e).view(
                1,self.num_classes,1,1
            )

            spatial_residual = residual_scale * spatial_residual_base

            mu_r = global_mu + (gamma * global_mu + beta) \
                   + spatial_residual

            annot_logvar = F.softplus(
                self.annot_logvar_layer(e)
            ).view(1,self.num_classes,1,1)

            rater_logvar = global_logvar + annot_logvar
            sigma_r = torch.exp(0.5 * rater_logvar) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(mu_r, sigma_r, validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()    



class NEWPADL_AC_SPATIAL_INTERACTION(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()
        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # -------- Backbone --------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2,4,5,6]]

        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)

        self.up5 = nn.ConvTranspose2d(256,32,2,stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # -------- Global Mean --------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        # -------- Base Log-Variance --------
        self.global_logvar_head = nn.Conv2d(32, num_classes, 1)

        # -------- Shared Spatial Residual --------
        self.shared_residual_head = nn.Conv2d(32, num_classes, 1)

        # -------- Annotator Embedding --------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        # Mean conditioning
        self.gamma_layer = nn.Linear(embed_dim, num_classes)
        self.beta_layer = nn.Linear(embed_dim, num_classes)
        self.residual_scale_layer = nn.Linear(embed_dim, num_classes)

        # Variance conditioning
        self.annot_global_logvar = nn.Linear(embed_dim, num_classes)
        self.annot_class_interaction = nn.Linear(embed_dim, num_classes)

        # -------- Class Structural Difficulty --------
        self.class_logvar_difficulty = nn.Parameter(
            torch.zeros(num_classes)
        )

        # -------- Stable Initialization --------
        nn.init.zeros_(self.gamma_layer.weight)
        nn.init.ones_(self.gamma_layer.bias)

        nn.init.zeros_(self.beta_layer.weight)
        nn.init.zeros_(self.beta_layer.bias)

        nn.init.zeros_(self.residual_scale_layer.weight)
        nn.init.zeros_(self.residual_scale_layer.bias)

        nn.init.zeros_(self.annot_global_logvar.weight)
        nn.init.zeros_(self.annot_global_logvar.bias)

        nn.init.zeros_(self.annot_class_interaction.weight)
        nn.init.zeros_(self.annot_class_interaction.bias)

    def forward(self, x, inter_var=None, training=True):

        # -------- Backbone --------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        # -------- Global μ --------
        global_mu = self.global_mu_head(head_input)

        # -------- Shared Spatial Residual Base --------
        spatial_residual_base = self.shared_residual_head(head_input)

        # -------- Base Log-Variance --------
        base_logvar = self.global_logvar_head(head_input)

        # -------- Inter-Rater Variance Injection --------
        if inter_var is None:
            prob = torch.sigmoid(global_mu)
            inter_var = -prob * torch.log(prob+1e-6) - \
                        (1-prob)*torch.log(1-prob+1e-6)

        inter_var = inter_var.detach()

        # -------- Class Structural Difficulty --------
        difficulty = self.class_logvar_difficulty.view(
            1, self.num_classes, 1, 1
        )

        global_logvar = base_logvar + difficulty * inter_var
        global_sigma = torch.exp(0.5 * global_logvar) + 1e-6

        global_dist = Independent(
            Normal(global_mu, global_sigma, validate_args=False), 1
        )

        # -------- Annotator-Specific Modeling --------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            # ----- Mean -----
            gamma = self.gamma_layer(e).view(1,self.num_classes,1,1)
            beta  = self.beta_layer(e).view(1,self.num_classes,1,1)

            residual_scale = self.residual_scale_layer(e).view(
                1,self.num_classes,1,1
            )

            spatial_residual = residual_scale * spatial_residual_base

            mu_r = global_mu + (gamma * global_mu + beta) \
                   + spatial_residual

            # ----- Variance -----
            annot_global = F.softplus(
                self.annot_global_logvar(e)
            ).view(1,self.num_classes,1,1)

            annot_class_inter = self.annot_class_interaction(e).view(
                1,self.num_classes,1,1
            )

            rater_logvar = global_logvar \
                           + annot_global \
                           + annot_class_inter * inter_var

            sigma_r = torch.exp(0.5 * rater_logvar) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(mu_r, sigma_r, validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()       


                
    

class PADL_BASE(NEWPADL_AC_SPATIAL_INTERACTION):

    def forward(self, x, inter_var=None, training=True):

        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        global_mu = self.global_mu_head(head_input)
        base_logvar = self.global_logvar_head(head_input)

        global_sigma = torch.exp(0.5 * base_logvar) + 1e-6

        # replicate for raters
        rater_mus = global_mu.unsqueeze(0).repeat(self.rater_num,1,1,1,1)
        rater_sigmas = global_sigma.unsqueeze(0).repeat(self.rater_num,1,1,1,1)

        rater_samples = rater_mus
        global_samples = rater_mus
        rater_residuals = torch.zeros_like(rater_mus)

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals


class PADL_AC(NEWPADL_AC_SPATIAL_INTERACTION):

    def forward(self, x, inter_var=None, training=True):

        global_mu, rater_mus, global_sigma, rater_sigmas, \
        _, _, _ = super().forward(x, inter_var, training)

        rater_mus = global_mu.unsqueeze(0).repeat(self.rater_num,1,1,1,1)
        rater_sigmas = global_sigma.unsqueeze(0).repeat(self.rater_num,1,1,1,1)

        rater_samples = rater_mus
        global_samples = rater_mus
        rater_residuals = torch.zeros_like(rater_mus)

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

class PADL_AC_MEAN(NEWPADL_AC_SPATIAL_INTERACTION):

    def forward(self, x, inter_var=None, training=True):

        global_mu, _, global_sigma, _, _, _, _ = \
            super().forward(x, inter_var, training)

        rater_mus = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1,self.num_classes,1,1)
            beta = self.beta_layer(e).view(1,self.num_classes,1,1)

            mu_r = global_mu + gamma * global_mu + beta

            rater_mus.append(mu_r)

        rater_mus = torch.stack(rater_mus, dim=0)

        rater_sigmas = global_sigma.unsqueeze(0).repeat(self.rater_num,1,1,1,1)

        rater_samples = rater_mus
        global_samples = rater_mus
        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

class PADL_AC_SPATIAL(NEWPADL_AC_SPATIAL_INTERACTION):

    def forward(self, x, inter_var=None, training=True):

        global_mu, _, global_sigma, _, _, _, _ = \
            super().forward(x, inter_var, training)

        spatial_residual_base = self.shared_residual_head(
            F.relu(self.bnout(self.up5(self.up4(
                self.up3(self.up2(self.up1(
                F.relu(self.rn(x)), self.sfs[3].features),
                self.sfs[2].features),
                self.sfs[1].features),
                self.sfs[0].features)))))
        

        rater_mus = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            gamma = self.gamma_layer(e).view(1,self.num_classes,1,1)
            beta = self.beta_layer(e).view(1,self.num_classes,1,1)

            residual_scale = self.residual_scale_layer(e).view(
                1,self.num_classes,1,1
            )

            spatial_residual = residual_scale * spatial_residual_base

            mu_r = global_mu + gamma * global_mu + beta + spatial_residual

            rater_mus.append(mu_r)

        rater_mus = torch.stack(rater_mus, dim=0)

        rater_sigmas = global_sigma.unsqueeze(0).repeat(self.rater_num,1,1,1,1)

        rater_samples = rater_mus
        global_samples = rater_mus
        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

class PADL_AC_VAR(NEWPADL_AC_SPATIAL_INTERACTION):

    def forward(self, x, inter_var=None, training=True):

        global_mu, rater_mus, global_sigma, _, _, _, _ = \
            super().forward(x, inter_var, training)

        rater_sigmas = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            annot_global = F.softplus(
                self.annot_global_logvar(e)
            ).view(1,self.num_classes,1,1)

            sigma_r = global_sigma + annot_global

            rater_sigmas.append(sigma_r)

        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        rater_samples = rater_mus
        global_samples = rater_mus
        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals
    
class NEWPADL_FEATURE_FiLM(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()

        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        # ---------- Backbone ----------
        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2,4,5,6]]

        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)

        self.up5 = nn.ConvTranspose2d(256,32,2,stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # ---------- Heads ----------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)
        self.global_logvar_head = nn.Conv2d(32, num_classes, 1)

        self.shared_residual_head = nn.Conv2d(32, num_classes, 1)

        # ---------- Annotator Embedding ----------
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        # ---------- Feature FiLM (NEW) ----------
        self.gamma_feature = nn.Linear(embed_dim, 32)
        self.beta_feature  = nn.Linear(embed_dim, 32)

        # ---------- Mean Residual ----------
        self.residual_scale_layer = nn.Linear(embed_dim, num_classes)

        # ---------- Variance conditioning ----------
        self.annot_global_logvar = nn.Linear(embed_dim, num_classes)
        self.annot_class_interaction = nn.Linear(embed_dim, num_classes)

        # ---------- Class Difficulty ----------
        self.class_logvar_difficulty = nn.Parameter(
            torch.zeros(num_classes)
        )

        # ---------- Initialization ----------
        nn.init.zeros_(self.gamma_feature.weight)
        nn.init.ones_(self.gamma_feature.bias)

        nn.init.zeros_(self.beta_feature.weight)
        nn.init.zeros_(self.beta_feature.bias)

        nn.init.zeros_(self.residual_scale_layer.weight)
        nn.init.zeros_(self.residual_scale_layer.bias)

        nn.init.zeros_(self.annot_global_logvar.weight)
        nn.init.zeros_(self.annot_global_logvar.bias)

        nn.init.zeros_(self.annot_class_interaction.weight)
        nn.init.zeros_(self.annot_class_interaction.bias)

    def forward(self, x, inter_var=None, training=True):

        # ---------- Backbone ----------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        # ---------- Global Prediction ----------
        global_mu = self.global_mu_head(head_input)
        base_logvar = self.global_logvar_head(head_input)

        # ---------- Spatial Residual ----------
        spatial_residual_base = self.shared_residual_head(head_input)

        # ---------- Inter-Rater Variance ----------
        if inter_var is None:
            prob = torch.sigmoid(global_mu)
            inter_var = -prob * torch.log(prob+1e-6) - \
                        (1-prob)*torch.log(1-prob+1e-6)

        inter_var = inter_var.detach()

        difficulty = self.class_logvar_difficulty.view(
            1, self.num_classes, 1, 1
        )

        global_logvar = base_logvar + difficulty * inter_var
        global_sigma = torch.exp(0.5 * global_logvar) + 1e-6

        global_dist = Independent(
            Normal(global_mu, global_sigma, validate_args=False), 1
        )

        # ---------- Annotator Predictions ----------
        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            # ---------- FEATURE FiLM (KEY CHANGE) ----------
            gamma_f = self.gamma_feature(e).view(1,32,1,1)
            beta_f  = self.beta_feature(e).view(1,32,1,1)

            feature_r = head_input + gamma_f * head_input + beta_f

            mu_r = self.global_mu_head(feature_r)

            # ---------- Spatial refinement ----------
            residual_scale = self.residual_scale_layer(e).view(
                1,self.num_classes,1,1
            )

            spatial_residual = residual_scale * spatial_residual_base

            mu_r = mu_r + spatial_residual

            # ---------- Variance ----------
            annot_global = F.softplus(
                self.annot_global_logvar(e)
            ).view(1,self.num_classes,1,1)

            annot_class_inter = self.annot_class_interaction(e).view(
                1,self.num_classes,1,1
            )

            rater_logvar = global_logvar \
                           + annot_global \
                           + annot_class_inter * inter_var

            sigma_r = torch.exp(0.5 * rater_logvar) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(mu_r, sigma_r, validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()    

class NEWPADL_MULTI_FiLM(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()

        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2,4,5,6]]

        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)

        self.up5 = nn.ConvTranspose2d(256,32,2,stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # Heads
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)
        self.global_logvar_head = nn.Conv2d(32, num_classes, 1)

        self.shared_residual_head = nn.Conv2d(32, num_classes, 1)

        # Annotator embedding
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        # -------- FiLM on encoder features --------
        self.gamma_enc = nn.Linear(embed_dim, 512)
        self.beta_enc  = nn.Linear(embed_dim, 512)

        # -------- FiLM on decoder features --------
        self.gamma_dec = nn.Linear(embed_dim, 32)
        self.beta_dec  = nn.Linear(embed_dim, 32)

        # Residual refinement
        self.residual_scale_layer = nn.Linear(embed_dim, num_classes)

        # Variance modeling
        self.annot_global_logvar = nn.Linear(embed_dim, num_classes)
        self.annot_class_interaction = nn.Linear(embed_dim, num_classes)

        self.class_logvar_difficulty = nn.Parameter(
            torch.zeros(num_classes)
        )

    def forward(self, x, inter_var=None, training=True):

        # -------- Encoder --------
        x = self.rn(x)

        # save encoder feature before decoder
        encoder_feature = x

        # decoder
        x = F.relu(x)
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        global_mu = self.global_mu_head(head_input)
        base_logvar = self.global_logvar_head(head_input)

        spatial_residual_base = self.shared_residual_head(head_input)

        if inter_var is None:
            prob = torch.sigmoid(global_mu)
            inter_var = -prob * torch.log(prob+1e-6) - \
                        (1-prob)*torch.log(1-prob+1e-6)

        inter_var = inter_var.detach()

        difficulty = self.class_logvar_difficulty.view(
            1,self.num_classes,1,1
        )

        global_logvar = base_logvar + difficulty * inter_var
        global_sigma = torch.exp(0.5 * global_logvar) + 1e-6

        global_dist = Independent(
            Normal(global_mu, global_sigma, validate_args=False), 1
        )

        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r, device=global_mu.device)
            )

            # ---------- Encoder FiLM ----------
            gamma_e = self.gamma_enc(e).view(1,512,1,1)
            beta_e  = self.beta_enc(e).view(1,512,1,1)

            enc_feat = encoder_feature + gamma_e*encoder_feature + beta_e

            # ---------- Decoder FiLM ----------
            gamma_d = self.gamma_dec(e).view(1,32,1,1)
            beta_d  = self.beta_dec(e).view(1,32,1,1)

            feature_r = head_input + gamma_d*head_input + beta_d

            mu_r = self.global_mu_head(feature_r)

            residual_scale = self.residual_scale_layer(e).view(
                1,self.num_classes,1,1
            )

            mu_r = mu_r + residual_scale * spatial_residual_base

            annot_global = F.softplus(
                self.annot_global_logvar(e)
            ).view(1,self.num_classes,1,1)

            annot_class_inter = self.annot_class_interaction(e).view(
                1,self.num_classes,1,1
            )

            rater_logvar = global_logvar \
                           + annot_global \
                           + annot_class_inter * inter_var

            sigma_r = torch.exp(0.5 * rater_logvar) + 1e-6

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(mu_r, sigma_r, validate_args=False), 1
                )
            )

        rater_mus = torch.stack(rater_mus, dim=0)
        rater_sigmas = torch.stack(rater_sigmas, dim=0)

        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists], dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals            
    

class NEWPADL_FEATURE_FiLM_BOUNDARY(nn.Module):

    def __init__(self, resnet='resnet34', num_classes=2,
                 rater_num=6, embed_dim=32, pretrained=False):

        super().__init__()

        cut = 8
        self.rater_num = rater_num
        self.num_classes = num_classes

        if resnet == 'resnet34':
            base_model = resnet34
        elif resnet == 'resnet18':
            base_model = resnet18
        elif resnet == 'resnet50':
            base_model = resnet50
        else:
            raise Exception('Unsupported backbone')

        layers = list(base_model(pretrained=pretrained).children())[:cut]
        base_layers = nn.Sequential(*layers)
        self.rn = base_layers

        self.sfs = [SaveFeatures(base_layers[i]) for i in [2,4,5,6]]

        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)

        self.up5 = nn.ConvTranspose2d(256,32,2,stride=2)
        self.bnout = nn.BatchNorm2d(32)

        # ------------------------------
        # Attention for consensus head
        # ------------------------------
        self.attention = nn.Sequential(
            nn.Conv2d(32,32,1),
            nn.Sigmoid()
        )

        # ------------------------------
        # Consensus mean head
        # ------------------------------
        self.global_mu_head = nn.Conv2d(32, num_classes, 1)

        # ------------------------------
        # Boundary refinement
        # ------------------------------
        self.boundary_conv1 = nn.Conv2d(32,32,3,padding=1)
        self.boundary_conv2 = nn.Conv2d(32,num_classes,1)

        # ------------------------------
        # Base log variance
        # ------------------------------
        self.global_logvar_head = nn.Conv2d(32, num_classes, 1)

        self.shared_residual_head = nn.Conv2d(32, num_classes, 1)

        # Annotator embedding
        self.annotator_embed = nn.Embedding(rater_num, embed_dim)

        # Feature FiLM conditioning
        self.gamma_feature = nn.Linear(embed_dim, 32)
        self.beta_feature  = nn.Linear(embed_dim, 32)

        # Spatial refinement
        self.residual_scale_layer = nn.Linear(embed_dim, num_classes)

        # Variance modeling
        self.annot_global_logvar = nn.Linear(embed_dim, num_classes)
        self.annot_class_interaction = nn.Linear(embed_dim, num_classes)

        # Class difficulty
        self.class_logvar_difficulty = nn.Parameter(
            torch.zeros(num_classes)
        )

        # Variance temperature
        self.sigma_temp = nn.Parameter(torch.tensor(1.0))

        # Stable initialization
        nn.init.zeros_(self.gamma_feature.weight)
        nn.init.ones_(self.gamma_feature.bias)

        nn.init.zeros_(self.beta_feature.weight)
        nn.init.zeros_(self.beta_feature.bias)

        nn.init.zeros_(self.residual_scale_layer.weight)
        nn.init.zeros_(self.residual_scale_layer.bias)

        nn.init.zeros_(self.annot_global_logvar.weight)
        nn.init.zeros_(self.annot_global_logvar.bias)

        nn.init.zeros_(self.annot_class_interaction.weight)
        nn.init.zeros_(self.annot_class_interaction.bias)

    def forward(self, x, inter_var=None, training=True):

        # ------------------------------
        # Backbone
        # ------------------------------
        x = F.relu(self.rn(x))
        x = self.up1(x, self.sfs[3].features)
        x = self.up2(x, self.sfs[2].features)
        x = self.up3(x, self.sfs[1].features)
        x = self.up4(x, self.sfs[0].features)
        x = self.up5(x)

        head_input = F.relu(self.bnout(x))

        # ------------------------------
        # Attention gating
        # ------------------------------
        att = self.attention(head_input)
        head_input = head_input * att

        # ------------------------------
        # Base consensus mean
        # ------------------------------
        base_mu = self.global_mu_head(head_input)

        # ------------------------------
        # Boundary refinement
        # ------------------------------
        boundary_feat = F.relu(self.boundary_conv1(head_input))
        boundary_map = self.boundary_conv2(boundary_feat)

        global_mu = base_mu + boundary_map

        # ------------------------------
        # Base variance
        # ------------------------------
        base_logvar = self.global_logvar_head(head_input)

        spatial_residual_base = self.shared_residual_head(head_input)

        if inter_var is None:
            prob = torch.sigmoid(global_mu)
            inter_var = -prob*torch.log(prob+1e-6) \
                        -(1-prob)*torch.log(1-prob+1e-6)

        inter_var = inter_var.detach()

        difficulty = self.class_logvar_difficulty.view(
            1,self.num_classes,1,1
        )

        global_logvar = base_logvar + difficulty * inter_var

        global_sigma = self.sigma_temp * torch.exp(0.5*global_logvar)
        global_sigma = torch.clamp(global_sigma, min=0.01)

        global_dist = Independent(
            Normal(global_mu, global_sigma, validate_args=False),1
        )

        rater_mus = []
        rater_sigmas = []
        rater_dists = []

        for r in range(self.rater_num):

            e = self.annotator_embed(
                torch.tensor(r,device=global_mu.device)
            )

            # Feature FiLM
            gamma_f = self.gamma_feature(e).view(1,32,1,1)
            beta_f  = self.beta_feature(e).view(1,32,1,1)

            feature_r = head_input + gamma_f*head_input + beta_f

            mu_r = self.global_mu_head(feature_r)

            # Spatial refinement
            residual_scale = self.residual_scale_layer(e).view(
                1,self.num_classes,1,1
            )

            mu_r = mu_r + residual_scale * spatial_residual_base

            # Variance
            annot_global = F.softplus(
                self.annot_global_logvar(e)
            ).view(1,self.num_classes,1,1)

            annot_class_inter = self.annot_class_interaction(e).view(
                1,self.num_classes,1,1
            )

            rater_logvar = global_logvar \
                           + annot_global \
                           + annot_class_inter*inter_var

            sigma_r = self.sigma_temp * torch.exp(0.5*rater_logvar)
            sigma_r = torch.clamp(sigma_r, min=0.01)

            rater_mus.append(mu_r)
            rater_sigmas.append(sigma_r)

            rater_dists.append(
                Independent(
                    Normal(mu_r,sigma_r,validate_args=False),1
                )
            )

        rater_mus = torch.stack(rater_mus,dim=0)
        rater_sigmas = torch.stack(rater_sigmas,dim=0)

        if training:
            rater_samples = torch.stack(
                [dist.rsample() for dist in rater_dists],dim=0
            )
            global_samples = global_dist.rsample([self.rater_num])
        else:
            rater_samples = torch.stack(
                [dist.sample() for dist in rater_dists],dim=0
            )
            global_samples = global_dist.sample([self.rater_num])

        rater_residuals = rater_mus - global_mu

        return global_mu, rater_mus, global_sigma, rater_sigmas, \
               rater_samples, global_samples, rater_residuals

    def close(self):
        for sf in self.sfs:
            sf.remove()

# ============================================================
# CADP-Net (IEEE Access revision implementation)
# Class-Specific Distribution Learning (CSDL) +
# Annotator-Specific Preference Estimation (ASPE)
# ============================================================

class _CADPFeatureEncoder(nn.Module):
    """Compact encoder used inside each ASPE Y-branch."""
    def __init__(self, in_channels, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width*2, 3, padding=1), nn.BatchNorm2d(width*2), nn.ReLU(inplace=True),
            nn.Conv2d(width*2, width*2, 3, padding=1), nn.BatchNorm2d(width*2), nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class CADP_ASPE(nn.Module):
    """One annotator-specific Y-shaped preference estimator.

    One branch encodes the RGB image and the second encodes the CSDL
    meta-segmentation. Their features are fused by a common decoder.
    """
    def __init__(self, num_classes=2, width=32):
        super().__init__()
        self.image_encoder = _CADPFeatureEncoder(3, width)
        self.meta_encoder = _CADPFeatureEncoder(num_classes, width)
        self.fuse = nn.Sequential(
            nn.Conv2d(width*4, width*2, 3, padding=1), nn.BatchNorm2d(width*2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(width*2, width, 2, stride=2), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, num_classes, 1),
        )

    def forward(self, image, meta):
        fi = self.image_encoder(image)
        fm = self.meta_encoder(meta)
        return self.fuse(torch.cat([fi, fm], dim=1))


class CADPNet(nn.Module):
    """CADP-Net reconstructed from the manuscript.

    Backbone: U-Net decoder with ResNet-34 encoder, matching the existing
    project implementation. CSDL predicts one Gaussian (mu_c, sigma_c) per
    segmentation class. Training uses reparameterized sampling; inference
    uses stochastic sampling. Concatenated class samples form F_Out, which is
    passed with the original image to R dedicated ASPE networks.

    distribution_mode:
      'class_specific' -> independent class-specific heads (main CADP-Net)
      'shared'         -> generic/shared Gaussian ablation
      'deterministic'  -> no stochastic distribution ablation
    """
    def __init__(self, resnet='resnet34', num_classes=2, rater_num=6,
                 pretrained=False, distribution_mode='class_specific',
                 sigma_eps=1e-6, aspe_width=32, pretrained_path=None):
        super().__init__()
        if resnet != 'resnet34':
            raise ValueError('CADP-Net manuscript configuration uses resnet34.')
        self.num_classes = num_classes
        self.rater_num = rater_num
        self.distribution_mode = distribution_mode
        self.sigma_eps = sigma_eps

        base_model = resnet34
        backbone = base_model(pretrained=pretrained)
        if pretrained_path is not None and os.path.exists(str(pretrained_path)):
            state = torch.load(str(pretrained_path), map_location='cpu', weights_only=False)
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            state = {k.replace('module.', ''): v for k,v in state.items()}
            missing, unexpected = backbone.load_state_dict(state, strict=False)
            print(f'CADP-Net: loaded local ResNet-34 weights from {pretrained_path} (missing={len(missing)}, unexpected={len(unexpected)})')
        layers = list(backbone.children())[:8]
        self.rn = nn.Sequential(*layers)
        self.sfs = [SaveFeatures(self.rn[i]) for i in [2,4,5,6]]
        self.up1 = UnetBlock(512,256,256)
        self.up2 = UnetBlock(256,128,256)
        self.up3 = UnetBlock(256,64,256)
        self.up4 = UnetBlock(256,64,256)
        self.feature_up = nn.ConvTranspose2d(256,32,2,stride=2)
        self.feature_bn = nn.BatchNorm2d(32)

        if distribution_mode == 'shared':
            self.shared_mu_head = nn.Conv2d(32,1,1)
            self.shared_sigma_head = nn.Conv2d(32,1,1)
        else:
            self.class_mu_heads = nn.ModuleList([nn.Conv2d(32,1,1) for _ in range(num_classes)])
            self.class_sigma_heads = nn.ModuleList([nn.Conv2d(32,1,1) for _ in range(num_classes)])

        self.aspe = nn.ModuleList([
            CADP_ASPE(num_classes=num_classes, width=aspe_width)
            for _ in range(rater_num)
        ])

    def _features(self, image):
        x = F.relu(self.rn(image))
        x = self.up1(x,self.sfs[3].features)
        x = self.up2(x,self.sfs[2].features)
        x = self.up3(x,self.sfs[1].features)
        x = self.up4(x,self.sfs[0].features)
        return F.relu(self.feature_bn(self.feature_up(x)))

    def forward(self, image, training=True, return_dict=False):
        feat = self._features(image)

        if self.distribution_mode == 'shared':
            mu0 = self.shared_mu_head(feat)
            sg0 = torch.abs(self.shared_sigma_head(feat)) + self.sigma_eps
            mu = mu0.repeat(1,self.num_classes,1,1)
            sigma = sg0.repeat(1,self.num_classes,1,1)
        else:
            mu = torch.cat([h(feat) for h in self.class_mu_heads], dim=1)
            sigma = torch.cat([torch.abs(h(feat))+self.sigma_eps for h in self.class_sigma_heads], dim=1)

        if self.distribution_mode == 'deterministic':
            meta_logits = mu
        else:
            dist = Normal(loc=mu, scale=sigma, validate_args=False)
            meta_logits = dist.rsample() if training else dist.sample()

        # F_Out in probability space gives the ASPE branch a stable segmentation representation.
        meta = torch.sigmoid(meta_logits)
        annotator_logits = torch.stack([branch(image,meta) for branch in self.aspe], dim=0)

        out = {
            'mu': mu,
            'sigma': sigma,
            'meta_logits': meta_logits,
            'meta': meta,
            'annotator_logits': annotator_logits,
        }
        if return_dict:
            return out
        return mu, sigma, meta_logits, annotator_logits

    def close(self):
        for sf in self.sfs:
            sf.remove()


# ============================================================
# ADDITIVE REVISION: CADPNetPlusPlus
# Original CADPNet and every earlier model remain unchanged.
# ============================================================
class CADPNetPlusPlus(CADPNet):
    """Configurable CADP-Net experiments with original output dictionary.

    A: disagreement-guided Gaussian scale (loss is computed by notebook).
    B: cross-class correlated Gaussian sampling, marginal scales preserved.
    C: Gaussian scale channels added to each annotator's ASPE input.
    D: optional nesting penalty (computed by notebook).
    """
    def __init__(self, *args, use_calibration=False, use_correlated_sampling=False,
                 use_sigma_aspe=False, use_nesting_loss=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_calibration = bool(use_calibration)
        self.use_correlated_sampling = bool(use_correlated_sampling)
        self.use_sigma_aspe = bool(use_sigma_aspe)
        self.use_nesting_loss = bool(use_nesting_loss)
        if self.use_correlated_sampling and self.num_classes > 1:
            # Identity correlation at initialization. Cholesky-like lower triangular
            # factor is row-normalized, preserving each marginal variance.
            self.correlation_raw = nn.Parameter(torch.eye(self.num_classes))
        if self.use_sigma_aspe:
            # Replace only the new model's ASPE branches; old CADPNet is untouched.
            self.aspe = nn.ModuleList([
                CADP_ASPE_Scale(num_classes=self.num_classes, width=kwargs.get('aspe_width', 32))
                for _ in range(self.rater_num)
            ])

    def correlation_factor(self):
        if not self.use_correlated_sampling or self.num_classes < 2:
            return None
        lower = torch.tril(self.correlation_raw)
        # Positive diagonal avoids sign ambiguity and singular row normalization.
        diag = torch.diagonal(lower)
        lower = lower - torch.diag_embed(diag) + torch.diag_embed(F.softplus(diag) + 1e-4)
        return lower / lower.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def forward(self, image, training=True, return_dict=False):
        feat = self._features(image)
        if self.distribution_mode == 'shared':
            mu0 = self.shared_mu_head(feat)
            sg0 = torch.abs(self.shared_sigma_head(feat)) + self.sigma_eps
            mu = mu0.repeat(1, self.num_classes, 1, 1)
            sigma = sg0.repeat(1, self.num_classes, 1, 1)
        else:
            mu = torch.cat([h(feat) for h in self.class_mu_heads], dim=1)
            sigma = torch.cat([torch.abs(h(feat)) + self.sigma_eps for h in self.class_sigma_heads], dim=1)
        factor = self.correlation_factor()
        if self.distribution_mode == 'deterministic':
            meta_logits = mu
        elif factor is not None:
            noise = torch.randn_like(mu)
            correlated_noise = torch.einsum('ij,bjhw->bihw', factor, noise)
            meta_logits = mu + sigma * correlated_noise
        else:
            dist = Normal(loc=mu, scale=sigma, validate_args=False)
            meta_logits = dist.rsample() if training else dist.sample()
        meta = torch.sigmoid(meta_logits)
        if self.use_sigma_aspe:
            annotator_logits = torch.stack([branch(image, meta, sigma) for branch in self.aspe], dim=0)
        else:
            annotator_logits = torch.stack([branch(image, meta) for branch in self.aspe], dim=0)
        out = {'mu': mu, 'sigma': sigma, 'meta_logits': meta_logits,
               'meta': meta, 'annotator_logits': annotator_logits}
        if factor is not None:
            out['correlation_matrix'] = factor @ factor.T
        if return_dict:
            return out
        return mu, sigma, meta_logits, annotator_logits


class CADP_ASPE_Scale(CADP_ASPE):
    """Same Y-shaped ASPE, with C extra scale-map channels in meta branch."""
    def __init__(self, num_classes=2, width=32):
        super().__init__(num_classes=num_classes, width=width)
        self.meta_encoder = _CADPFeatureEncoder(num_classes * 2, width)

    def forward(self, image, meta, sigma):
        return super().forward(image, torch.cat([meta, sigma], dim=1))
