import torch
from torch import nn
from functools import partial
from torch.utils.checkpoint import checkpoint

from backbone.irse import IResNet


class SPPModule(nn.Module):
    def __init__(self, pool_mode='avg', sizes=(1, 2, 3, 6)):
        super().__init__()
        if pool_mode == 'avg':
            pool_layer = nn.AdaptiveAvgPool2d
        elif pool_mode == 'max':
            pool_layer = nn.AdaptiveMaxPool2d
        else:
            raise NotImplementedError

        self.pool_blocks = nn.ModuleList([
            nn.Sequential(pool_layer(size), nn.Flatten()) for size in sizes
        ])

    def forward(self, x):
        xs = [block(x) for block in self.pool_blocks]
        x = torch.cat(xs, dim=1)
        x = x.view(x.size(0), x.size(1), 1, 1)
        return x


class AttentionModule(nn.Module):
    def __init__(self, channels=512, reduction=16):
        super().__init__()
        kernel_size = 7
        pool_size = (1, 2, 3)
        self.avg_spp = SPPModule('avg', pool_size)
        self.max_spp = SPPModule('max', pool_size)
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, stride=1, padding=(kernel_size - 1) // 2, bias=False),
            nn.BatchNorm2d(1, eps=1e-5, momentum=0.01, affine=True),
            nn.Sigmoid()
        )

        pooled_channels = channels * int(sum([x ** 2 for x in pool_size]))
        self.channel = nn.Sequential(
            nn.Conv2d(pooled_channels, pooled_channels // reduction, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(pooled_channels // reduction, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels, eps=1e-5, momentum=0.01, affine=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel_input = self.avg_spp(x) + self.max_spp(x)
        channel_scale = self.channel(channel_input)

        spatial_input = torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)
        spatial_scale = self.spatial(spatial_input)

        x_age = (x * channel_scale + x * spatial_scale) * 0.5
        x_id = x - x_age
        return x_id, x_age


class ChromaticStructuralAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_branch = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=True),
            nn.PReLU(16),
            nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )
        self.shape_branch = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=True),
            nn.PReLU(16),
            nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )
        self.alpha = nn.Parameter(torch.tensor(1e-3, dtype=torch.float32))

    def forward(self, x):
        gray = torch.mean(x, dim=1, keepdim=True)
        delta = self.rgb_branch(x) + self.shape_branch(gray)
        return x + self.alpha * torch.tanh(delta)


class AIResNetPrimateLite(IResNet):
    def __init__(self, input_size, num_layers, mode='ir', use_grad_checkpoint=False, **kwargs):
        super().__init__(input_size, num_layers, mode)
        self.use_grad_checkpoint = use_grad_checkpoint
        self.csa = ChromaticStructuralAdapter()
        self.fsm = AttentionModule()
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(),
            nn.Flatten(),
            nn.Linear(512 * (input_size // 16) ** 2, 512),
            nn.BatchNorm1d(512)
        )
        self._initialize_weights()

    def _maybe_checkpoint(self, module, x):
        if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, x, return_age=False, return_shortcuts=False):
        x = self.csa(x)
        x_1 = self.input_layer(x)
        x_2 = self._maybe_checkpoint(self.block1, x_1)
        x_3 = self._maybe_checkpoint(self.block2, x_2)
        x_4 = self._maybe_checkpoint(self.block3, x_3)
        x_5 = self._maybe_checkpoint(self.block4, x_4)
        x_id, x_age = self.fsm(x_5)
        embedding = self.output_layer(x_id)
        if return_shortcuts:
            return x_1, x_2, x_3, x_4, x_5, x_id, x_age
        if return_age:
            return embedding, x_id, x_age
        return embedding


class AgeEstimationModule(nn.Module):
    def __init__(self, input_size, age_group, dist=False):
        super().__init__()
        out_neurons = 101
        self.age_output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Flatten(),
            nn.Linear(512 * (input_size // 16) ** 2, 512),
            nn.LeakyReLU(0.2, inplace=True) if dist else nn.ReLU(inplace=True),
            nn.Linear(512, out_neurons),
        )
        self.group_output_layer = nn.Linear(out_neurons, age_group)

    def forward(self, x_age):
        x_age = self.age_output_layer(x_age)
        x_group = self.group_output_layer(x_age)
        return x_age, x_group


backbone_dict_primate_lite = {
    'ir34': partial(AIResNetPrimateLite, num_layers=[3, 4, 6, 3], mode="ir"),
    'ir50': partial(AIResNetPrimateLite, num_layers=[3, 4, 14, 3], mode="ir"),
    'ir64': partial(AIResNetPrimateLite, num_layers=[3, 4, 10, 3], mode="ir"),
    'ir101': partial(AIResNetPrimateLite, num_layers=[3, 13, 30, 3], mode="ir"),
    'irse101': partial(AIResNetPrimateLite, num_layers=[3, 13, 30, 3], mode="ir_se")
}
