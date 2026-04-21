import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ChannelMultiScaleModule(nn.Module):
    def __init__(self, in_channels, reduction_channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, reduction_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction_channels, in_channels, 1),
        )
        self.scale_weights = nn.Parameter(torch.ones(2) / 2)

    def forward(self, x):
        weights = F.softmax(self.scale_weights, dim=0)
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = weights[0] * avg_out + weights[1] * max_out
        return torch.sigmoid(out)


class MultiScaleSpatialAttention(nn.Module):
    def __init__(self, kernel_sizes):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2) for kernel_size in kernel_sizes]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(len(kernel_sizes), 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        multi_scale = [conv(spatial) for conv in self.convs]
        return self.fuse(torch.cat(multi_scale, dim=1))


class FeatureInteractionModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(inplace=True),
        )
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        channel_out = self.channel_conv(x)
        spatial_out = self.spatial_conv(x)
        return x + channel_out + spatial_out


class ImprovedCBAM(nn.Module):
    def __init__(self, in_channels, reduction_factor=16):
        super().__init__()
        reduction_channels = max(8, in_channels // reduction_factor)
        self.channel_msf = ChannelMultiScaleModule(in_channels, reduction_channels)
        self.spatial_gate = MultiScaleSpatialAttention(kernel_sizes=[3, 5, 7])
        self.feature_interaction = FeatureInteractionModule(in_channels)

    def forward(self, x):
        channel_att = self.channel_msf(x)
        x = x * channel_att + x
        spatial_att = self.spatial_gate(x)
        x = x * spatial_att
        return self.feature_interaction(x)


class MultiBranchFeatureOptimizationModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels // 4, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.BatchNorm2d(in_channels // 4),
                    nn.ReLU(inplace=True),
                )
                for kernel_size in [3, 5, 7, 9]
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        branch_outs = [branch(x) for branch in self.branches]
        return self.fusion(torch.cat(branch_outs, dim=1))


class RefinementModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels // 4, 3, padding=rate, dilation=rate),
                    nn.BatchNorm2d(in_channels // 4),
                    nn.ReLU(inplace=True),
                )
                for rate in [1, 2, 4, 8]
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        branch_outs = [branch(x) for branch in self.branches]
        concat = torch.cat(branch_outs, dim=1)
        out = self.fusion(concat)
        return out + x


class EnhancedDecoder(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.cbam = ImprovedCBAM(in_channels)
        self.feature_extraction = MultiBranchFeatureOptimizationModule(in_channels)
        self.ppm_scales = [1, 2, 3, 6]
        self.ppm_modules = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    nn.Conv2d(in_channels, in_channels // 4, 1),
                    nn.BatchNorm2d(in_channels // 4),
                    nn.ReLU(inplace=True),
                )
                for scale in self.ppm_scales
            ]
        )
        self.refinement = RefinementModule(in_channels)
        self.classifier = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_classes, 1),
        )

    def forward(self, x):
        x = self.cbam(x)
        feat = self.feature_extraction(x)

        ppm_outs = []
        for ppm in self.ppm_modules:
            ppm_out = ppm(feat)
            if ppm_out.shape[2:] != feat.shape[2:]:
                ppm_out = F.interpolate(ppm_out, size=feat.shape[2:], mode="bilinear", align_corners=True)
            ppm_outs.append(ppm_out)

        refined = self.refinement(feat)
        ppm_concat = torch.cat(ppm_outs, dim=1)
        output = self.classifier(torch.cat([ppm_concat, refined], dim=1))
        return F.interpolate(output, size=(224, 224), mode="bilinear", align_corners=False)


class ImprovedSEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        reduced_channels = max(channel // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channel, bias=False),
        )
        self.weight = nn.Parameter(torch.FloatTensor([0.5, 0.5]))
        self.channel_interaction = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.gating = nn.Sequential(
            nn.Linear(channel, channel),
            nn.Sigmoid(),
        )

    def forward(self, x):
        batch_size, channels, _, _ = x.size()
        avg_out = self.avg_pool(x).view(batch_size, channels)
        max_out = self.max_pool(x).view(batch_size, channels)
        weights = F.softmax(self.weight, dim=0)
        pooled = weights[0] * avg_out + weights[1] * max_out
        channel_att = self.fc(pooled)
        channel_map = channel_att.view(batch_size, 1, channels, 1)
        channel_map = self.channel_interaction(channel_map)
        channel_map = channel_map.view(batch_size, channels)
        gates = self.gating(channel_map)
        y = (channel_att * gates).view(batch_size, channels, 1, 1)
        return x * y.expand_as(x) + x


class MultiScaleFeatureFusion(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for in_channels in in_channels_list
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * len(in_channels_list), out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features):
        aligned_features = []
        target_size = features[0].shape[2:]

        for feature, conv in zip(features, self.convs):
            feature = conv(feature)
            if feature.shape[2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=True)
            aligned_features.append(feature)

        fused = torch.cat(aligned_features, dim=1)
        return self.fusion(fused)


class NonLocalAttentionModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        query = self.query_conv(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        key = self.key_conv(x).view(batch_size, -1, height * width)
        value = self.value_conv(x).view(batch_size, -1, height * width)
        attention = torch.bmm(query, key)
        attention = F.softmax(attention, dim=-1)
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)
        return self.gamma * out + x


class CFRM(nn.Module):
    def __init__(self, in_channels, out_channels=512):
        super().__init__()
        self.context_modeling = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.object_query = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, 1, 1),
            nn.Sigmoid(),
        )
        self.transform = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        context = self.context_modeling(x)
        query = self.object_query(x)
        concat_features = torch.cat([context, query], dim=1)
        attention_map = self.attention(concat_features)
        transformed = self.transform(x)
        return transformed * attention_map + transformed


class MOCANet(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        self.encoder = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
        )
        encoder_channels = [128, 256, 512, 1024]
        self.feature_fusion = MultiScaleFeatureFusion(
            in_channels_list=encoder_channels,
            out_channels=512,
        )
        self.se_attention = ImprovedSEBlock(512)
        self.object_context = CFRM(512)
        self.non_local = NonLocalAttentionModule(512)
        self.decoder = EnhancedDecoder(in_channels=512, num_classes=num_classes)

    def forward(self, x):
        features = self.encoder(x)
        features = [feature.permute(0, 3, 1, 2) for feature in features]
        fused_features = self.feature_fusion(features)
        enhanced_features = self.se_attention(fused_features)
        context_features = self.object_context(enhanced_features)
        non_local_features = self.non_local(context_features)
        return self.decoder(non_local_features)
