import torch.nn as nn


class SimpleMLP(nn.Module):
    def __init__(
        self,
        in_features=34,
        num_classes=3,
        hidden_dims=(128, 64),
        dropouts=(0.25, 0.25),
        feature_dropout=0.10,
    ):
        super().__init__()
        layers = [nn.Dropout(feature_dropout)] if feature_dropout > 0 else []

        prev_dim = in_features
        for h_dim, drop_p in zip(hidden_dims, dropouts):
            layers += [
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(drop_p),
            ]
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


small_mlp = SimpleMLP(hidden_dims=(64, 32), dropouts=(0.20, 0.20))
medium_mlp = SimpleMLP(hidden_dims=(128, 64), dropouts=(0.25, 0.25))
deep_mlp = SimpleMLP(hidden_dims=(256, 128, 64), dropouts=(0.35, 0.30, 0.25))
