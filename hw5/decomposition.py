import copy

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from forecast import WindowDataset, set_seed


class TrendSeasonNet(nn.Module):
    """Общая сеть с линейным базисом тренда и недельным базисом сезонности."""

    def __init__(self, context, horizon, season, level_days, hidden_size):
        super().__init__()
        assert context % season == 0 and horizon % season == 0
        assert 0 < level_days <= context
        self.season = season
        self.horizon = horizon
        self.level_days = level_days
        weeks = context // season
        self.trend_head = nn.Sequential(nn.Linear(weeks, hidden_size), nn.ReLU(),
                                        nn.Linear(hidden_size, 2))
        self.season_head = nn.Sequential(nn.Linear(context, hidden_size), nn.ReLU(),
                                         nn.Linear(hidden_size, season))
        self.register_buffer('time', torch.arange(1, horizon + 1).float() / horizon)

    def components(self, history):
        # История уже поделена на train-scale товара.
        x = history[..., 0]
        level = x[:, -self.level_days:].mean(1, keepdim=True)
        weeks = x.reshape(len(x), -1, self.season)
        weekly_mean = weeks.mean(-1)
        coeff = self.trend_head(weekly_mean - level)
        trend = coeff[:, :1] + coeff[:, 1:] * self.time
        # Убираем средний уровень каждой недели перед сезонной головой.
        residual = (weeks - weekly_mean.unsqueeze(-1)).flatten(1)
        pattern = self.season_head(residual)
        pattern = pattern - pattern.mean(1, keepdim=True)
        seasonal = pattern.repeat(1, self.horizon // self.season)
        return level.expand_as(trend), trend, seasonal

    def forward(self, history):
        level, trend, seasonal = self.components(history)
        return level + trend + seasonal


def postprocess(pred):
    return pred.clamp_min(0).round()


@torch.no_grad()
def validation_mae(model, loader, device):
    model.eval()
    error, count = 0., 0
    for x, _, target, scale in loader:
        x, target, scale = x.to(device), target.to(device), scale.to(device)
        s = scale[:, None]
        pred = postprocess(model(x) * s)
        # Целевой спрос целочисленный; убираем погрешность обратного scaling.
        actual = (target * s).round()
        error += (pred - actual).abs().sum().item()
        count += actual.numel()
    return error / count


def fit_model(y, scale, calendar, train_end, val_origins, cfg, model_cfg, device):
    set_seed(cfg['seed'])
    c, h = cfg['context'], cfg['horizon']
    train_origins = np.arange(c, train_end - h + 1, cfg['train_stride'])
    train = WindowDataset(y, scale, calendar, train_origins, c, h)
    val = WindowDataset(y, scale, calendar, val_origins, c, h)
    sampler = RandomSampler(train, replacement=False,
                            num_samples=min(len(train), model_cfg['samples_per_epoch']))
    loader = DataLoader(train, sampler=sampler, batch_size=model_cfg['batch_size'])
    val_loader = DataLoader(val, batch_size=model_cfg['batch_size'])
    model = TrendSeasonNet(c, h, cfg['season'], model_cfg['level_days'],
                           model_cfg['hidden_size']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=model_cfg['lr'])
    history = []
    best_loss, best_state, stale = float('inf'), None, 0
    for epoch in range(1, model_cfg['epochs'] + 1):
        model.train()
        total, count = 0., 0
        for x, _, target, _ in loader:
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            loss = nn.functional.l1_loss(model(x), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * target.numel()
            count += target.numel()
        v = validation_mae(model, val_loader, device)
        history.append({'epoch': epoch, 'train_loss': total/count, 'val_mae': v})
        print(f'Epoch {epoch:2d}: train MAE (scaled)={total/count:.4f}, val MAE={v:.4f}')
        if v < best_loss:
            best_loss, stale = v, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= model_cfg['patience']:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


@torch.no_grad()
def predict_components(model, y, scale, origin, cfg, model_cfg, device):
    model.eval()
    c = cfg['context']
    output = []
    for i in range(0, len(y), model_cfg['batch_size']):
        x = torch.from_numpy(y[i:i+model_cfg['batch_size'], origin-c:origin]).to(device)
        s = torch.from_numpy(scale[i:i+len(x), None]).to(device)
        history = (x / s).unsqueeze(-1)
        # Получаем итоговый прогноз через forward и независимо извлекаем компоненты.
        raw = model(history) * s
        level, trend, seasonal = [a * s for a in model.components(history)]
        pred = postprocess(raw)
        correction = pred - raw
        output.append(torch.stack([pred, level, trend, seasonal, correction, raw], -1)
                      .cpu().numpy())
    return np.concatenate(output)


def component_frame(panel, groups, origin, values, horizon):
    n = len(panel)
    assert values.shape == (n, horizon, 6)
    frame = pd.DataFrame({
        'StockCode': np.repeat(panel.index.to_numpy(), horizon),
        'group': np.repeat(groups.to_numpy(), horizon),
        'origin': panel.columns[origin],
        'date': np.tile(panel.columns[origin:origin+horizon], n),
        'lead': np.tile(np.arange(1, horizon+1), n),
        'actual': panel.iloc[:, origin:origin+horizon].to_numpy().ravel()
    })
    for j, name in enumerate(['prediction', 'level', 'trend', 'seasonal', 'correction', 'raw']):
        frame[name] = values[..., j].ravel()
    return frame


def error_summary(frame):
    return pd.Series({'MAE': frame['abs_error'].mean(),
                      'MASE': frame['scaled_error'].mean()})
