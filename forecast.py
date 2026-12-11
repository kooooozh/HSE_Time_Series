import copy
import random
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, RandomSampler


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path='data/Online Retail.xlsx'):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        archive = path.parent / 'online_retail.zip'
        url = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
        urlretrieve(url, archive)
        with ZipFile(archive) as z:
            name = next(n for n in z.namelist() if n.lower().endswith('.xlsx'))
            path.write_bytes(z.read(name))
        archive.unlink()
    return pd.read_excel(path, dtype={'StockCode': str, 'InvoiceNo': str})


def make_panel(raw):
    df = raw.dropna(subset=['InvoiceNo', 'StockCode', 'InvoiceDate', 'Quantity', 'UnitPrice']).copy()
    df['StockCode'] = df['StockCode'].astype(str).str.strip().str.upper()
    df['date'] = pd.to_datetime(df['InvoiceDate']).dt.normalize()
    # Исключаем последний календарный день, который может быть неполным
    end = df['date'].max() - pd.Timedelta(days=1)
    start = df['date'].min()
    df = df.loc[
        ~df['InvoiceNo'].astype(str).str.upper().str.startswith('C')
        & (df['Quantity'] > 0) & (df['UnitPrice'] > 0)
        & df['StockCode'].str.fullmatch(r'\d{5}[A-Z]*', na=False)
        & (df['date'] <= end)
    ]
    dates = pd.date_range(start, end, freq='D')
    panel = (df.groupby(['StockCode', 'date'])['Quantity'].sum().unstack(fill_value=0)
             .reindex(columns=dates, fill_value=0).astype('float32').sort_index())
    return panel, df


def split_panel(panel, cfg):
    h = cfg['horizon']
    n = panel.shape[1]
    test_start = n - cfg['test_origins'] * h
    val_start = test_start - cfg['val_origins'] * h
    assert val_start >= cfg['context'] + h
    train = panel.iloc[:, :val_start]
    keep = (train > 0).sum(axis=1) >= cfg['min_active_days']
    panel = panel.loc[keep].copy()
    if panel.empty:
        raise ValueError('Нет товаров, удовлетворяющих фильтру train')
    train = panel.iloc[:, :val_start]
    zero_share = (train == 0).mean(axis=1)
    a, b = cfg['zero_share_boundaries']
    groups = pd.Series(np.where(zero_share < a, 'Регулярные',
                       np.where(zero_share < b, 'Средние', 'Разреженные')), index=panel.index)
    scale = np.maximum(train.mean(axis=1).to_numpy(dtype=np.float32), 1.)
    val_origins = list(range(val_start, test_start, h))
    test_origins = list(range(test_start, n, h))
    return panel, groups, zero_share, scale, val_start, test_start, val_origins, test_origins


def seasonal_point(y, origin, horizon, season):
    return y[:, origin-season:origin][:, np.arange(horizon) % season]


def baseline_residual_quantiles(y, train_end, cfg):
    h, s = cfg['horizon'], cfg['season']
    # Для каждого горизонта ошибки рассчитываются только внутри train
    origins = np.arange(cfg['context'], train_end - h + 1)
    if not len(origins):
        raise ValueError('Слишком короткий train')
    result = []
    for lead in range(h):
        actual = y[:, origins + lead]
        naive = y[:, origins - s + lead % s]
        q = np.quantile(actual - naive, cfg['quantiles'], axis=1).T
        result.append(q)
    return np.stack(result, axis=1).astype(np.float32)


def predict_baseline(y, origin, residual_q, cfg):
    point = seasonal_point(y, origin, cfg['horizon'], cfg['season'])
    return np.rint(np.maximum(point[..., None] + residual_q, 0.))


def calendar_features(dates):
    # Циклическое кодирование дня недели, известного заранее
    angle = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    return np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)


class WindowDataset(Dataset):
    def __init__(self, y, scale, calendar, origins, context, horizon):
        self.y = y
        self.scale = scale
        self.calendar = calendar
        self.origins = np.asarray(origins)
        self.context = context
        self.horizon = horizon

    def __len__(self):
        return len(self.y) * len(self.origins)

    def __getitem__(self, idx):
        i, j = divmod(int(idx), len(self.origins))
        o = self.origins[j]
        x = self.y[i, o-self.context:o] / self.scale[i]
        history = np.column_stack((x, self.calendar[o-self.context:o]))
        future = self.calendar[o:o+self.horizon]
        target = self.y[i, o:o+self.horizon] / self.scale[i]
        return history, future, target, self.scale[i]


class QuantileGRU(nn.Module):
    def __init__(self, hidden_size, horizon):
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(3, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size + horizon * 2, hidden_size),
                                  nn.ReLU(), nn.Linear(hidden_size, horizon * 3))

    def forward(self, history, future):
        _, hidden = self.gru(history)
        features = torch.cat([hidden[-1], future.flatten(1)], dim=1)
        raw = self.head(features).reshape(-1, self.horizon, 3)
        # Упорядоченные квантили, нижний может быть отрицательным при обучении
        gaps = nn.functional.softplus(raw[..., 1:])
        return raw[..., :1] + torch.cat([torch.zeros_like(raw[..., :1]), gaps.cumsum(-1)], dim=-1)


def pinball(pred, target, quantiles):
    error = target.unsqueeze(-1) - pred
    return torch.maximum(quantiles * error, (quantiles - 1) * error)


@torch.no_grad()
def validation_loss(model, loader, q, device):
    model.eval()
    total, count = 0., 0
    for x, f, target, scale in loader:
        x, f, target, scale = [a.to(device) for a in (x, f, target, scale)]
        s = scale[:, None, None]
        pred = (model(x, f) * s).clamp_min(0).round() / s
        loss = pinball(pred, target, q) * s
        total += loss.sum().item()
        count += loss.numel()
    return total / count


def fit_models(y, scale, calendar, train_end, val_origins, cfg, device):
    c, h = cfg['context'], cfg['horizon']
    origins = np.arange(c, train_end - h + 1, cfg['train_stride'])
    train = WindowDataset(y, scale, calendar, origins, c, h)
    val = WindowDataset(y, scale, calendar, val_origins, c, h)
    val_loader = DataLoader(val, batch_size=cfg['batch_size'], shuffle=False)
    q = torch.tensor(cfg['quantiles'], device=device)
    records, best_model, best_loss, best_params = [], None, float('inf'), None
    for candidate_id, params in enumerate(cfg['candidates']):
        set_seed(cfg['seed'])
        sampler = RandomSampler(train, replacement=False,
                                num_samples=min(len(train), cfg['samples_per_epoch']))
        loader = DataLoader(train, batch_size=cfg['batch_size'], sampler=sampler)
        model = QuantileGRU(params['hidden_size'], h).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
        local_best, stale, state = float('inf'), 0, None
        for epoch in range(1, cfg['epochs'] + 1):
            model.train()
            total, count = 0., 0
            for x, f, target, _ in loader:
                x, f, target = [a.to(device) for a in (x, f, target)]
                optimizer.zero_grad()
                loss = pinball(model(x, f), target, q).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total += loss.item() * len(x)
                count += len(x)
            v = validation_loss(model, val_loader, q, device)
            records.append(dict(candidate=candidate_id, hidden_size=params['hidden_size'],
                                lr=params['lr'], epoch=epoch, train_loss=total/count, val_loss=v))
            print(f"GRU {params['hidden_size']} | epoch {epoch}: train={total/count:.4f}, val={v:.4f}")
            if v < local_best:
                local_best, stale = v, 0
                state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= cfg['patience']:
                    break
        if local_best < best_loss:
            model.load_state_dict(state)
            best_loss, best_model, best_params = local_best, model, params.copy()
    return best_model, pd.DataFrame(records), best_params


@torch.no_grad()
def predict_gru(model, y, scale, calendar, origin, cfg, device):
    model.eval()
    # На инференсе используем только историю и будущие календарные признаки
    c, h = cfg['context'], cfg['horizon']
    history = y[:, origin-c:origin] / scale[:, None]
    dow = np.broadcast_to(calendar[origin-c:origin], (len(y), c, 2))
    history = np.concatenate([history[..., None], dow], axis=-1)
    future = calendar[origin:origin+h]
    predictions = []
    for i in range(0, len(y), cfg['batch_size']):
        x = torch.from_numpy(history[i:i+cfg['batch_size']]).to(device)
        f = torch.from_numpy(future.copy()).to(device).unsqueeze(0).expand(len(x), -1, -1)
        pred = model(x, f).cpu().numpy()
        predictions.append(np.rint(np.maximum(pred * scale[i:i+len(x), None, None], 0.)))
    return np.concatenate(predictions)


def forecast_frame(panel, groups, origin, pred, name, horizon):
    n = len(panel)
    assert pred.shape == (n, horizon, 3)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    assert (np.diff(pred, axis=-1) >= -1e-6).all()
    return pd.DataFrame({
        'model': name, 'StockCode': np.repeat(panel.index.to_numpy(), horizon),
        'group': np.repeat(groups.to_numpy(), horizon),
        'origin': panel.columns[origin], 'date': np.tile(panel.columns[origin:origin+horizon], n),
        'lead': np.tile(np.arange(1, horizon+1), n),
        'actual': panel.iloc[:, origin:origin+horizon].to_numpy().ravel(),
        'P10': pred[..., 0].ravel(), 'P50': pred[..., 1].ravel(), 'P90': pred[..., 2].ravel()
    })


def evaluate(df):
    y = df['actual'].to_numpy()
    p = df[['P10', 'P50', 'P90']].to_numpy()
    err = y[:, None] - p
    q = np.array([.1, .5, .9])
    loss = np.maximum(q * err, (q-1) * err).mean(axis=0)
    return pd.Series({'MAE': np.abs(err[:, 1]).mean(), 'Pinball P10': loss[0],
                      'Pinball P50': loss[1], 'Pinball P90': loss[2],
                      'Coverage': ((y >= p[:, 0]) & (y <= p[:, 2])).mean(),
                      'Width': (p[:, 2] - p[:, 0]).mean()})


def metric_table(predictions):
    rows = []
    for model, df in predictions.groupby('model', sort=False):
        rows.append({'model': model, 'group': 'Все товары', **evaluate(df).to_dict()})
        for group, part in df.groupby('group', sort=False):
            rows.append({'model': model, 'group': group, **evaluate(part).to_dict()})
    return pd.DataFrame(rows).set_index(['group', 'model']).sort_index()
