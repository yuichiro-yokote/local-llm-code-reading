"""EOT (Expectation over Transformation) ラッパ。

確率的な防御に対する適応攻撃者を模す。
攻撃側のクエリはすべて victim 側の `forward()` を通るので，ここを k 回叩いて
集約するだけで SqA / HSJA 本体を触らずに EOT 攻撃者を構成できる。

会計の考え方:
  (A) 総クエリ数固定 … 予算 N に対し `--stop_iters=N/k`
  (B) 論理ステップ数固定 … `--stop_iters=N` のまま，実クエリは k 倍

`query_count` が実クエリ数（k 回分），`step_count` が論理ステップ数。
"""

import numpy as np

try:
    # 本番はコードベース共通の実装を使う（数値挙動を揃えるため）
    from utils import softmax
except ImportError:  # utils は cv2 に依存するため，単体テスト環境では落ちる
    def softmax(x, axis=1):
        x = x - x.max(axis=axis, keepdims=True)
        y = np.exp(x)
        return y / y.sum(axis=axis, keepdims=True)


class EOTModel:
    """Model を k 回叩いて集約する適応攻撃者側のラッパ。

    Parameters
    ----------
    model : attack.victim.Model
        ラップ対象。`forward` 以外の属性はすべて委譲する。
    k : int
        1 論理ステップあたりの反復回数。k=1 で素通し（集約なし）。
    mode : {'mean', 'vote'}
        'mean' … スコアベース攻撃（SqA）向け。k 回の出力を平均する。
        'vote' … 決定ベース攻撃（HSJA）向け。k 回のラベルを多数決し，
                 票数を logits 相当として返す。
    agg_target : {'logits', 'softmax'}
        mode='mean' のときに何を平均するか（未決着）。
        margin loss では `loss(mean(logits))` と `loss(mean(softmax))` は
        一致しないため，脅威モデル（攻撃者が観測できる出力）で決める。
        model 側が既に確率を返す場合（`do_softmax=True`）は 'logits' 指定でも
        確率の平均になる点に注意。
    """

    VALID_MODES = ('mean', 'vote')
    VALID_AGG_TARGETS = ('logits', 'softmax')

    def __init__(self, model, k=1, mode='mean', agg_target='logits'):
        if int(k) < 1:
            raise ValueError('eot_k must be >= 1, got %r' % (k,))
        if mode not in self.VALID_MODES:
            raise ValueError('eot_mode must be one of %s, got %r' % (self.VALID_MODES, mode))
        if agg_target not in self.VALID_AGG_TARGETS:
            raise ValueError(
                'eot_agg_target must be one of %s, got %r' % (self.VALID_AGG_TARGETS, agg_target))
        if mode == 'vote' and int(k) % 2 == 0:
            # 多数決は同数割れが起きるので奇数を強く推奨
            print('[EOT] warning: mode=vote with even k=%d; ties are broken by lowest class index' % int(k))

        self.model = model
        self.k = int(k)
        self.mode = mode
        self.agg_target = agg_target
        self.query_count = 0   # 実クエリ数（k 回分をカウント）
        self.step_count = 0    # 論理ステップ数
        # 多数決の同意率（vote 時のみ記録）: 勝ちラベルの得票率の履歴
        self.vote_agreement_sum = 0.0
        self.vote_agreement_n = 0

    def __getattr__(self, name):
        # 通常の属性探索が失敗したときだけ呼ばれる。
        # self.model 未設定時の無限再帰を避ける。
        if name == 'model':
            raise AttributeError(name)
        return getattr(self.model, name)

    def __call__(self, x):
        return self.forward(x)

    def reset_counts(self):
        self.query_count = 0
        self.step_count = 0
        self.vote_agreement_sum = 0.0
        self.vote_agreement_n = 0

    @property
    def vote_agreement_mean(self):
        if self.vote_agreement_n == 0:
            return float('nan')
        return self.vote_agreement_sum / self.vote_agreement_n

    def counts(self):
        return {
            'eot_k': self.k,
            'eot_mode': self.mode,
            'eot_agg_target': self.agg_target,
            'query_count': self.query_count,
            'step_count': self.step_count,
            # NaN は厳密には不正な JSON なので None にして出す
            'vote_agreement_mean': (None if self.vote_agreement_n == 0
                                    else self.vote_agreement_mean),
        }

    def forward(self, x):
        n = x.shape[0] if hasattr(x, 'shape') else len(x)

        if self.k == 1:
            out = self.model.forward(x)
            self.query_count += n
            self.step_count += n
            return out

        outs = [self.model.forward(x) for _ in range(self.k)]
        self.query_count += self.k * n
        self.step_count += n

        if self.mode == 'mean':
            if self.agg_target == 'softmax' and not getattr(self.model, 'do_softmax', False):
                outs = [softmax(o) for o in outs]
            return np.mean(outs, axis=0)

        # 'vote': ラベル多数決。票数を logits 相当として返す。
        preds = np.stack([np.asarray(o).argmax(1) for o in outs], axis=0)   # [k, B]
        n_cls = np.asarray(outs[0]).shape[1]
        counts = np.zeros((n, n_cls), dtype=np.float32)
        for b in range(n):
            counts[b] = np.bincount(preds[:, b], minlength=n_cls)
        self.vote_agreement_sum += float((counts.max(axis=1) / self.k).sum())
        self.vote_agreement_n += n
        return counts
