# What this script makes: GPU L2 logistic regression with standardization (sklearn-compatible). Used in the paper: all probe and baseline AUCs.
"""
step49 사다리4 — GPU 기반 L2 로지스틱회귀(StandardScaler 포함), sklearn과 동일한 인터페이스.
LBFGS(strong_wolfe) 풀배치 최적화. class_weight="balanced" 지원(가중 BCE).
전부 GPU 텐서 연산이라 CPU sklearn 대비 대규모(n>>1000, d=4096) 문제에서 수십 배 빠름.
"""
import numpy as np
import torch


class GPULogisticRegression:
    def __init__(self, C=1.0, class_weight="balanced", max_iter=2000, tol=1e-4, device="cuda"):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol
        self.device = device
        self.n_iter_ = [0]
        self.converged_ = False

    def fit(self, X, y):
        device = self.device
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        yt = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
        n, d = Xt.shape

        self.mean_ = Xt.mean(dim=0, keepdim=True)
        self.std_ = Xt.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-8)
        Xs = (Xt - self.mean_) / self.std_

        if self.class_weight == "balanced":
            n_pos = yt.sum(); n_neg = n - n_pos
            w_pos = n / (2 * n_pos.clamp_min(1)); w_neg = n / (2 * n_neg.clamp_min(1))
            sw = torch.where(yt == 1, w_pos, w_neg)
        else:
            sw = torch.ones_like(yt)
        sw_sum = sw.sum()

        w = torch.zeros(d, device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=self.max_iter, tolerance_grad=self.tol,
                                 tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = Xs @ w + b
            bce = torch.nn.functional.binary_cross_entropy_with_logits(z, yt, weight=sw, reduction="sum") / sw_sum
            reg = 0.5 * (w @ w) / (self.C * n)
            loss = bce + reg
            loss.backward()
            return loss

        loss_before = closure().item()
        opt.step(closure)
        loss_after = closure().item()
        state = opt.state[w]
        self.n_iter_ = [state.get("n_iter", self.max_iter)]
        self.converged_ = abs(loss_before - loss_after) < 1e-6 or self.n_iter_[0] < self.max_iter
        self.w_, self.b_ = w.detach(), b.detach()
        return self

    def predict_proba(self, X):
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=self.device)
        Xs = (Xt - self.mean_) / self.std_
        z = Xs @ self.w_ + self.b_
        p1 = torch.sigmoid(z).cpu().numpy()
        return np.stack([1 - p1, p1], axis=1)
