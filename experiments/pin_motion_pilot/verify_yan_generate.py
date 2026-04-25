"""Verify our audit pipeline matches Yan's official generate.py byte-for-byte.

Strategy: copy the body of Yan's generate.py for iter=3 only and run.
If we get FID=6.710 (matching our audit), the "paper FID 8.4" claim
is the wrong reference. If we get FID=8.4, our audit pipeline has a
subtle discrepancy.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

YAN = Path(os.environ.get("YAN_REPO", str(Path.home() / "PIN_code/pose_generate")))
if not YAN.exists():
    YAN = Path("/Users/fans/code/PIN_code/pose_generate")
assert YAN.exists()

sys.path.insert(0, str(YAN))
os.chdir(YAN)
sys.modules.setdefault("cv2", types.ModuleType("cv2"))

import torch  # noqa: E402
import numpy as np  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

if not torch.cuda.is_available():
    def _noop(self, *a, **kw): return self
    torch.Tensor.cuda = _noop
    torch.nn.Module.cuda = _noop

from train import OpticalConvNetwork  # noqa: E402
from train_classification import Network  # noqa: E402
from dataset_for_classification import Pose_one_action  # noqa: E402
from metrics.kid import calculate_kid  # noqa: E402
from metrics.fid import calculate_fid  # noqa: E402
from metrics.diversity import calculate_diversity  # noqa: E402

# === BEGIN VERBATIM COPY of Yan's generate.py main block (iter=3 only) ===

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
action_num = 1
iter_ = 3

model = OpticalConvNetwork(6)
model.load_state_dict(torch.load(
    "./logs/ckpt_action" + str(action_num) + "/99.pt", map_location="cpu"
))
model.to(device)
model.eval()

length = 200
frames = 8

Train = Pose_one_action(action_num=action_num)

seed = 10835
torch.random.manual_seed(seed)
torch.cuda.manual_seed(seed)  # NOTE: Yan calls this; our audit script does NOT
np.random.seed(seed)

if action_num < 10:
    seq = np.load("./data/processed/a0" + str(action_num) + "_s10_e01_skeleton3D.npy")
else:
    seq = np.load("./data/processed/a" + str(action_num) + "_s10_e01_skeleton3D.npy")

seq = np.repeat(seq, repeats=(length + frames) // seq.shape[0] + 1, axis=0)
seq = seq[: length + frames]

noise = 0.1 * np.random.randn(*seq.shape)
noise[: frames // 2] = 0
noise[-frames // 2:] = 0

seq = seq + noise
seq = torch.from_numpy(seq).to(device).double()

if iter_ != 0:
    with torch.no_grad():
        for _ in range(iter_):
            index = np.arange(frames // 2, length + frames // 2)
            np.random.shuffle(index)
            for j in range(length):
                input1 = seq[index[j] - frames // 2: index[j]].permute([1, 0, 2]).flatten(1)
                input2 = seq[index[j] + 1: index[j] + 1 + frames // 2].permute([1, 0, 2]).flatten(1)
                inp = torch.concat([input1, input2], -1).unsqueeze(0).float()
                out = model(inp)
                seq[index[j]] = out[0]

generated = seq[frames // 2: length + frames // 2].abs().double()

test_vec = []
for j in range(generated.shape[0] - 16 + 1):
    test_vec.append(generated[j: j + 16].permute([1, 0, 2]).flatten(1))
test_vec = torch.stack(test_vec, 0)

val_model = Network(20)
val_model.load_state_dict(torch.load("ckpt_classification/199.pt", map_location="cpu"))
val_model.to(device)

with torch.no_grad():
    out_vec = val_model.conv(test_vec)
    real_features = []
    data_loader = DataLoader(Train, batch_size=64)
    for data, label in data_loader:
        real_features.append(val_model.conv(data.double().cuda()))  # cuda is no-op
    real_features = torch.concat(real_features, 0)

real_features = real_features.repeat([10, 1])
kids = calculate_kid(real_features.cpu(), out_vec.cpu())

mu1 = out_vec.mean(0).cpu().numpy()
mu2 = real_features.mean(0).cpu().numpy()


def torch_cov(X):
    D = X.shape[0]
    mean = torch.mean(X, dim=0).unsqueeze(0)
    X = X - mean
    return 1 / (D - 1) * X.transpose(-1, -2) @ X


sigma1 = torch_cov(out_vec).cpu().numpy()
sigma2 = torch_cov(real_features).cpu().numpy()
fids = calculate_fid((mu1, sigma1), (mu2, sigma2))
diversities = calculate_diversity(out_vec)

kids = kids[0]
diversities = diversities.item()

# === END VERBATIM COPY ===

print(f"\n[verify-yan] action_num={action_num} iter={iter_} seed={seed}")
print(f"[verify-yan] FID  = {float(fids):.6f}")
print(f"[verify-yan] KID  = {float(kids):.6f}")
print(f"[verify-yan] DIV  = {diversities:.6f}")
print()
print(f"[compare] our audit (action=1 ckpt=99 iter=3 seed=10835): FID=6.710 KID=0.00165 DIV=3.960")
print(f"[compare] paper claim (per stage0a docstring):           FID≈8.4")
