import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from cross_modal_fusion import CrossModalFusion
model = CrossModalFusion().cuda()
x = torch.randn(49902, 1536).cuda()
ct = torch.randn(1, 768).cuda()
out = model(x, ct)
print('OK', out[0].shape)
