import os

# 1. Patch sam2_base.py
base_path = r'C:\Users\mahab\AppData\Roaming\Python\Python313\site-packages\sam2\modeling\sam2_base.py'
with open(base_path, 'r', encoding='utf-8') as f:
    content = f.read()

old_code = 'feats = prev["maskmem_features"].to(device, non_blocking=True)'
new_code = 'feats = prev["maskmem_features"].to(device=device, dtype=current_vision_feats[-1].dtype, non_blocking=True)'

if old_code in content:
    content = content.replace(old_code, new_code)
    with open(base_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print('✅ sam2_base.py patched successfully.')
else:
    print('sam2_base.py already patched or pattern not found.')

# 2. Patch sam2_video_predictor.py
pred_path = r'C:\Users\mahab\AppData\Roaming\Python\Python313\site-packages\sam2\sam2_video_predictor.py'
with open(pred_path, 'r', encoding='utf-8') as f:
    pred_content = f.read()

target = 'maskmem_features = maskmem_features.to(torch.bfloat16)'
replacement = 'maskmem_features = maskmem_features.to(torch.bfloat16 if storage_device.type == "cuda" else torch.float32)'

if target in pred_content:
    pred_content = pred_content.replace(target, replacement)
    with open(pred_path, 'w', encoding='utf-8') as f:
        f.write(pred_content)
    print('✅ sam2_video_predictor.py patched successfully.')
else:
    print('sam2_video_predictor.py already patched or pattern not found.')
