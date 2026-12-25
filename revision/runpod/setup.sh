#!/bin/bash
# One-time setup on a GPU machine (e.g. RunPod). Lives in revision/runpod/.
set -e
cd "$(dirname "$0")"
echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== Installing packages"
pip install -q torch_geometric scikit-learn pandas scipy matplotlib
python -c "import torch, torch_geometric; print('PyTorch', torch.__version__, '| PyG', torch_geometric.__version__, '| CUDA', torch.cuda.is_available())"
P=/workspace/HL-AttGNN-revision
mkdir -p $P/data $P/splits $P/results $P/summary
# Bring in the splits and results from Google Drive, if you uploaded them as drive_export.zip
if [ -f /workspace/drive_export.zip ]; then
  echo "== Unpacking drive_export.zip into $P"
  python - <<'PY'
import zipfile, os
z = zipfile.ZipFile('/workspace/drive_export.zip'); P = '/workspace/HL-AttGNN-revision'
names = z.namelist()
# accept either "HL-AttGNN-revision/splits/..." or "splits/..."
for n in names:
    rel = n.split('HL-AttGNN-revision/', 1)[-1]
    if not rel or rel.endswith('/') or not (rel.startswith('splits/') or rel.startswith('results/')):
        continue
    dst = os.path.join(P, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    with z.open(n) as s, open(dst, 'wb') as d: d.write(s.read())
print('splits files:', sum(len(f) for _, _, f in os.walk(P + '/splits')),
      '| finished seeds:', sum(1 for dp, _, fs in os.walk(P + '/results') for f in fs if f.endswith('.json')))
PY
else
  echo "!! /workspace/drive_export.zip not found: new splits will be created (results would not match the Colab runs)"
fi
echo "== Self-test (1-epoch GCN on Cora)"
cd ..
python -c "import splits; splits.check_split(splits.get_split('Cora','70_10_20',0,'$P/splits','$P/data')); print('split check OK')"
python run.py --dataset Cora --model GCN --seeds 0 --epochs 1 --quiet --out_dir /tmp/selftest --split_dir $P/splits --data_root $P/data
echo "== Setup finished. Start runs with:  tmux new -s runs   then   python run_plan.py ..."
