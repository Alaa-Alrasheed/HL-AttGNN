"""Run the HL-AttGNN revision experiments on a RunPod pod (or any GPU machine).

Same experiments as notebook 1, in priority order. Finished seeds are skipped, so
you can stop and restart at any time. Everything lives under /workspace/HL-AttGNN-revision.

  python run_plan.py --datasets Pubmed --groups MAIN ABLATION BASELINES
  python run_plan.py --datasets Photo Computers --groups MAIN BASELINES --seeds 0 1 2 3 4
  python run_plan.py --datasets Cora --groups CAPACITY   # hidden-size study, early stopping
  python run_plan.py --dry_run ...        # only print the job list
"""
import argparse, os, subprocess, sys, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)   # the revision/ folder
CITATION = ['Cora', 'Citeseer', 'Pubmed']
GROUPS = ['MAIN', 'ABLATION', 'BASELINES', 'SEAL', 'DECODER', 'SUPPLEMENTARY_85', 'DEPTH_SWEEP', 'GT_LONG', 'CAPACITY']


def jobs_for(ds, groups, seeds, res, common):
    S = ' '.join(map(str, seeds))
    out = []
    def add(extra, seeds=S, ratio='70_10_20', script='run.py'):
        out.append(f'{sys.executable} {script} --dataset {ds} {extra} --seeds {seeds} --ratio {ratio} --quiet --out_dir {res} {common}')
    if 'MAIN' in groups:
        add('--model Attn' + (' --save_model' if ds in CITATION else ''))
        add('--model MPNN'); add('--model GT'); add('--model HLGNN')
    if 'ABLATION' in groups:
        add('--model Attn --layers 0'); add('--model MPNN --layers 0'); add('--model GT --layers 0 --pe none'); add('--model MLP')
        add('--model Attn --readout last'); add('--model MPNN --readout last'); add('--model GT --readout last')
    if 'BASELINES' in groups:
        for m in ['random', 'feat_cos', 'CN', 'RA']:
            add(f'--model {m} --overwrite')
        for m in ['GCN', 'GAT', 'JKNet', 'DAGNN']:
            add(f'--model {m}')
    if 'SEAL' in groups and ds in CITATION:
        out.append(f'{sys.executable} seal.py --dataset {ds} --seeds {S} --out_dir {res} {common}')
    if 'DECODER' in groups:
        add('--model GT --decoder concat'); add('--model Attn --decoder concat')
    if 'SUPPLEMENTARY_85' in groups:
        for e in ['--model Attn', '--model HLGNN', '--model Attn --layers 0']:
            add(e, seeds='0 1 2 3 4', ratio='85_5_10')
    if 'GT_LONG' in groups and ds in CITATION:
        add('--model GT --epochs 1000')
    if 'CAPACITY' in groups:
        # Same early-stopping rule for every run: up to 1000 epochs, stop after 200 without a better validation score.
        ES = '--epochs 1000 --patience 200'
        for m in [8192, 1024, 256]:
            add(f'--model HLGNN --mlp_hidden {m} {ES}')
        for h in [256, 512, 1024]:
            add(f'--model Attn --hidden {h} --mlp_hidden {h} {ES}')
    if 'DEPTH_SWEEP' in groups:
        for m in ['Attn', 'MPNN', 'GT']:
            for k in range(0, 9):
                add(f'--model {m} --layers {k}' + (' --pe none' if (m == 'GT' and k == 0) else ''), seeds='0 1 2 3 4')
    return out


def zip_results(project):
    path = os.path.join(project, 'results_latest.zip')
    tmp = path + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for sub in ['results', 'summary']:
            root = os.path.join(project, sub)
            for dp, _, fs in os.walk(root):
                for f in fs:
                    if f.endswith('_model.pt'):
                        continue          # model weights are large; kept on the pod only
                    full = os.path.join(dp, f)
                    z.write(full, os.path.relpath(full, project))
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', default='/workspace/HL-AttGNN-revision')
    ap.add_argument('--datasets', nargs='+', default=CITATION)
    ap.add_argument('--groups', nargs='+', default=['MAIN', 'ABLATION', 'BASELINES'], choices=GROUPS)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args()
    for d in ['data', 'splits', 'results', 'summary']:
        os.makedirs(os.path.join(a.project, d), exist_ok=True)
    common = f"--split_dir {a.project}/splits --data_root {a.project}/data"
    res = f'{a.project}/results'
    jobs = [j for ds in a.datasets for j in jobs_for(ds, a.groups, a.seeds, res, common)]
    print(f'{len(jobs)} jobs', flush=True)
    if a.dry_run:
        print('\n'.join(jobs)); return
    os.chdir(CODE)
    t0 = time.time()
    for i, j in enumerate(jobs, 1):
        print(f'\n[{i}/{len(jobs)}] {time.strftime("%H:%M:%S")} $ {j}', flush=True)
        r = subprocess.run(j, shell=True)
        if r.returncode != 0:
            print(f'!! job failed with exit code {r.returncode}; continuing with the next one', flush=True)
        print(f'   results zip updated: {zip_results(a.project)}  (elapsed {(time.time() - t0) / 3600:.2f} h)', flush=True)
    print('\nALL DONE', flush=True)


if __name__ == '__main__':
    main()
