import json
import numpy as np


def simple_split():
    tr_ev = {}
    ratio = 0.9

    tr_ev[f'split_{ratio}'] = {'train':[], 'test':[]}
    for p in range(1,9):
        with open(f'data/p{p}/json_files/2_sessions.json') as f:
            s = json.load(f)
            num_train_context = int(0.9*len(s.keys()))
            for i, c in enumerate(s.keys()):
                if i < num_train_context:
                    for ses in s[c]:
                        tr_ev[f'split_{ratio}']['train'].append((p,c,ses))
                else:
                    for ses in s[c]:
                        tr_ev[f'split_{ratio}']['test'].append((p,c,ses))


    for p in range(1,9):
        tr_ev[f'split_test{p}'] = {'train':[], 'test':[]}
        with open(f'data/p{p}/json_files/2_sessions.json') as f:
            s = json.load(f)
            for i, c in enumerate(s.keys()):
                for ses in s[c]:
                    tr_ev[f'split_test{p}']['test'].append((p,c,ses))
        for p_train in range(1,9):
            if p != p_train:
                with open(f'data/p{p_train}/json_files/2_sessions.json') as f:
                    s = json.load(f)
                    for i, c in enumerate(s.keys()):
                        for ses in s[c]:
                            tr_ev[f'split_test{p}']['train'].append((p_train,c,ses))

    with open('train_test_split.json', 'wt') as fout:
        json.dump(tr_ev, fout,indent=2)


def label_conditioned_split():
    tr_ev = {}

    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    from dataloader.dataloader import SessionDataset_KWA

    id_tuple_all = []
    for p in range(1,9):
        with open(f'data/p{p}/json_files/2_sessions.json') as f:
            s = json.load(f)
            for c in s.keys():
                for ses in s[c]:
                    id_tuple_all.append((p,c,ses))

    # 一時的にデータセットを作って、ラベルを抽出
    temp_dataset = SessionDataset_KWA(id_tuple_all, filter_incontext=False)

    # ラベルベクトルの行列を構成（shape: N, 12）
    y_all = np.stack([temp_dataset.get_flags(t) for t in id_tuple_all])
    X_dummy = np.arange(len(y_all))  # 特徴ベースでなくインデックス用

    mskf = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    tr_ev = {}
    for fold_idx, (train_idx, val_idx) in enumerate(mskf.split(X_dummy, y_all)):
        fold_name = f'fold{fold_idx + 1}'

        train_ids = [id_tuple_all[i] for i in train_idx]
        test_ids = [id_tuple_all[i] for i in val_idx]

        tr_ev[fold_name] = {
            'train': train_ids,
            'test': test_ids
        }


    with open('train_test_split.json', 'wt') as fout:
        json.dump(tr_ev, fout,indent=2)


#simple_split()
label_conditioned_split()

