# タスクの種類

1. 各イベントが現在の作業コンテキストに属するかの分類（In-context prediction）
2. セッションがどのような作業（情報検索、学習、管理業務など）であるかの分類（KWA label prediction）
3. 現時点までの作業履歴から、知識エンティティのユーザーの関心との関連度（Relevant Entity estimation）
4. 次にアクセスすべきドメイン（例：Web検索、メール、社内ツールなど）の予測（Domain Prediction）
5. 次に調べそうなevent（title）の予測（event Prediction）
6. 次に使用するアプリケーション（ツール）の予測（application Prediction）

# datasetの整備

- datasetをダウンロードする
  - https://purl.org/RLKWiC
- label dataをダウンロードする
  - https://purl.org/entity-recommendation-on-rlkwic

それらをdata/p1...p8とdata/labelに以下のように配置する
```
data
├── p1/
│   ├── contexts.csv
│   ├── sessions.csv
├── p2/
│   
└── label/
    ├── Recommendations.csv
    └── Scores.csv
```

1. ラベルファイルを変換
  - `comb_order_recom.py`
  - output: recommendations_ordered.json
2. csvをjson fileに変換
  - `make_data.sh`
  - outout: json_files
3. メタデータを生成
  - `make_metadata.py`


# 実験の実行

- タスク1,2
`python run_classification_task.py`
- タスク3
`python run_score_dbpedia.py`
- タスク4~6
`bash run_seq_recom.py`


