# Titanic 生存予測（scikit-learn + Docker）

Kaggle の [Titanic コンペ](https://www.kaggle.com/competitions/titanic) を scikit-learn で解き、学習から予測までを Docker で誰でも同じように再現できるようにしたリポジトリです。

## 結果

| 変更 | CV（5-fold, 正解率） | Public LB |
|---|---|---|
| ベースライン（RandomForest） | 0.805 | - |
| + Title, FamilySize, IsAlone | 0.801 | - |
| + max_depth=5, min_samples_leaf=2 | **0.8305** | **0.775** |

### わかったこと

- **特徴量を増やしただけでは CV が少し下がった。** 名前から敬称（Mr / Miss / Master など）を取り出し、家族の人数と一人旅かどうかを加えたが、CV は 0.805 → 0.801 に下がった。ランダムフォレストの木を深さ無制限で育てていたため、特徴量が増えた分だけ学習データに過学習したと考えた。
- **木の複雑さを制限すると大きく改善した。** `max_depth=5`、`min_samples_leaf=2` にすると CV は 0.8305 まで上がった。スコアが同程度なら、より単純なモデルを採用する方針にした。
- **改善の判断は CV で行った。** Public LB はテストデータ 418 件の約半分だけで計算され、1 件で約 0.5% 動くほどブレが大きい。CV（0.83）と Public（0.775）の差もこのブレとデータ分布の違いによるものと考え、Public に合わせた調整はしていない。

## 工夫した点

- **前処理と学習を Pipeline にまとめた。** 欠損値の補完とカテゴリ変数の One-Hot 変換を `ColumnTransformer` にまとめ、学習データとテストデータに必ず同じ処理がかかるようにした。
- **再現性を確保した。** 乱数シードを固定し、ライブラリのバージョンを `requirements.txt` で固定した。
- **データはイメージに含めない。** Kaggle のデータは再配布が禁止されているため、リポジトリにもイメージにも含めず、実行時にボリュームでマウントする。
- **ビルドを速くした。** Dockerfile では `requirements.txt` を先に COPY してインストールし、コードだけを変えたときに pip install のキャッシュが効くようにした。

## ファイル構成

```
titanic/
├── data/               # Kaggle のデータ（リポジトリには含めない）
├── eda.ipynb           # データの確認
├── experiments.ipynb   # 特徴量・パラメータの試行錯誤
├── train.py            # 学習 → model.joblib と submission.csv を出力
├── Dockerfile
└── requirements.txt
```

## 動かし方

1. Kaggle から `train.csv` と `test.csv` をダウンロードし、`titanic/data/` に置く
2. ビルドして実行する

```bash
cd titanic
docker build -t titanic .
docker run --rm -v "$(pwd)/data:/app/data" titanic
```

`data/` に学習済みモデル（`model.joblib`）と提出ファイル（`submission.csv`）が出力されます。

## 使用技術

Python 3.12 / pandas / scikit-learn / joblib / Docker
